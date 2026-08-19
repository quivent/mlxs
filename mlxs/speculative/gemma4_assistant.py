"""Gemma 4 single-position MTP assistant support for MLX.

The Gemma 4 assistant is not a standalone causal LM.  Every assistant layer
cross-attends to K/V states produced by the target model, and every draft in a
round uses the same target position.  MLX-LM's Gemma 4 decoder layer already
implements the required shared-K/V attention; this module supplies the small
assistant wrapper and utilities for exposing the target states.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import gemma4_text
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.utils import load_model

from .prefix_cache import (
    PrefixState,
    can_rollback,
    common_prefix,
    eval_cache,
    make_prefix_cache,
    prefill,
    snapshot_enabled,
    trim_cache,
)


SharedKV = Dict[str, Tuple[mx.array, mx.array]]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "gemma4_unified_assistant"
    backbone_hidden_size: int = 3840
    text_config: Optional[dict] = None
    tie_word_embeddings: bool = True
    use_ordered_embeddings: bool = False

    def __post_init__(self):
        self.text_config = self.text_config or {}


class AssistantBackbone(nn.Module):
    """The four-layer text backbone whose K/V projections are all shared."""

    def __init__(self, args: gemma4_text.ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            gemma4_text.DecoderLayer(args, layer_idx=i)
            for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs_embeds: mx.array,
        shared_kv_states: SharedKV,
        position: int,
    ) -> mx.array:
        h = inputs_embeds
        for layer in self.layers:
            h, _, _ = layer(
                h,
                mask=None,
                cache=None,
                shared_kv=shared_kv_states[layer.layer_type],
                offset=position,
            )
        return self.norm(h)


class Model(nn.Module):
    """Gemma 4 assistant with tied output embedding and hidden-state bridge."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        if args.use_ordered_embeddings:
            raise NotImplementedError("Ordered assistant embeddings are not supported")

        self.args = args
        text_args = gemma4_text.ModelArgs.from_dict(args.text_config)
        self.model = AssistantBackbone(text_args)
        self.pre_projection = nn.Linear(
            2 * args.backbone_hidden_size, text_args.hidden_size, bias=False
        )
        self.post_projection = nn.Linear(
            text_args.hidden_size, args.backbone_hidden_size, bias=False
        )

    def __call__(
        self,
        inputs_embeds: mx.array,
        shared_kv_states: SharedKV,
        position: int,
    ) -> Tuple[mx.array, mx.array]:
        h = self.pre_projection(inputs_embeds)
        h = self.model(h, shared_kv_states, position)
        next_hidden = self.post_projection(h)
        logits = self.model.embed_tokens.as_linear(h)
        return logits, next_hidden

    def sanitize(self, weights):
        return {
            k: v
            for k, v in weights.items()
            if not any(
                marker in k
                for marker in (
                    "self_attn.rotary_emb",
                    "input_max",
                    "input_min",
                    "output_max",
                    "output_min",
                )
            )
        }

    @property
    def quant_predicate(self):
        return lambda _path, _module: True


def load_assistant(path: str | Path, *, lazy: bool = False) -> Model:
    """Load a quantized Gemma 4 assistant checkpoint with strict weights."""

    model, _ = load_model(
        Path(path),
        lazy=lazy,
        strict=True,
        get_model_classes=lambda config: (Model, ModelArgs),
    )
    return model


def target_shared_kv(target, cache) -> SharedKV:
    """Return the last target cache for each Gemma 4 attention type."""

    text_model = target.language_model.model
    latest = {}
    for index, layer in enumerate(text_model.layers):
        latest[layer.layer_type] = index

    missing = set(latest.values()).difference(range(len(cache)))
    if missing:
        raise ValueError("Target cache does not contain all Gemma 4 layers")

    return {layer_type: cache[index].state for layer_type, index in latest.items()}


def draft_tokens(
    assistant: Model,
    target,
    last_token: mx.array,
    last_hidden: mx.array,
    shared_kv_states: SharedKV,
    position: int,
    num_tokens: int = 3,
) -> Tuple[mx.array, mx.array]:
    """Greedily draft tokens from one fixed target position.

    Returns token IDs shaped ``(batch, num_tokens)`` and their logits shaped
    ``(batch, num_tokens, vocab)``.
    """

    target_text = target.language_model.model
    tokens = []
    scores = []
    token = last_token
    hidden = last_hidden

    for _ in range(num_tokens):
        token_embedding = target_text.embed_tokens(token) * target_text.embed_scale
        assistant_input = mx.concatenate([token_embedding, hidden], axis=-1)
        logits, hidden = assistant(assistant_input, shared_kv_states, position)
        token = mx.argmax(logits, axis=-1)
        tokens.append(token)
        scores.append(logits)

    return mx.concatenate(tokens, axis=1), mx.concatenate(scores, axis=1)


def _target_forward(target, inputs: mx.array, cache):
    """Run the text target while retaining its final hidden states."""

    text = target.language_model
    hidden = text.model(inputs, cache=cache)
    if text.tie_word_embeddings:
        logits = text.model.embed_tokens.as_linear(hidden)
    else:
        logits = text.lm_head(hidden)
    if text.final_logit_softcapping is not None:
        logits = gemma4_text.logit_softcap(text.final_logit_softcapping, logits)
    return hidden, logits


def _trim_cache(cache, count: int):
    trim_cache(cache, count)


def greedy_generate(
    target,
    input_ids: mx.array,
    *,
    max_tokens: int,
    eos_token_ids: Iterable[int] = (),
) -> list[int]:
    """Reference greedy decoder using the same pending-token cache layout."""

    cache = make_prefix_cache(target)
    if input_ids.shape[1] > 1:
        hidden, _ = _target_forward(target, input_ids[:, :-1], cache)
        mx.eval(hidden)

    current = input_ids[:, -1:]
    output = []
    stops = set(eos_token_ids)
    for _ in range(max_tokens):
        _, logits = _target_forward(target, current, cache)
        current = mx.argmax(logits[:, -1:], axis=-1)
        mx.eval(current)
        token = current.item()
        output.append(token)
        if token in stops:
            break
    return output


def find_common_prefix(a: list[int] | None, b: list[int] | None) -> int:
    return common_prefix(a, b)


class GenerationAborted(Exception):
    """Raised from ``on_token`` to stop decoding (client gone). The prefix
    state is consistent at that point: tokens are recorded before the callback."""


def speculative_generate_greedy(
    target,
    assistant: Model,
    input_ids: mx.array,
    *,
    max_tokens: int,
    num_draft_tokens: int = 3,
    eos_token_ids: Iterable[int] = (),
    cache: list | None = None,
    cached_prompt: list[int] | None = None,
    prefix: PrefixState | None = None,
    on_token: Callable[[list[int]], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    prefill_chunk: int = 1024,
) -> Tuple[list[int], dict, list, list[int]]:
    """Lossless greedy Gemma 4 decoding with fixed-width MTP drafts and a
    persistent, exactly-reused KV prefix.

    The target verifies all drafts in one block. On a mismatch its caches are
    rolled back to the accepted prefix and the target correction becomes the
    next pending token. Rollback is exact at any context length because the
    sliding rings are :class:`PrefixRotatingKVCache`; a stock ring still
    disables speculation near its wrap point.

    Prefix reuse goes through :class:`PrefixState` (see ``prefix_cache.py``):
    extend / exact trim / divergence snapshot / rebuild — never an inexact
    window. ``prefix`` is the persistent state; the older ``cache=`` /
    ``cached_prompt=`` pair is still accepted and wrapped in a transient state.

    ``on_token(tokens)`` fires with every committed token batch (accepted
    drafts + correction/bonus), after the state has recorded them, so a server
    can stream them; raising :class:`GenerationAborted` from it stops cleanly.
    ``on_progress(done, total)`` fires after every prefill chunk.
    """

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Gemma 4 speculative decoding currently requires batch size 1")
    if num_draft_tokens < 1:
        raise ValueError("num_draft_tokens must be positive")

    import time

    tokens_list = input_ids[0].tolist()
    prompt_len = len(tokens_list)

    if prefix is None:
        prefix = PrefixState(
            cache=cache if cache is not None else [],
            tokens=list(cached_prompt or []),
            make_cache=lambda: make_prefix_cache(target),
            snapshots=snapshot_enabled(),
        )
    if prefix.make_cache is None:
        prefix.make_cache = lambda: make_prefix_cache(target)
    if not prefix.cache:
        prefix.reset_live()

    prefill_started = time.perf_counter()

    def forward(block: mx.array) -> None:
        hidden, _ = _target_forward(target, block, prefix.cache)
        mx.eval(hidden)
        eval_cache(prefix.cache)

    reuse_error = None
    try:
        stats = prefill(
            prefix,
            tokens_list,
            prompt_len - 1,
            forward,
            chunk=prefill_chunk,
            on_progress=on_progress,
        )
    except GenerationAborted:
        # on_progress fires after a chunk is in the cache and recorded, so the
        # state is consistent: keep it — a client that timed out mid-prefill
        # usually retries the same prompt.
        raise
    except Exception as exc:
        # A reused cache that the model rejects (shape/mask disagreement) is a
        # defect to report, not to hide: log it into stats and rebuild from
        # scratch so the answer is still right. A fresh prefill that fails
        # is a real error and propagates.
        if prefix.offset == 0 and not prefix.tokens:
            raise
        reuse_error = f"{type(exc).__name__}: {exc}"
        prefix.invalidate()
        prefix.snapshot = None
        stats = prefill(
            prefix,
            tokens_list,
            prompt_len - 1,
            forward,
            chunk=prefill_chunk,
            on_progress=on_progress,
        )
    if reuse_error:
        stats["prefix_reuse_error"] = reuse_error
    stats["prefill_seconds"] = time.perf_counter() - prefill_started
    cache = prefix.cache

    decode_started = time.perf_counter()
    current = input_ids[:, -1:]
    output = []
    stops = set(eos_token_ids)
    stats.update({"drafted": 0, "accepted": 0, "target_calls": 0})

    def commit(emitted: list[int]) -> bool:
        """Record emitted tokens, notify the sink; True when a stop was hit."""
        output.extend(emitted)
        prefix.tokens = tokens_list + output
        if on_token is not None:
            on_token(list(emitted))
        return any(token in stops for token in emitted)

    try:
        while len(output) < max_tokens:
            hidden, first_logits = _target_forward(target, current, cache)
            mx.eval(hidden, first_logits)
            stats["target_calls"] += 1

            remaining = max_tokens - len(output)
            draft_count = min(num_draft_tokens, remaining - 1)

            if draft_count <= 0 or not can_rollback(cache, draft_count):
                current = mx.argmax(first_logits[:, -1:], axis=-1)
                mx.eval(current)
                if commit([current.item()]):
                    break
                continue

            shared = target_shared_kv(target, cache)
            drafts, _ = draft_tokens(
                assistant,
                target,
                current,
                hidden[:, -1:],
                shared,
                position=cache[0].offset - 1,
                num_tokens=draft_count,
            )
            _, verify_logits = _target_forward(target, drafts, cache)
            mx.eval(drafts, verify_logits)
            stats["target_calls"] += 1
            stats["drafted"] += draft_count

            draft_ids = drafts[0].tolist()
            predictions = [mx.argmax(first_logits[0, -1]).item()]
            predictions.extend(
                mx.argmax(verify_logits[0, i]).item() for i in range(draft_count)
            )

            matches = 0
            while matches < draft_count and draft_ids[matches] == predictions[matches]:
                matches += 1
            stats["accepted"] += matches

            if matches < draft_count:
                # Cache contains all draft_count tokens; keep only the matched prefix.
                _trim_cache(cache, draft_count - matches)
                emitted = draft_ids[:matches] + [predictions[matches]]
            else:
                # All drafts are cached and the final target prediction is the bonus.
                emitted = draft_ids + [predictions[draft_count]]

            # A stop inside the block ends the turn there; the tokens after it
            # are in the cache, so they stay recorded (offset == len(tokens)-1
            # must hold) but are not reported as output.
            stop_at = next((i for i, t in enumerate(emitted) if t in stops), None)
            if stop_at is not None:
                visible = emitted[: stop_at + 1]
                output.extend(visible)
                prefix.tokens = tokens_list + output + emitted[stop_at + 1 :]
                if on_token is not None:
                    on_token(list(visible))
                break
            commit(emitted)
            current = mx.array([[output[-1]]])
    except GenerationAborted:
        pass
    except BaseException:
        prefix.invalidate()
        raise

    stats["decode_seconds"] = time.perf_counter() - decode_started
    return output, stats, prefix.cache, prefix.tokens


def main():
    """Small standalone runner for the Gemma 4 target/assistant pair."""

    import argparse
    import json
    import time

    from mlx_lm import load

    parser = argparse.ArgumentParser(description="Gemma 4 MTP decoding on MLX")
    parser.add_argument("--model", required=True, help="Gemma 4 target snapshot")
    parser.add_argument("--assistant", required=True, help="Matching assistant snapshot")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--draft-tokens", type=int, default=3)
    parser.add_argument("--cache-mib", type=int, default=128)
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Do not wrap the prompt in the tokenizer chat template",
    )
    args = parser.parse_args()

    mx.set_cache_limit(args.cache_mib * 1024**2)
    target, tokenizer = load(args.model, model_config={"model_type": "gemma4"})
    assistant = load_assistant(args.assistant)

    prompt = args.prompt
    if not args.raw_prompt:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    input_ids = mx.array([tokenizer.encode(prompt)])

    with open(Path(args.model) / "config.json") as config_file:
        eos = json.load(config_file).get("eos_token_id", [])
    if isinstance(eos, int):
        eos = [eos]

    started = time.perf_counter()
    tokens, stats, _, _ = speculative_generate_greedy(
        target,
        assistant,
        input_ids,
        max_tokens=args.max_tokens,
        num_draft_tokens=args.draft_tokens,
        eos_token_ids=eos,
    )
    elapsed = time.perf_counter() - started
    print(tokenizer.decode(tokens))
    acceptance = stats["accepted"] / stats["drafted"] if stats["drafted"] else 0
    print(
        f"\n[MTP: {len(tokens) / elapsed:.2f} tok/s, "
        f"{acceptance:.1%} accepted, {mx.get_peak_memory() / 1024**3:.2f} GiB peak]"
    )


if __name__ == "__main__":
    main()
