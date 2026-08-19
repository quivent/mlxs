"""Gemma 4 single-position MTP assistant support for MLX.

The Gemma 4 assistant is not a standalone causal LM.  Every assistant layer
cross-attends to K/V states produced by the target model, and every draft in a
round uses the same target position.  MLX-LM's Gemma 4 decoder layer already
implements the required shared-K/V attention; this module supplies the small
assistant wrapper and utilities for exposing the target states.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import gemma4_text
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.utils import load_model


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
    if count <= 0:
        return
    for layer_cache in cache:
        trimmed = layer_cache.trim(count)
        if trimmed != count:
            raise RuntimeError("Unable to roll back the complete target KV cache")


def greedy_generate(
    target,
    input_ids: mx.array,
    *,
    max_tokens: int,
    eos_token_ids: Iterable[int] = (),
) -> list[int]:
    """Reference greedy decoder using the same pending-token cache layout."""

    cache = target.make_cache()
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
    if not a or not b:
        return 0
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return i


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
) -> Tuple[list[int], dict, list, list[int]]:
    """Lossless greedy Gemma 4 decoding with fixed-width MTP drafts and persistent KV prefix cache.

    The target verifies all drafts in one block. On a mismatch its caches are
    rolled back to the accepted prefix and the target correction becomes the
    next pending token. Speculation is conservatively disabled when a sliding
    cache is too close to rotation for safe rollback.
    """

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Gemma 4 speculative decoding currently requires batch size 1")
    if num_draft_tokens < 1:
        raise ValueError("num_draft_tokens must be positive")

    import time

    tokens_list = input_ids[0].tolist()
    prompt_len = len(tokens_list)

    if cache is None:
        cache = target.make_cache()
        cached_prompt = []

    try:
        common_prefix_len = find_common_prefix(cached_prompt, tokens_list)
        target_prefill_len = prompt_len - 1

        current_offset = cache[0].offset if len(cache) > 0 else 0
        if current_offset > common_prefix_len:
            _trim_cache(cache, current_offset - common_prefix_len)
            current_offset = common_prefix_len

        if target_prefill_len > current_offset:
            tokens_to_forward = input_ids[:, current_offset:target_prefill_len]
            hidden, _ = _target_forward(target, tokens_to_forward, cache)
            mx.eval(hidden)
    except Exception:
        cache = target.make_cache()
        current_offset = 0
        target_prefill_len = prompt_len - 1
        if target_prefill_len > 0:
            hidden, _ = _target_forward(target, input_ids[:, :target_prefill_len], cache)
            mx.eval(hidden)

    decode_started = time.perf_counter()
    current = input_ids[:, -1:]
    output = []
    stops = set(eos_token_ids)
    stats = {
        "drafted": 0,
        "accepted": 0,
        "target_calls": 0,
        "prefix_cached_tokens": current_offset,
    }

    while len(output) < max_tokens:
        hidden, first_logits = _target_forward(target, current, cache)
        mx.eval(hidden, first_logits)
        stats["target_calls"] += 1

        remaining = max_tokens - len(output)
        draft_count = min(num_draft_tokens, remaining - 1)

        # RotatingKVCache cannot safely undo an overwrite after it has wrapped.
        # Fall back to one ordinary target token near that boundary.
        can_rollback = all(
            not hasattr(c, "max_size") or c.offset + draft_count <= c.max_size
            for c in cache
        )
        if draft_count <= 0 or not can_rollback:
            current = mx.argmax(first_logits[:, -1:], axis=-1)
            mx.eval(current)
            token = current.item()
            output.append(token)
            if token in stops:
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

        for token in emitted:
            if len(output) >= max_tokens:
                break
            output.append(token)
            if token in stops:
                stats["decode_seconds"] = time.perf_counter() - decode_started
                final_cached = tokens_list + output
                return output, stats, cache, final_cached
        current = mx.array([[output[-1]]])

    stats["decode_seconds"] = time.perf_counter() - decode_started
    final_cached = tokens_list + output
    return output, stats, cache, final_cached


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
    tokens, stats = speculative_generate_greedy(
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
