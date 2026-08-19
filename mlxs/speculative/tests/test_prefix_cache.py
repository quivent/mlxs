"""Exact prefix reuse and MTP rollback on a tiny random Gemma 4.

No checkpoint is loaded: the target is a 3-layer random ``gemma4.Model`` with a
sliding window of 8 and the assistant a 2-layer random MTP head, so every test
runs in well under a second. The invariant under test is *lossless*: whatever
the prefix state does, the tokens out of ``speculative_generate_greedy`` must
equal the plain greedy decode of the same prompt from a fresh cache.
"""

from __future__ import annotations

import os
import unittest

import mlx.core as mx
from mlx_lm.models import gemma4
from mlx_lm.models.cache import KVCache, RotatingKVCache

from mlxs.speculative import gemma4_assistant as ga
from mlxs.speculative.prefix_cache import (
    PrefixRotatingKVCache,
    PrefixState,
    can_rollback,
    clone_cache,
    exact_trim_possible,
    make_prefix_cache,
)

WINDOW = 8
VOCAB = 64


def tiny_text_config(**overrides):
    cfg = dict(
        hidden_size=32,
        num_hidden_layers=3,
        intermediate_size=64,
        num_attention_heads=2,
        head_dim=16,
        global_head_dim=16,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        sliding_window=WINDOW,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=False,
        final_logit_softcapping=30.0,
        vocab_size=VOCAB,
        vocab_size_per_layer_input=VOCAB,
        max_position_embeddings=1024,
    )
    cfg.update(overrides)
    return cfg


def build_models(seed: int = 7):
    mx.random.seed(seed)
    target = gemma4.Model(gemma4.ModelArgs(text_config=tiny_text_config(), vocab_size=VOCAB))
    # Spread the random logits out so argmax is decisive and the lossless
    # comparison below is not at the mercy of float noise between a batched
    # verify block and a single-token forward.
    target.language_model.model.embed_tokens.weight = (
        target.language_model.model.embed_tokens.weight * 8.0
    )
    assistant_cfg = tiny_text_config(
        num_hidden_layers=2,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "full_attention"],
    )
    assistant = ga.Model(ga.ModelArgs(backbone_hidden_size=32, text_config=assistant_cfg))
    mx.eval(target.parameters(), assistant.parameters())
    return target, assistant


def prompt_tokens(seed: int, length: int, header=(1, 2, 3)):
    mx.random.seed(seed)
    body = mx.random.randint(4, VOCAB, (length - len(header),)).tolist()
    return list(header) + body


class PrefixRotatingKVCacheTests(unittest.TestCase):
    """Cache mechanics alone, with keys that carry their own position."""

    @staticmethod
    def positions(cache: PrefixRotatingKVCache):
        keys = cache._temporal_order(cache.keys)
        return [int(v) for v in keys[0, 0, : cache.present(), 0].tolist()]

    @staticmethod
    def feed(cache, positions):
        k = mx.array(positions, dtype=mx.float32).reshape(1, 1, len(positions), 1)
        return cache.update_and_fetch(k, k)

    def test_trim_past_window_drops_exactly_the_tail(self):
        c = PrefixRotatingKVCache(max_size=WINDOW)
        self.feed(c, list(range(12)))  # overfull concat (12 > 8)
        for p in range(12, 20):  # ring, wraps
            self.feed(c, [p])
        self.assertEqual(c.offset, 20)
        self.assertEqual(self.positions(c), list(range(12, 20)))
        self.assertEqual(c.trim(3), 3)
        self.assertEqual(c.offset, 17)
        self.assertEqual(self.positions(c), list(range(12, 17)))
        # Refill by concat until the ring is full, then wrap again.
        for p in range(17, 23):
            keys, _ = self.feed(c, [p])
            mask = c.make_mask(1, window_size=WINDOW)
            visible = keys.shape[2] if mask is None else int(mask.sum().item())
            self.assertEqual(visible, min(WINDOW, keys.shape[2]))
        self.assertEqual(self.positions(c), list(range(15, 23)))
        self.assertEqual(c.offset, 23)

    def test_stock_ring_trim_is_what_the_audit_saw(self):
        """The parent class 'trims' a wrapped ring by moving _idx backwards —
        here negative — and keeps the trimmed tokens as attendable keys."""
        c = RotatingKVCache(max_size=WINDOW)
        self.feed(c, list(range(12)))
        for p in range(12, 20):
            self.feed(c, [p])
        c.trim(10)
        self.assertLess(c._idx, 0)
        self.assertEqual(c.offset, 10)
        still_there = sorted(int(v) for v in c.keys[0, 0, :, 0].tolist())
        self.assertEqual(still_there, list(range(12, 20)))  # none of 0..9 — window gone

    def test_exact_trim_predicate(self):
        c = PrefixRotatingKVCache(max_size=WINDOW)
        self.feed(c, list(range(5)))
        full = KVCache()
        self.feed(full, list(range(5)))
        self.assertTrue(exact_trim_possible([c, full], 5))  # unwrapped: always
        self.assertFalse(exact_trim_possible([c, full], 6))  # more than is cached
        self.feed(c, list(range(5, 12)))
        for p in range(12, 20):
            self.feed(c, [p])
        self.assertTrue(exact_trim_possible([c], 1))  # one token: window intact
        self.assertFalse(exact_trim_possible([c], 2))  # crosses the window
        # Overfull after a 4-token verify block: rolling back up to 4 is exact.
        self.feed(c, list(range(20, 24)))
        self.assertTrue(exact_trim_possible([c], 4))
        self.assertFalse(exact_trim_possible([c], 5))
        stock = RotatingKVCache(max_size=WINDOW)
        self.feed(stock, list(range(12)))
        self.assertFalse(can_rollback([stock], 1))
        self.assertTrue(can_rollback([c], 4))

    def test_clone_is_isolated_from_live_updates(self):
        c = PrefixRotatingKVCache(max_size=WINDOW)
        self.feed(c, list(range(10)))
        twin = clone_cache([c])[0]
        self.feed(c, [10])
        self.assertEqual(twin.offset, 10)
        self.assertEqual(self.positions(twin), list(range(10)))  # overfull block kept whole
        self.assertNotEqual(self.positions(twin), self.positions(c))
        self.assertEqual(c.offset, 11)


class LosslessGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.assistant = build_models()

    def greedy(self, prompt, max_tokens):
        return ga.greedy_generate(self.target, mx.array([prompt]), max_tokens=max_tokens)

    def mtp(self, prompt, max_tokens, state=None, **kw):
        return ga.speculative_generate_greedy(
            self.target,
            self.assistant,
            mx.array([prompt]),
            max_tokens=max_tokens,
            num_draft_tokens=3,
            prefix=state,
            **kw,
        )

    def fresh_state(self, snapshots=True):
        return PrefixState(make_cache=lambda: make_prefix_cache(self.target), snapshots=snapshots)

    def assert_cache_equivalent(self, state: PrefixState):
        """White-box: the live cache must be numerically the cache a fresh
        prefill of the same tokens produces — the next pending token's logits
        agree. Catches stale ring slots that a lossless *token* comparison on a
        tiny decisive model can shrug off."""
        tokens = state.tokens
        self.assertEqual(state.offset, len(tokens) - 1)
        fresh = make_prefix_cache(self.target)
        hidden, _ = ga._target_forward(self.target, mx.array([tokens[:-1]]), fresh)
        mx.eval(hidden)
        pending = mx.array([tokens[-1:]])
        _, want = ga._target_forward(self.target, pending, fresh)
        live = clone_cache(state.cache)
        _, got = ga._target_forward(self.target, pending, live)
        mx.eval(want, got)
        self.assertTrue(
            mx.allclose(want, got, atol=1e-4, rtol=1e-4).item(),
            f"max abs diff {mx.abs(want - got).max().item()}",
        )

    def test_make_prefix_cache_upgrades_rings(self):
        cache = make_prefix_cache(self.target)
        self.assertEqual([type(c).__name__ for c in cache],
                         ["PrefixRotatingKVCache", "PrefixRotatingKVCache", "KVCache"])

    def test_long_context_speculation_is_lossless_and_active(self):
        prompt = prompt_tokens(1, 40)  # 5x the window
        ref = self.greedy(prompt, 24)
        state = self.fresh_state()
        out, stats, _, tokens = self.mtp(prompt, 24, state)
        self.assertEqual(out, ref)
        self.assertGreater(stats["drafted"], 0, "MTP must stay on past the window")
        self.assertLess(stats["accepted"], stats["drafted"], "random drafter must have rolled back")
        self.assertEqual(tokens, prompt + out)
        self.assert_cache_equivalent(state)

    def test_short_prompt_after_long_context_matches_fresh(self):
        """The audited defect: 28-token prompt after >1k tokens of context."""
        state = self.fresh_state()
        long_prompt = prompt_tokens(2, 48)
        self.mtp(long_prompt, 16, state)
        self.assertGreater(state.offset, WINDOW)
        short_prompt = prompt_tokens(3, 9)
        ref = self.greedy(short_prompt, 12)
        out, stats, _, _ = self.mtp(short_prompt, 12, state)
        self.assertEqual(out, ref)
        self.assertEqual(stats["prefix_reuse"], "rebuild")
        self.assertEqual(stats["prefix_cached_tokens"], 0)

    def test_trim_within_window_is_exact_and_reused(self):
        state = self.fresh_state()
        base = prompt_tokens(4, 6)
        self.mtp(base, 1, state)
        follow = base[:5] + [9, 10]
        ref = self.greedy(follow, 6)
        out, stats, _, _ = self.mtp(follow, 6, state)
        self.assertEqual(out, ref)
        self.assertEqual(stats["prefix_reuse"], "trim")
        self.assertEqual(stats["prefix_cached_tokens"], 5)
        self.assert_cache_equivalent(state)

    def test_extension_reuses_everything(self):
        state = self.fresh_state()
        base = prompt_tokens(5, 30)
        out1, _, _, cached = self.mtp(base, 8, state)
        follow = cached + [11, 12, 13]
        ref = self.greedy(follow, 6)
        out, stats, _, _ = self.mtp(follow, 6, state)
        self.assertEqual(out, ref)
        self.assertEqual(stats["prefix_reuse"], "extend")
        self.assertEqual(stats["prefix_cached_tokens"], len(cached) - 1)
        self.assertEqual(stats["prefill_tokens"], 3)

    def test_shared_prefix_past_window_uses_snapshot(self):
        """Route/response-pass shape: same long system prefix, different tails."""
        state = self.fresh_state()
        system = prompt_tokens(6, 40)
        a = system + [20, 21, 22, 23]
        b = system + [30, 31, 32, 33, 34]
        c = system + [40, 41, 42]
        self.mtp(a, 6, state)
        out_b, stats_b, _, _ = self.mtp(b, 6, state)
        self.assertEqual(out_b, self.greedy(b, 6))
        self.assertEqual(stats_b["prefix_reuse"], "rebuild")
        self.assertEqual(stats_b["snapshot_tokens"], len(system))
        out_c, stats_c, _, _ = self.mtp(c, 6, state)
        self.assertEqual(out_c, self.greedy(c, 6))
        self.assertEqual(stats_c["prefix_reuse"], "snapshot")
        self.assertEqual(stats_c["prefix_cached_tokens"], len(system))
        self.assertEqual(stats_c["prefill_tokens"], 2)
        # The snapshot survives being restored: a fourth prompt restores again.
        d = system + [50, 51]
        out_d, stats_d, _, _ = self.mtp(d, 6, state)
        self.assertEqual(out_d, self.greedy(d, 6))
        self.assertEqual(stats_d["prefix_reuse"], "snapshot")
        self.assert_cache_equivalent(state)

    def test_snapshot_disabled_rebuilds(self):
        state = self.fresh_state(snapshots=False)
        system = prompt_tokens(6, 40)
        self.mtp(system + [20, 21], 4, state)
        self.mtp(system + [30, 31], 4, state)
        out, stats, _, _ = self.mtp(system + [40, 41], 4, state)
        self.assertEqual(out, self.greedy(system + [40, 41], 4))
        self.assertEqual(stats["prefix_reuse"], "rebuild")
        self.assertEqual(stats["snapshot_tokens"], 0)

    def test_reuse_off_env_prefills_from_scratch(self):
        state = self.fresh_state()
        base = prompt_tokens(5, 30)
        self.mtp(base, 4, state)
        os.environ["MLXS_PREFIX_REUSE"] = "off"
        try:
            out, stats, _, _ = self.mtp(base + [11, 12], 4, state)
        finally:
            del os.environ["MLXS_PREFIX_REUSE"]
        self.assertEqual(out, self.greedy(base + [11, 12], 4))
        self.assertEqual(stats["prefix_reuse"], "fresh")

    def test_abort_from_sink_leaves_state_consistent(self):
        state = self.fresh_state()
        prompt = prompt_tokens(8, 30)
        seen = []

        def sink(batch):
            seen.extend(batch)
            raise ga.GenerationAborted()

        out, _, _, tokens = self.mtp(prompt, 10, state, on_token=sink)
        self.assertEqual(out, seen)
        self.assertEqual(state.offset, len(state.tokens) - 1)
        follow = tokens + [5, 6]
        out2, stats, _, _ = self.mtp(follow, 6, state)
        self.assertEqual(out2, self.greedy(follow, 6))
        self.assertEqual(stats["prefix_reuse"], "extend")

    def test_stream_sink_sees_every_output_token_in_order(self):
        state = self.fresh_state()
        prompt = prompt_tokens(9, 20)
        batches = []
        out, _, _, _ = self.mtp(prompt, 12, state, on_token=batches.append)
        self.assertEqual([t for b in batches for t in b], out)
        self.assertGreater(len(batches), 1)

    def test_prefill_is_chunked_and_reports_progress(self):
        state = self.fresh_state()
        prompt = prompt_tokens(10, 45)
        progress = []
        out, stats, _, _ = self.mtp(
            prompt, 4, state, prefill_chunk=10, on_progress=lambda d, t: progress.append((d, t))
        )
        self.assertEqual(out, self.greedy(prompt, 4))
        self.assertEqual([d for d, _ in progress], [10, 20, 30, 40, 44])
        self.assertTrue(all(t == 44 for _, t in progress))


if __name__ == "__main__":
    unittest.main()
