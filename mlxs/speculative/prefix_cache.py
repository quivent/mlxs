"""Persistent KV prefix reuse that is exact for Gemma 4's sliding-window layers.

Gemma 4 keeps two kinds of per-layer cache: ``KVCache`` for the full-attention
layers (every token, trim is a pure offset move) and ``RotatingKVCache`` for the
sliding-window layers (a ring of ``sliding_window`` tokens — 1024 on the 12B).
MLX-LM's ``RotatingKVCache.trim`` only moves ``offset``/``_idx`` backwards and
never checks whether the ring has wrapped, so once a conversation passed the
window the old prefix-reuse path "trimmed" by pointing ``_idx`` back into the
ring (negative for a short prompt after a long one), left the rejected tail in
the ring as attendable keys, and then ``_update_concat`` rotated those stale
slots to the front as the *oldest* context. The model read a scrambled window
and produced ``11\\n.11\\n11…`` (measured 2026-08-19: 0/3 correct after >1k
tokens of context, MTP acceptance 0.09–0.21 against 0.77 on a fresh server).
The ``try/except`` fallback added in 00dec18 only catches the cases where the
mask and the ring disagree in *shape*; a wrong ring with the right shape raised
nothing.

This module is the replacement:

* :class:`PrefixRotatingKVCache` subclasses the MLX-LM ring so that ``trim`` is
  well defined in every state (unwrapped, ring, overfull-after-concat): past the
  window it rewrites the buffer into temporal order and slices the last ``n``
  tokens off, then refills by concatenation until the ring is full again.
  Speculative rollback (``n ≤`` draft block) is therefore exact at any context
  length — the old code had to switch MTP off entirely once
  ``offset + draft_count > max_size``, i.e. for every Governor prompt.
* :func:`exact_trim_possible` says whether trimming ``n`` tokens leaves every
  layer with the complete window the next query needs. Full-attention layers
  always qualify; a sliding layer qualifies only while the tokens that would
  become the oldest of the window are still in its buffer (never when the
  trim crosses the window). When it does not qualify the caller must rebuild
  instead of attending to a truncated window — the doctrine here is lossless
  or rebuilt, never approximately right.
* :class:`PrefixState` owns the live cache, the exact token list it encodes, and
  one *snapshot*: a deep copy of the whole cache taken at the earliest point
  where two consecutive prompts were seen to diverge. Two prompts that share a
  system prefix but differ in their tails (the Governor's route/response pass
  and every one-shot ``gemstone governor chat``) can never be served from the
  live cache once the ring has wrapped; the snapshot is what makes the shared
  prefix reusable at all. It costs one window of sliding K/V per layer (the
  12B: 40 layers × 1024 × 8 heads × 256 × 2 B × {K,V} ≈ 320 MiB) plus the
  full-attention prefix (≈ 8 KiB/token), and is disabled with
  ``MLXS_PREFIX_SNAPSHOT=0``.

Nothing in here touches a model: the state machine is driven through
``forward(token_array)`` callables so the whole thing is unit-testable with a
tiny random Gemma 4 and compared token-for-token against a fresh prefill.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional

import mlx.core as mx
from mlx_lm.models.base import create_causal_mask
from mlx_lm.models.cache import RotatingKVCache


def env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def prefix_reuse_mode() -> str:
    """``exact`` (default) reuses the live cache/snapshot only when lossless;
    ``off`` prefills from scratch every request (A/B switch, no reuse at all)."""
    mode = os.environ.get("MLXS_PREFIX_REUSE", "exact").strip().lower() or "exact"
    return "off" if mode in ("off", "0", "false", "no") else "exact"


def snapshot_enabled() -> bool:
    return env_flag("MLXS_PREFIX_SNAPSHOT", True)


class PrefixRotatingKVCache(RotatingKVCache):
    """RotatingKVCache whose ``trim`` is exact in every buffer state.

    States of the parent class, in the order they occur:

    * *unwrapped*: ``offset < max_size``; buffer (possibly pre-allocated to
      ``step`` slots) holds tokens ``0..offset`` in order. Parent ``trim`` is
      exact here and is what we call.
    * *overfull*: right after a multi-token ``_update_concat`` the buffer holds
      up to ``max_size + S - 1`` tokens in temporal order with ``_idx == shape``.
    * *ring*: after a single-token ``_update_in_place`` the buffer holds exactly
      ``max_size`` slots with ``_idx`` the next write slot (``max_size`` or
      ``keep``..``max_size-1``).

    Past the window we (1) rewrite the buffer into temporal order with the
    parent's own ``_temporal_order`` (a copy of one window — the parent already
    pays it on every multi-token update in ring state), (2) slice the last ``n``
    tokens off, (3) set ``_idx`` to the new length. Until the buffer is back to
    ``max_size`` slots, updates go through ``_update_concat`` (``shape < max_size``
    with ``offset ≥ max_size`` would make the parent's in-place growth compute
    a negative allocation), and ``make_mask`` sizes the mask by the tokens that
    are actually present instead of by ``max_size``.
    """

    def _partial(self) -> bool:
        return (
            self.keys is not None
            and self.offset >= self.max_size
            and self.keys.shape[2] < self.max_size
        )

    def present(self) -> int:
        """Tokens whose K/V are in the buffer (the tail of the sequence)."""
        if self.keys is None:
            return 0
        return min(self.offset, self.keys.shape[2])

    def is_trimmable(self):
        # Any suffix that is still in the buffer can be rolled back. Whether
        # the remaining window is complete is a separate question answered by
        # exact_trim_possible().
        return True

    def trim(self, n):
        n = min(n, self.present())
        if n <= 0:
            return 0
        if self.offset < self.max_size:
            return super().trim(n)
        self.keys = self._temporal_order(self.keys)
        self.values = self._temporal_order(self.values)
        keep = self.keys.shape[2] - n
        self.keys = self.keys[..., :keep, :]
        self.values = self.values[..., :keep, :]
        self._idx = keep
        self.offset -= n
        return n

    def update_and_fetch(self, keys, values):
        if self._partial():
            return self._update_concat(keys, values)
        return super().update_and_fetch(keys, values)

    def make_mask(self, N: int, window_size: Optional[int] = None, return_array: bool = False):
        if not self._partial():
            return super().make_mask(N, window_size=window_size, return_array=return_array)
        present = self.keys.shape[2]
        if N == 1:
            if window_size is None or present + 1 <= window_size:
                return None
            return mx.arange(present + 1) >= (present + 1 - window_size)
        window_size = window_size or self.max_size
        return create_causal_mask(N, present, window_size=window_size)


def make_prefix_cache(target) -> list:
    """``target.make_cache()`` with every sliding ring upgraded to the exact-trim subclass."""
    cache = []
    for layer_cache in target.make_cache():
        if type(layer_cache) is RotatingKVCache:
            layer_cache = PrefixRotatingKVCache(
                max_size=layer_cache.max_size, keep=layer_cache.keep
            )
        cache.append(layer_cache)
    return cache


def cache_offset(cache: list) -> int:
    return cache[0].offset if cache else 0


def cache_present(layer_cache) -> int:
    if isinstance(layer_cache, PrefixRotatingKVCache):
        return layer_cache.present()
    if isinstance(layer_cache, RotatingKVCache):
        if layer_cache.keys is None:
            return 0
        return min(layer_cache.offset, layer_cache.keys.shape[2])
    return layer_cache.offset


def layer_trim_exact(layer_cache, n: int) -> bool:
    """True if trimming ``n`` tokens leaves this layer with the complete window
    that the next query (at position ``offset - n``) attends to."""
    if n <= 0:
        return True
    if isinstance(layer_cache, PrefixRotatingKVCache):
        remaining = layer_cache.present() - n
        needed = min(layer_cache.offset - n, layer_cache.max_size - 1)
        return remaining >= needed
    if isinstance(layer_cache, RotatingKVCache):
        # Stock ring: only the parent's unwrapped trim is well defined.
        return layer_cache.is_trimmable() and layer_cache.offset >= n
    return layer_cache.offset >= n


def exact_trim_possible(cache: Iterable, n: int) -> bool:
    return all(layer_trim_exact(c, n) for c in cache)


def can_rollback(cache: Iterable, draft_count: int) -> bool:
    """Whether a speculative block of ``draft_count`` tokens can be undone losslessly."""
    for c in cache:
        if isinstance(c, PrefixRotatingKVCache):
            continue
        if hasattr(c, "max_size") and c.offset + draft_count > c.max_size:
            return False
    return True


def trim_cache(cache: list, count: int) -> None:
    if count <= 0:
        return
    for layer_cache in cache:
        trimmed = layer_cache.trim(count)
        if trimmed != count:
            raise RuntimeError("Unable to roll back the complete target KV cache")


def clone_cache(cache: list) -> list:
    """Deep copy of every layer cache; arrays are materialized so later in-place
    ``__setitem__`` on the live buffers cannot reach the copy."""
    cloned = []
    arrays = []
    for layer_cache in cache:
        twin = copy.copy(layer_cache)
        for name in ("keys", "values"):
            value = getattr(layer_cache, name, None)
            if isinstance(value, mx.array):
                value = mx.array(value)
                arrays.append(value)
            setattr(twin, name, value)
        cloned.append(twin)
    if arrays:
        mx.eval(arrays)
    return cloned


def eval_cache(cache: Iterable) -> None:
    arrays = []
    for c in cache:
        for name in ("keys", "values"):
            value = getattr(c, name, None)
            if isinstance(value, mx.array):
                arrays.append(value)
    if arrays:
        mx.eval(arrays)


def common_prefix(a: Optional[List[int]], b: Optional[List[int]]) -> int:
    if not a or not b:
        return 0
    i = 0
    limit = min(len(a), len(b))
    while i < limit and a[i] == b[i]:
        i += 1
    return i


@dataclass
class Snapshot:
    cache: list
    tokens: List[int]

    @property
    def position(self) -> int:
        return cache_offset(self.cache)


@dataclass
class PrefixState:
    """Live cache + the tokens it encodes + the divergence-point snapshot.

    Invariant: ``cache_offset(cache) == len(tokens) - 1`` — the K/V of every
    token but the last are in the cache; the last token is the pending input
    of the next forward (this is the layout the MTP loop keeps).
    """

    cache: list = field(default_factory=list)
    tokens: List[int] = field(default_factory=list)
    snapshot: Optional[Snapshot] = None
    make_cache: Optional[Callable[[], list]] = None
    snapshots: bool = True
    # Smallest shared prefix worth snapshotting; below this the template
    # header is all that is shared and a rebuild is as cheap as a restore.
    min_snapshot_tokens: int = 16

    def reset_live(self) -> None:
        self.cache = self.make_cache() if self.make_cache else []
        self.tokens = []

    def invalidate(self) -> None:
        """Drop the live cache after an interrupted generation left it unknown."""
        self.reset_live()

    @property
    def offset(self) -> int:
        return cache_offset(self.cache)

    def take_snapshot(self, tokens: List[int]) -> None:
        if not self.snapshots:
            return
        self.snapshot = Snapshot(cache=clone_cache(self.cache), tokens=list(tokens))

    def snapshot_usable(self, prompt: List[int]) -> bool:
        snap = self.snapshot
        if snap is None or not snap.cache:
            return False
        position = snap.position
        return position > 0 and common_prefix(snap.tokens, prompt) >= position

    def plan(self, prompt: List[int], prefill_len: int) -> dict:
        """Decide how the prompt's first ``prefill_len`` tokens reach the cache.

        Returns ``{"mode", "start", "rebuild_snapshot_at"}``: ``mode`` is one of
        ``extend`` (live cache is a prefix, nothing to trim), ``trim`` (exact
        trim of the live cache then extend), ``snapshot`` (restore the
        divergence snapshot then extend), ``rebuild`` (fresh cache; snapshot at
        the divergence point ``rebuild_snapshot_at`` while prefilling), or
        ``fresh`` (nothing cached). ``start`` is the offset the forward begins
        from once the chosen cache is in place.
        """
        if prefix_reuse_mode() == "off" or not self.cache or not self.tokens:
            return {"mode": "fresh", "start": 0, "rebuild_snapshot_at": 0}
        shared = common_prefix(self.tokens, prompt)
        shared = min(shared, prefill_len)
        offset = self.offset
        excess = offset - shared
        if excess <= 0:
            # Live cache holds a prefix of the prompt: continue from its offset.
            return {"mode": "extend", "start": offset, "rebuild_snapshot_at": 0}
        if exact_trim_possible(self.cache, excess):
            return {"mode": "trim", "start": shared, "rebuild_snapshot_at": 0}
        if self.snapshot_usable(prompt) and self.snapshot.position <= prefill_len:
            return {"mode": "snapshot", "start": self.snapshot.position, "rebuild_snapshot_at": 0}
        at = shared if (self.snapshots and shared >= self.min_snapshot_tokens) else 0
        return {"mode": "rebuild", "start": 0, "rebuild_snapshot_at": at}

    def apply(self, plan: dict) -> None:
        """Put the live cache in the state ``plan`` assumes (no forwards here)."""
        mode = plan["mode"]
        if mode == "extend":
            return
        if mode == "trim":
            trim_cache(self.cache, self.offset - plan["start"])
            self.tokens = self.tokens[: plan["start"] + 1]
            return
        if mode == "snapshot":
            self.cache = clone_cache(self.snapshot.cache)
            self.tokens = list(self.snapshot.tokens[: plan["start"] + 1])
            return
        self.reset_live()


def prefill(
    state: PrefixState,
    prompt: List[int],
    prefill_len: int,
    forward: Callable[[mx.array], None],
    *,
    chunk: int = 1024,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """Bring ``state.cache`` to hold ``prompt[:prefill_len]`` and return stats.

    ``forward(tokens)`` must run the target on a ``(1, N)`` block against
    ``state.cache`` and evaluate it. Blocks are at most ``chunk`` tokens —
    bounding the transient (window + chunk) sliding buffers and the full
    attention scores on a 16 GB machine, and giving ``on_progress(done, total)``
    a place to fire — and are additionally split at the snapshot point so the
    snapshot is taken exactly at the divergence position.
    """
    plan = state.plan(prompt, prefill_len)
    state.apply(plan)
    start = plan["start"]
    cached = start
    snapshot_at = plan["rebuild_snapshot_at"]
    position = start
    forwarded = 0
    boundaries = [prefill_len]
    if snapshot_at > position and snapshot_at < prefill_len:
        boundaries = [snapshot_at, prefill_len]
    for boundary in boundaries:
        while position < boundary:
            end = min(boundary, position + max(1, chunk))
            forward(mx.array([prompt[position:end]]))
            forwarded += end - position
            position = end
            state.tokens = list(prompt[: position + 1]) if position < len(prompt) else list(prompt)
            if on_progress is not None:
                on_progress(position, prefill_len)
        if boundary == snapshot_at and snapshot_at > 0 and state.offset == snapshot_at:
            state.take_snapshot(prompt)
    if snapshot_at > 0 and snapshot_at == prefill_len and state.offset == snapshot_at:
        state.take_snapshot(prompt)
    state.tokens = list(prompt)
    return {
        "prefix_reuse": plan["mode"],
        "prefix_cached_tokens": cached,
        "prefill_tokens": forwarded,
        "snapshot_tokens": state.snapshot.position if state.snapshot else 0,
    }
