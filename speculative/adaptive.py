"""Adaptive MTP + sibling-head bank for Qwen3.5-27B-4bit on MLX.

Port of quivent/vllm-qwen-speculative-decode (adaptive_mtp.py +
microgreens/mtp_clone.py + native_multi_head.py) to MLX.

Two controllers plus a head-bank factory.

  AdaptiveMTPController — EMA-gated per-position chain-length controller.
    Tracks P(pos k accepted) via exponential moving average, stops extending
    the chain once EMA drops below STOP_THRESHOLD, with suppression hysteresis
    and periodic reprobe.

  HeadBankController — picks which sibling head drafts each step, tracks
    per-head rolling acceptance, routes to the best head after warmup.

  load_mtp_bank(model, K, sigmas) — K MTPHead instances sharing the same
    base checkpoint, with N(0, sigma*std) noise added to float scales/biases
    and norm weights.  For sigma=0 it's an exact copy.  Since Qwen3.5 ships
    only one MTP head and we have 4-bit quantized weights (not bf16), noise
    is applied to the fp32 scales/biases and bf16 norms — the integer weight
    rows stay identical.  This is a cheaper surrogate for the vLLM flow,
    which re-quantizes from perturbed bf16.
"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx

from mlx_mtp.kernels.gdn import MTPHead, load_mtp


# ---------------------------------------------------------------------------
# Controller hyperparameters (env-overridable)
# ---------------------------------------------------------------------------

def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))

def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))

EMA_ALPHA        = _env_float("AMTP_EMA_ALPHA",       0.10)
STOP_THRESHOLD   = _env_float("AMTP_STOP_THRESHOLD",  0.05)
SUPPRESS_WINDOW  = _env_int(  "AMTP_SUPPRESS_WINDOW", 32)
ROLLBACK_WINDOW  = _env_int(  "AMTP_ROLLBACK_WINDOW", 3)
REPROBE_INTERVAL = _env_int(  "AMTP_REPROBE_INTERVAL", 64)
MIN_CHAIN        = _env_int(  "AMTP_MIN_CHAIN",       1)


# ---------------------------------------------------------------------------
# Per-position EMA
# ---------------------------------------------------------------------------

class PositionEMA:
    """EMA of unconditional per-position acceptance rate.

    Prior matches the Qwen3.5 profile from adaptive_mtp.py: 0.80 * 0.70^k.
    """

    def __init__(self, max_positions: int, alpha: float = EMA_ALPHA):
        self.max_positions = max_positions
        self.alpha = alpha
        self._ema = [0.80 * (0.70 ** k) for k in range(max_positions)]
        self._n = [0] * max_positions

    def update(self, accepted_per_pos, num_drafts: int, num_drafted: int):
        if num_drafts <= 0:
            return
        for k in range(min(num_drafted, self.max_positions)):
            rate = accepted_per_pos[k] / num_drafts
            if self._n[k] == 0:
                self._ema[k] = rate
            else:
                self._ema[k] = (1 - self.alpha) * self._ema[k] + self.alpha * rate
            self._n[k] += 1

    def get(self, pos: int) -> float:
        return self._ema[pos]

    def all(self):
        return list(self._ema)


# ---------------------------------------------------------------------------
# Rollback tracker
# ---------------------------------------------------------------------------

class RollbackTracker:
    """Triggers when tail positions have been ALL-rejected for `window` steps."""

    def __init__(self, max_positions: int, window: int = ROLLBACK_WINDOW):
        self.max_positions = max_positions
        self.window = window
        self._history: deque = deque(maxlen=window)

    def push(self, accepted_per_pos, num_drafted: int) -> Optional[int]:
        self._history.append(list(accepted_per_pos))
        if len(self._history) < self.window:
            return None
        for k in range(min(num_drafted, self.max_positions) - 1, -1, -1):
            if all(snap[k] == 0 for snap in self._history):
                return k
        return None


# ---------------------------------------------------------------------------
# Adaptive chain-length controller
# ---------------------------------------------------------------------------

@dataclass
class AdaptiveStats:
    n_calls: int = 0
    n_rollbacks: int = 0
    n_reprobe: int = 0
    chain_lengths: list = field(default_factory=list)
    start_time: float = field(default_factory=time.monotonic)


class AdaptiveMTPController:
    """EMA-gated chain-length controller with rollback and reprobe.

    Lifecycle per decode step:
        chain = ctrl.get_chain_length()
        ... run draft of length `chain` and verify ...
        ctrl.record_acceptance(accepted_per_pos, num_drafts, chain)
    """

    def __init__(
        self,
        max_positions: int,
        ema_alpha: float = EMA_ALPHA,
        stop_threshold: float = STOP_THRESHOLD,
        suppress_window: int = SUPPRESS_WINDOW,
        rollback_window: int = ROLLBACK_WINDOW,
        reprobe_interval: int = REPROBE_INTERVAL,
        min_chain: int = MIN_CHAIN,
    ):
        self.max_positions = max_positions
        self.stop_threshold = stop_threshold
        self.suppress_window = suppress_window
        self.reprobe_interval = reprobe_interval
        self.min_chain = min_chain

        self._ema = PositionEMA(max_positions, alpha=ema_alpha)
        self._rollback = RollbackTracker(max_positions, window=rollback_window)

        self._current_chain = max_positions
        self._suppress = [0] * max_positions
        self._reprobe_counter = 0
        self._reprobe_active = False
        self._stats = AdaptiveStats()

    def get_chain_length(self) -> int:
        self._stats.n_calls += 1

        if any(s > 0 for s in self._suppress):
            self._reprobe_counter += 1
            if self._reprobe_counter % self.reprobe_interval == 0:
                self._reprobe_active = True
                self._stats.n_reprobe += 1
                self._stats.chain_lengths.append(self.max_positions)
                return self.max_positions

        self._reprobe_active = False

        chain = self.min_chain
        for k in range(self.max_positions):
            if self._suppress[k] > 0:
                break
            if self._ema.get(k) < self.stop_threshold:
                self._suppress[k] = self.suppress_window
                break
            chain = k + 1

        chain = max(self.min_chain, min(chain, self.max_positions))
        self._current_chain = chain
        self._stats.chain_lengths.append(chain)
        return chain

    def record_acceptance(self, accepted_per_pos, num_drafts: int, actual_chain: int):
        if num_drafts <= 0:
            return
        if len(accepted_per_pos) < self.max_positions:
            accepted_per_pos = list(accepted_per_pos) + [0] * (self.max_positions - len(accepted_per_pos))

        self._ema.update(accepted_per_pos, num_drafts, actual_chain)

        for k in range(actual_chain):
            if self._suppress[k] > 0:
                self._suppress[k] -= 1

        rb = self._rollback.push(accepted_per_pos, actual_chain)
        if rb is not None and not self._reprobe_active:
            new_chain = max(self.min_chain, rb)
            if new_chain < self._current_chain:
                self._stats.n_rollbacks += 1
                for k in range(new_chain, actual_chain):
                    self._suppress[k] = max(self._suppress[k], self.suppress_window)
                self._current_chain = new_chain

    def summary(self) -> dict:
        chains = self._stats.chain_lengths
        return {
            "n_calls": self._stats.n_calls,
            "n_rollbacks": self._stats.n_rollbacks,
            "n_reprobe": self._stats.n_reprobe,
            "mean_chain": sum(chains) / max(1, len(chains)),
            "ema": self._ema.all(),
            "suppress": list(self._suppress),
            "elapsed_s": time.monotonic() - self._stats.start_time,
        }


# ---------------------------------------------------------------------------
# Head-bank controller
# ---------------------------------------------------------------------------

class HeadBankController:
    """Picks which sibling head drafts each step.

    Two modes:
      per_pos=False (default): one EMA per head (mean acceptance rate).
      per_pos=True: EMA matrix [head][position].  At pick-time with chain
        length K, score head h as sum(ema[h][0..K-1]).
    """

    def __init__(
        self,
        num_heads: int,
        max_positions: int = 7,
        warmup_steps: int = 16,
        ema_alpha: float = 0.1,
        explore_eps: float = 0.05,
        per_pos: bool = False,
    ):
        self.num_heads = num_heads
        self.max_positions = max_positions
        self.warmup_steps = warmup_steps
        self.ema_alpha = ema_alpha
        self.explore_eps = explore_eps
        self.per_pos = per_pos

        self._ema = [0.0] * num_heads
        if per_pos:
            self._ema_pp = [[0.0] * max_positions for _ in range(num_heads)]
            self._n_pp = [[0] * max_positions for _ in range(num_heads)]
        self._n = [0] * num_heads
        self._round = 0
        import random
        self._rng = random.Random(0xC0FFEE)

    def pick(self, chain_k: int = None) -> int:
        self._round += 1
        if self._round <= self.warmup_steps * self.num_heads:
            return (self._round - 1) % self.num_heads
        if self._rng.random() < self.explore_eps:
            return self._rng.randrange(self.num_heads)

        if self.per_pos and chain_k is not None and chain_k > 0:
            best = 0
            best_v = -1.0
            for h in range(self.num_heads):
                score = sum(self._ema_pp[h][:chain_k]) / chain_k
                if score > best_v:
                    best_v = score
                    best = h
            return best

        best = 0
        best_v = -1.0
        for i, v in enumerate(self._ema):
            if v > best_v:
                best_v = v
                best = i
        return best

    def record(self, head_idx: int, n_accepted: int, n_drafted: int,
               accepted_per_pos=None):
        if n_drafted <= 0:
            return
        rate = n_accepted / n_drafted
        if self._n[head_idx] == 0:
            self._ema[head_idx] = rate
        else:
            self._ema[head_idx] = (1 - self.ema_alpha) * self._ema[head_idx] + self.ema_alpha * rate
        self._n[head_idx] += 1

        if self.per_pos and accepted_per_pos is not None:
            for k in range(min(len(accepted_per_pos), self.max_positions)):
                r = float(accepted_per_pos[k])
                if self._n_pp[head_idx][k] == 0:
                    self._ema_pp[head_idx][k] = r
                else:
                    self._ema_pp[head_idx][k] = (
                        (1 - self.ema_alpha) * self._ema_pp[head_idx][k]
                        + self.ema_alpha * r)
                self._n_pp[head_idx][k] += 1

    def summary(self) -> dict:
        out = {"per_head_ema": list(self._ema), "per_head_n": list(self._n)}
        if self.per_pos:
            out["per_head_pos_ema"] = [list(r) for r in self._ema_pp]
        return out


# ---------------------------------------------------------------------------
# Sibling head bank
# ---------------------------------------------------------------------------

def _perturb_array(arr: mx.array, sigma: float, key_hint: str) -> mx.array:
    """Add N(0, sigma*std(arr)) noise.  Norm weights get sigma/10."""
    if sigma <= 0:
        return arr
    is_norm = "norm" in key_hint and arr.ndim == 1
    eff_sigma = sigma * 0.1 if is_norm else sigma
    # Compute std in float32 for stability (bf16 norms lose precision)
    a32 = arr.astype(mx.float32)
    std = mx.sqrt(mx.mean((a32 - mx.mean(a32)) ** 2))
    scale = std * eff_sigma
    noise = mx.random.normal(shape=arr.shape) * scale
    return (a32 + noise).astype(arr.dtype)


def clone_mtp_with_noise(base_mtp, sigma: float, seed: int):
    """Clone an MTPHead, perturbing fp scales/biases and bf16 norms.

    Integer-packed `weight` tensors (uint32) are kept identical — perturbing
    them would break the quantization scheme.  Diversity comes from scales,
    biases, and norm weights which are all floating-point.
    """
    mx.random.seed(seed)

    new_mtp = MTPHead()
    params = dict(base_mtp.parameters())  # name -> mx.array

    # Flatten nested parameter dict into dotted names
    from mlx.utils import tree_flatten, tree_unflatten
    flat = tree_flatten(base_mtp.parameters())

    new_flat = []
    for name, val in flat:
        if val.dtype == mx.uint32:
            # Keep packed weights identical
            new_flat.append((name, val))
        else:
            new_flat.append((name, _perturb_array(val, sigma, name)))

    new_params = tree_unflatten(new_flat)
    new_mtp.update(new_params)
    mx.eval(new_mtp.parameters())
    return new_mtp


def load_mtp_bank(model, K: int = 5, sigmas=None, seed: int = 42):
    """Load K MTPHead siblings. First head is always exact (sigma=0)."""
    if sigmas is None:
        sigmas = [0.0] + [0.005 * i for i in range(1, K)]
    assert len(sigmas) == K, f"sigmas len {len(sigmas)} != K {K}"

    base = load_mtp(model)
    bank = [base]
    verbose = os.environ.get("MLX_VERBOSE")
    for i in range(1, K):
        if verbose:
            print(f"Cloning sibling head {i} (sigma={sigmas[i]})...")
        bank.append(clone_mtp_with_noise(base, sigmas[i], seed=seed + i))
    if verbose or K > 1:
        print(f"MTP bank loaded: {K} heads" + (f", sigmas={sigmas}" if K > 1 else ""))
    return bank
