"""
Split-Recurrence Rollback for Speculative Decoding
====================================================

Core technique: decouple batched matmuls from sequential recurrence in hybrid
attention/recurrent layers. Process matmuls at T=N (all draft tokens), but split
the recurrence into T=1 steps, capturing intermediate state references for
zero-cost rollback on rejection.

This module is architecture-agnostic. It defines the rollback protocol and
orchestrates the split forward pass. Architecture-specific recurrence
implementations (DeltaNet, Mamba, etc.) plug in via the RecurrentLayer protocol.

Key invariant: MLX arrays are immutable. Saving a reference to an intermediate
state tensor is zero-copy — the array is never mutated in place. This makes
the entire rollback mechanism allocation-free beyond the list of references.

DeltaNet-Specific Split-Recurrence Rollback
=============================================

Reference implementation of the split-recurrence rollback technique for
DeltaNet layers as found in Qwen3.5-27B. DeltaNet uses a gated delta
network (GDN) recurrence with the state update:

    S_t = gate * S_{t-1} + key_t * (value_t - key_t^T @ S_{t-1}) * beta_t

where S is a (d_k, d_v) state matrix, gate is a scalar decay, and beta
is a learned scaling factor. This is a nonlinear recurrence — S_t depends
on S_{t-1} both multiplicatively (gate * S) and through the delta rule
(key^T @ S). The state cannot be decomposed or trimmed.

This module wraps a DeltaNet layer to implement the RecurrentLayer protocol,
splitting the fused conv1d + GDN recurrence into per-token steps while
keeping the surrounding linear projections batched.

Architecture (Qwen3.5-27B):
    48 DeltaNet layers + 16 attention layers = 64 total
    d_model = 3584, d_k = d_v = 256, n_heads = 14
    GDN state per layer: 14 heads * 256 * 256 * 2 bytes = 1.75 MB
    Total recurrent state: 48 * 1.75 MB = 84 MB
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Protocol, Tuple

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# Protocols — what architecture-specific layers must implement
# ---------------------------------------------------------------------------

class RecurrentLayer(Protocol):
    """Protocol for a recurrent layer that supports split-step execution.

    Implementors must provide:
      - input_proj:  batched linear projections (T-agnostic)
      - recurrence_step: single-token recurrence update
      - output_proj: batched output projection (T-agnostic)
      - get_state / set_state: state accessors for rollback
    """

    def input_proj(self, x: mx.array) -> mx.array:
        """Project input hidden states. Called once with shape (B, T, D).
        Returns projected tensor of shape (B, T, D_proj)."""
        ...

    def recurrence_step(
        self,
        projected: mx.array,       # (B, 1, D_proj) — single token slice
        state: Any,                 # current recurrence state
    ) -> Tuple[mx.array, Any]:
        """Execute one step of the recurrence.

        Args:
            projected: Single-token projected input, shape (B, 1, D_proj).
            state: Current recurrence state (architecture-specific).

        Returns:
            (output, new_state): Single-token recurrence output and updated state.
            CRITICAL: new_state must be a NEW array, not an in-place mutation.
        """
        ...

    def output_proj(self, recurrence_out: mx.array) -> mx.array:
        """Project recurrence output back to hidden dim. Shape (B, T, D)."""
        ...

    def get_state(self) -> Any:
        """Return current recurrence state (reference, not copy)."""
        ...

    def set_state(self, state: Any) -> None:
        """Restore recurrence state from a saved reference."""
        ...


class AttentionLayer(Protocol):
    """Protocol for an attention layer with trimmable KV cache."""

    def forward(self, x: mx.array, cache: Any) -> mx.array:
        """Standard attention forward pass."""
        ...


# ---------------------------------------------------------------------------
# Rollback point — captured at each token position
# ---------------------------------------------------------------------------

@dataclass
class RollbackPoint:
    """Snapshot of model state after processing tokens 0..position.

    All state references are zero-copy (immutable arrays). Restoring a
    rollback point is O(num_recurrent_layers) assignment operations.

    Attributes:
        position: Number of tokens processed (0-indexed, inclusive).
        recurrent_states: Dict mapping layer_index -> state ref for each
            recurrent layer. These are the states AFTER processing the
            token at this position.
        kv_cache_lengths: Dict mapping layer_index -> KV cache length for
            each attention layer. Used to trim KV caches on rollback.
    """
    position: int
    recurrent_states: dict[int, Any] = field(default_factory=dict)
    kv_cache_lengths: dict[int, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# DeltaNet state and rollback layer
# ---------------------------------------------------------------------------

@dataclass
class DeltaNetState:
    """DeltaNet recurrent state.

    Attributes:
        conv_state: Short convolution state, shape (B, n_heads, d_conv-1, d_k).
            Used by the causal conv1d before the GDN. Also non-trimmable
            (sliding window of recent inputs).
        rnn_state: GDN state matrix, shape (B, n_heads, d_k, d_v).
            The core non-trimmable state updated via the delta rule.
    """
    conv_state: mx.array
    rnn_state: mx.array


class DeltaNetRollbackLayer:
    """Wrapper around a DeltaNet layer enabling split-recurrence rollback.

    Decomposes the standard DeltaNet forward pass:

        Standard:  x -> in_proj -> conv1d+GDN(T=N) -> out_proj -> y
                                    ↑ fused, only final state

        Split:     x -> in_proj(T=N) -> [conv1d+GDN(T=1)]xN -> out_proj(T=N) -> y
                                          ↑ per-step state saved

    The in_proj and out_proj are standard linear layers that process all T
    tokens in a single matmul. Only the conv1d+GDN recurrence is split.

    Usage:
        layer = DeltaNetRollbackLayer(model.layers[i].recurrence)
        # Then pass to split_recurrence_forward as a RecurrentLayer
    """

    def __init__(self, delta_net_module: Any):
        """Wrap a DeltaNet module.

        Args:
            delta_net_module: The recurrence sub-module of a hybrid layer.
                Expected to have: in_proj, out_proj weights, and GDN parameters
                (beta, gate/alpha weights, q/k/v projections).
        """
        self.module = delta_net_module
        self._state: Optional[DeltaNetState] = None

    def input_proj(self, x: mx.array) -> mx.array:
        """Batched input projection: x @ W_in.

        Produces the concatenated [query, key, value, gate, beta] projections
        for all T tokens simultaneously. Shape: (B, T, proj_dim).

        This is a single large matmul — the most expensive operation in the
        layer, and it runs at full T=N efficiency.
        """
        return self.module.in_proj(x)

    def recurrence_step(
        self,
        projected: mx.array,
        state: DeltaNetState,
    ) -> Tuple[mx.array, DeltaNetState]:
        """Execute one step of the DeltaNet recurrence (conv1d + GDN).

        This is the sequential part that we split from the batched matmuls.
        For a single token, the operations are:

        1. Short convolution (causal conv1d with kernel size 4):
           - Shift conv_state left, append new input
           - Output = conv_state @ conv_weight + bias
           - Apply SiLU activation (fused_conv1d_silu in optimized path)

        2. GDN recurrence:
           - Split projected into q, k, v, gate, beta
           - beta = sigmoid(beta)
           - gate = sigmoid(gate)  [or exp(-softplus(alpha))]
           - delta = v - k^T @ S
           - S_new = gate * S + k * delta * beta
           - output = q^T @ S_new

        Args:
            projected: Single-token projection, shape (B, 1, proj_dim).
            state: Current DeltaNetState (conv_state + rnn_state).

        Returns:
            (output, new_state): Recurrence output (B, 1, d_out) and new state.
            new_state contains NEW arrays — old state refs remain valid.
        """
        B = projected.shape[0]
        m = self.module

        # --- Unpack projections ---
        # The in_proj concatenates q, k, v, gate, beta along the last dim.
        # Exact split depends on model config; Qwen3.5-27B uses:
        #   proj_dim = n_heads * (3*d_k + 2)  [q,k,v each d_k, gate+beta each 1]
        n_heads = m.n_heads if hasattr(m, 'n_heads') else m.num_heads
        d_k = m.d_k if hasattr(m, 'd_k') else m.head_dim
        d_v = m.d_v if hasattr(m, 'd_v') else d_k

        proj = projected.reshape(B, 1, n_heads, -1)
        q = proj[..., :d_k]
        k = proj[..., d_k:2*d_k]
        v = proj[..., 2*d_k:3*d_k]
        gate_logit = proj[..., 3*d_k:3*d_k+1]
        beta_logit = proj[..., 3*d_k+1:3*d_k+2]

        # --- Short convolution (causal conv1d) ---
        # Shift conv_state: drop oldest, append current key
        # conv_state shape: (B, n_heads, d_conv-1, d_k)
        conv_state = state.conv_state
        k_for_conv = k.reshape(B, n_heads, 1, d_k)
        new_conv_state = mx.concatenate(
            [conv_state[:, :, 1:, :], k_for_conv], axis=2
        )

        # Apply conv weights + SiLU
        if hasattr(m, 'conv_weight'):
            conv_weight = m.conv_weight  # (n_heads, d_conv, 1) or similar
            conv_out = (new_conv_state * conv_weight).sum(axis=2, keepdims=True)
            if hasattr(m, 'conv_bias') and m.conv_bias is not None:
                conv_out = conv_out + m.conv_bias
        else:
            conv_out = k_for_conv

        k_activated = mx.sigmoid(conv_out) * conv_out  # SiLU = x * sigmoid(x)

        # --- GDN recurrence ---
        beta = mx.sigmoid(beta_logit)  # (B, 1, n_heads, 1)
        gate = mx.sigmoid(gate_logit)  # decay gate

        rnn_state = state.rnn_state  # (B, n_heads, d_k, d_v)

        k_step = k_activated.reshape(B, n_heads, d_k, 1)
        v_step = v.reshape(B, n_heads, 1, d_v)
        q_step = q.reshape(B, n_heads, 1, d_k)
        beta_step = beta.reshape(B, n_heads, 1, 1)
        gate_step = gate.reshape(B, n_heads, 1, 1)

        # Delta rule: delta = v - k^T @ S, then S += k * delta * beta
        k_row = k_step.reshape(B, n_heads, 1, d_k)
        retrieval = k_row @ rnn_state  # (B, n_heads, 1, d_v)
        delta = v_step - retrieval

        # State update: S_new = gate * S + k * delta * beta
        update = k_step @ (delta * beta_step)  # (B, n_heads, d_k, d_v)
        new_rnn_state = gate_step * rnn_state + update

        # Output: q^T @ S_new
        output = q_step @ new_rnn_state  # (B, n_heads, 1, d_v)
        output = output.reshape(B, 1, n_heads * d_v)

        new_state = DeltaNetState(
            conv_state=new_conv_state,
            rnn_state=new_rnn_state,
        )

        return output, new_state

    def output_proj(self, recurrence_out: mx.array) -> mx.array:
        """Batched output projection: rec_out @ W_out.

        Processes all T tokens in a single matmul. Same cost regardless
        of whether recurrence was split or fused.
        """
        return self.module.out_proj(recurrence_out)

    def get_state(self) -> DeltaNetState:
        """Return current state reference (zero-copy)."""
        if self._state is None:
            raise RuntimeError(
                "State not initialized. Call set_state() with initial state "
                "before running split_recurrence_forward."
            )
        return self._state

    def set_state(self, state: DeltaNetState) -> None:
        """Set state from a reference. Used for both init and rollback."""
        self._state = state

    @staticmethod
    def wrap_model_layers(model: Any) -> list:
        """Wrap a Qwen3.5-27B model's layers for split-recurrence rollback.

        Inspects each layer to determine if it's attention or recurrent,
        and wraps recurrent layers in DeltaNetRollbackLayer.

        Args:
            model: A Qwen3.5 model instance with model.layers.

        Returns:
            List of (layer_type, wrapped_layer) tuples suitable for
            split_recurrence_forward.
        """
        wrapped = []
        for i, layer in enumerate(model.layers):
            if hasattr(layer, 'self_attn') and not hasattr(layer, 'recurrence'):
                wrapped.append(("attention", layer))
            elif hasattr(layer, 'recurrence') or hasattr(layer, 'delta_net'):
                recurrence = getattr(layer, 'recurrence', None) or layer.delta_net
                rollback_layer = DeltaNetRollbackLayer(recurrence)
                # Initialize state from the model's cache if available
                if hasattr(recurrence, 'state'):
                    rollback_layer.set_state(DeltaNetState(
                        conv_state=recurrence.state.conv_state,
                        rnn_state=recurrence.state.rnn_state,
                    ))
                wrapped.append(("recurrent", rollback_layer))
            else:
                # Fallback: treat as attention (e.g., MLP-only layers)
                wrapped.append(("attention", layer))
        return wrapped


# ---------------------------------------------------------------------------
# Core forward pass with split recurrence
# ---------------------------------------------------------------------------

@dataclass
class SplitForwardOutput:
    """Output of split_recurrence_forward.

    Attributes:
        hidden_states: Final hidden states, shape (B, T, D).
        logits: Output logits, shape (B, T, V).
        rollback_points: List of RollbackPoint, one per input token.
            rollback_points[i] captures state after processing token i.
    """
    hidden_states: mx.array
    logits: mx.array
    rollback_points: List[RollbackPoint]


def split_recurrence_forward(
    layers: List[Tuple[str, Any]],
    head: Callable[[mx.array], mx.array],
    x: mx.array,
    cache: Optional[Any] = None,
    *,
    embed_fn: Optional[Callable[[mx.array], mx.array]] = None,
) -> SplitForwardOutput:
    """Execute a forward pass with split recurrence for rollback support.

    This is the core of the technique. For each layer in the model:
      - If attention: run normally (KV cache is trimmable)
      - If recurrent: batch the matmuls, split the recurrence into T=1 steps,
        capture state after each step

    Args:
        layers: List of (layer_type, layer_module) pairs.
            layer_type is "attention" or "recurrent".
        head: Language model head (hidden -> logits).
        x: Input token IDs, shape (B, T) if embed_fn provided,
           or embedded hidden states, shape (B, T, D).
        cache: Model cache object (KV caches, etc.).
        embed_fn: Optional embedding function (token IDs -> hidden states).

    Returns:
        SplitForwardOutput with hidden_states, logits, and rollback_points.

    Complexity:
        Same FLOPs as a standard forward pass. Additional overhead is
        N_tokens * N_recurrent_layers kernel dispatches for the split
        recurrence (~0.02ms each on M4 Max).
    """
    if embed_fn is not None:
        h = embed_fn(x)
    else:
        h = x

    B, T, D = h.shape
    num_tokens = T

    # Initialize rollback points — one per token position
    rollback_points: List[RollbackPoint] = [
        RollbackPoint(position=t) for t in range(num_tokens)
    ]

    for layer_idx, (layer_type, layer) in enumerate(layers):
        if layer_type == "attention":
            # Attention layers process all tokens at once.
            # KV cache is append-only and trimmable.
            layer_cache = cache[layer_idx] if cache is not None else None
            h = layer.forward(h, layer_cache)

            # Record KV cache length at each token position.
            # After processing T tokens, cache length increases by T.
            if layer_cache is not None:
                # offset is the cache length AFTER processing all T tokens.
                # Subtract T to get the cache length BEFORE this forward pass,
                # so base_len + t + 1 gives the cache length after token t.
                base_len = getattr(layer_cache, 'offset', 0) - T
                for t in range(num_tokens):
                    rollback_points[t].kv_cache_lengths[layer_idx] = base_len + t + 1

        elif layer_type == "recurrent":
            # --- THE SPLIT ---
            # Step 1: Batch the input projection across all T tokens.
            projected = layer.input_proj(h)  # (B, T, D_proj)

            # Step 2: Run recurrence one token at a time, saving state refs.
            state = layer.get_state()
            recurrence_outputs = []

            for t in range(num_tokens):
                token_proj = projected[:, t : t + 1, :]  # (B, 1, D_proj)
                token_out, state = layer.recurrence_step(token_proj, state)
                recurrence_outputs.append(token_out)

                # Capture state reference. This is zero-copy because `state`
                # is a new array (immutable semantics). The recurrence_step
                # created it; the old state is untouched.
                rollback_points[t].recurrent_states[layer_idx] = state

            # Commit the final state to the layer.
            layer.set_state(state)

            # Step 3: Concatenate recurrence outputs and batch the output projection.
            rec_out = mx.concatenate(recurrence_outputs, axis=1)  # (B, T, D_rec)
            h = layer.output_proj(rec_out)  # (B, T, D)

        else:
            raise ValueError(f"Unknown layer type: {layer_type!r}")

    logits = head(h)

    return SplitForwardOutput(
        hidden_states=h,
        logits=logits,
        rollback_points=rollback_points,
    )


def rollback_to(
    point: RollbackPoint,
    layers: List[Tuple[str, Any]],
    cache: Optional[Any] = None,
) -> None:
    """Restore model state to a rollback point. No recomputation.

    This is the payoff: on rejection at position `i`, call
    `rollback_to(rollback_points[i-1], ...)` to restore state to after
    processing tokens 0..i-1. Cost: O(num_layers) reference assignments.

    Args:
        point: RollbackPoint to restore to.
        layers: Same layer list passed to split_recurrence_forward.
        cache: Model cache object.
    """
    for layer_idx, (layer_type, layer) in enumerate(layers):
        if layer_type == "recurrent":
            if layer_idx in point.recurrent_states:
                layer.set_state(point.recurrent_states[layer_idx])

        elif layer_type == "attention":
            if cache is not None and layer_idx in point.kv_cache_lengths:
                layer_cache = cache[layer_idx]
                target_len = point.kv_cache_lengths[layer_idx]
                _trim_kv_cache(layer_cache, target_len)


def _trim_kv_cache(cache: Any, target_length: int) -> None:
    """Trim a KV cache to target_length entries.

    For MLX KV caches, this means slicing the key and value tensors
    along the sequence dimension and updating the offset.
    """
    if hasattr(cache, 'offset') and hasattr(cache, 'keys') and hasattr(cache, 'values'):
        current_len = cache.offset
        if target_length < current_len:
            cache.keys = cache.keys[:, :target_length, :]
            cache.values = cache.values[:, :target_length, :]
            cache.offset = target_length
    elif hasattr(cache, 'trim'):
        cache.trim(target_length)
