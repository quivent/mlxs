"""Catalog of optimizations in this fork.

Each entry documents a concrete technique: what it does, when it helps,
when it hurts, and where the code lives. Consumed by `mlx opts`.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Optimization:
    name: str                 # short id used on the CLI
    tagline: str              # one-line summary
    description: str          # what it does
    use_case: str             # when to use it
    caveats: str              # when NOT to use it (empty = always on)
    speedup: str              # measured impact on M4 Max, Qwen3.5-27B-4bit
    location: str             # code path
    flag: str = ""            # CLI flag or env var to toggle (empty = always on)
    tags: tuple[str, ...] = field(default_factory=tuple)


_OPTIMIZATIONS: list[Optimization] = [
    # ------------------------------------------------------------------
    # Kernel fusions (always-on when patch_model is called)
    # ------------------------------------------------------------------
    Optimization(
        name="fused-conv1d-silu",
        tagline="Causal conv1d + SiLU activation in one Metal dispatch",
        description=(
            "Combines the 4-tap causal conv1d and SiLU activation of each "
            "DeltaNet layer into a single Metal kernel. Eliminates a kernel "
            "launch and reads conv_state only once per token."
        ),
        use_case="Always on for Qwen3.5-27B decode (T=1).",
        caveats=(
            "Prefill (T>1) uses the standard conv1d path — the fused kernel "
            "is decode-only."
        ),
        speedup="~0.3 ms/token saved across 48 DeltaNet layers",
        location="mlx_mtp/kernels/gdn.py: _make_fused_conv1d_silu_kernel",
        flag="(auto — enabled by patch_model)",
        tags=("kernel", "deltanet", "decode"),
    ),
    Optimization(
        name="fused-gdn-step",
        tagline="RMS norm + scale + gate + beta + state update in one kernel",
        description=(
            "Replaces 6+ separate Metal dispatches per DeltaNet step with a "
            "single fused kernel that does: RMS-norm(q,k), pre-compute g/beta, "
            "state decay, delta rule, state update, output projection. Uses "
            "fast::exp and rsqrt for the inner loop."
        ),
        use_case="Always on for Qwen3.5-27B decode.",
        caveats=(
            "Requires Dk divisible by 32, Hv divisible by n_groups — matches "
            "Qwen3.5 config; may need tweaking for other DeltaNet variants."
        ),
        speedup="Largest single win in the V2 stack",
        location="mlx_mtp/kernels/gdn.py: _make_fused_gdn_step_kernel",
        flag="(auto — enabled by patch_model)",
        tags=("kernel", "deltanet", "decode"),
    ),
    Optimization(
        name="v5-monolithic-compile",
        tagline="One mx.compile for the entire 64-layer forward",
        description=(
            "Compiles all 48 DeltaNet + 16 attention layers into a single "
            "graph. Eliminates Python dispatch between layers. Uses "
            "mx.put_along_axis for KV cache writes and mx.fast.rope with "
            "array offset so the graph stays traceable."
        ),
        use_case=(
            "Decode mode, after warmup. Stacks cleanly with fused kernels "
            "and MTP — the default path for `mlx serve`."
        ),
        caveats=(
            "Compiled graph cache costs ~16 GB extra memory (15.3 → 31.7 GB). "
            "First call is slow (graph trace + compile)."
        ),
        speedup="+1-2 tok/s over V2 kernels alone",
        location="mlx_mtp/kernels/gdn.py: gpu_generate",
        flag="(auto — enabled by patch_model)",
        tags=("compile", "decode"),
    ),
    Optimization(
        name="v7-gpu-resident-loop",
        tagline="Embed + forward + sample + cache update in ONE compiled graph",
        description=(
            "Goes further than V5: the entire autoregressive loop lives in a "
            "single compiled graph. Python dispatches ONCE for N tokens. "
            "Eliminates N-1 CPU→GPU round trips."
        ),
        use_case="Bulk generation where per-token latency matters.",
        caveats=(
            "Experimental. Fixed max-tokens baked into the graph — changing "
            "it retraces. Not wired into `mlx serve` by default."
        ),
        speedup="Measured in mlx_mtp/bench (run: mlx bench --mode v7)",
        location="mlx_mtp/kernels/gdn.py: gpu_generate (V7 path)",
        flag="mlx bench --mode v7",
        tags=("compile", "experimental"),
    ),
    # ------------------------------------------------------------------
    # Speculative decoding (the main headline wins)
    # ------------------------------------------------------------------
    Optimization(
        name="mtp-speculative",
        tagline="Qwen3.5's built-in MTP head drafts tokens — no separate draft model",
        description=(
            "Qwen3.5 ships an MTP (Multi-Token Prediction) head: a single "
            "transformer layer that predicts token t+2 from hidden_t and "
            "embed(t+1). We extract and load it, use it to draft, and verify "
            "with a T=2 forward pass of the main model. Accept keeps both "
            "tokens; reject re-runs T=1 with the correct token."
        ),
        use_case=(
            "Any long-form generation. Default mode for `mlx serve`. Works "
            "best on structured output (code, lists, stepwise reasoning) "
            "where draft accuracy is ≥75%."
        ),
        caveats=(
            "Low acceptance on open-ended creative text (~60%) still wins but "
            "less. Need mtp_weights.safetensors extracted first — run "
            "`mlx extract`."
        ),
        speedup="42.7 tok/s vs 29.5 baseline (1.45x) on Qwen3.5-27B-4bit",
        location="mlx_mtp/kernels/gdn.py: mtp_generate, mtp_generate_adaptive",
        flag="(default on — disable with --no-mtp)",
        tags=("speculative", "mtp", "headline"),
    ),
    Optimization(
        name="split-recurrence-rollback",
        tagline="Batch matmuls at T=N, split recurrence, zero-cost rollback on reject",
        description=(
            "Hybrid models (DeltaNet + attention) can't trim recurrent state "
            "like a KV cache. Solution: batch the matmuls at T=N (full "
            "bandwidth use), but execute the recurrence as N T=1 steps, "
            "saving an MLX array reference after each. On draft rejection, "
            "restore the saved reference — zero-copy because MLX arrays are "
            "immutable. KV caches trim their offset by k."
        ),
        use_case=(
            "Speculative decoding on any hybrid recurrent-attention model. "
            "Generalizes beyond Qwen3.5 — see mlx_mtp/speculative/rollback.py "
            "for the protocol."
        ),
        caveats=(
            "Adds ~1 ms per step from N extra GDN kernel dispatches. Breaks "
            "even above ~50% draft acceptance."
        ),
        speedup="Enables MTP speculative — without rollback, reject = full redo",
        location="mlx_mtp/speculative/rollback.py, mlx_mtp/kernels/gdn.py:mtp_generate_adaptive",
        flag="(auto — used whenever MTP is active)",
        tags=("speculative", "rollback", "headline"),
    ),
    Optimization(
        name="adaptive-chain-length",
        tagline="EMA per-position controller that shrinks the draft chain when tail rejects pile up",
        description=(
            "Tracks P(position k accepted) via exponential moving average. "
            "Stops extending the chain when EMA drops below STOP_THRESHOLD. "
            "Applies suppression hysteresis (don't flap), periodic reprobe "
            "(re-test shrunk positions every N steps), and ROLLBACK_WINDOW "
            "(shrink chain when tail was all-rejected N steps in a row)."
        ),
        use_case=(
            "Variable-difficulty prompts. Chain grows to 5 on predictable "
            "text, shrinks to 1-2 on hard tokens. Removes the need to hand-"
            "tune max_chain per prompt."
        ),
        caveats=(
            "Controller adds negligible overhead but has internal state — "
            "reset between unrelated requests if you want deterministic "
            "latency profiles."
        ),
        speedup="Realized via acceptance gain — 51.1 tok/s (vanilla, thresh=0.8)",
        location="mlx_mtp/speculative/adaptive.py: AdaptiveMTPController",
        flag=(
            "Env: AMTP_EMA_ALPHA, AMTP_STOP_THRESHOLD, AMTP_SUPPRESS_WINDOW, "
            "AMTP_ROLLBACK_WINDOW, AMTP_REPROBE_INTERVAL"
        ),
        tags=("speculative", "adaptive"),
    ),
    Optimization(
        name="mtp-head-bank",
        tagline="Multiple sibling MTP heads (noise-perturbed), route the best one per step",
        description=(
            "Clones the base MTP head K times. Each clone adds N(0, sigma*std) "
            "noise to floating-point scales/biases/norms (integer-packed 4-bit "
            "weights stay identical — perturbing them would break the "
            "quantization scheme). A HeadBankController tracks rolling "
            "acceptance per head, optionally per-position, and routes to the "
            "best head after a warmup phase with ε-greedy exploration."
        ),
        use_case=(
            "Cheap diversity without retraining. Surrogate for vLLM's flow "
            "that re-quantizes from perturbed bf16."
        ),
        caveats=(
            "Each extra head costs ~265 MB of weights. K=5 is the default; "
            "K=1 means no bank, which is functionally equivalent to plain "
            "MTP."
        ),
        speedup="Small — main win is avoiding pathological head choices",
        location="mlx_mtp/speculative/adaptive.py: HeadBankController, load_mtp_bank",
        flag="--mtp-heads K (default 5)  --no-mtp-per-pos-bank",
        tags=("speculative", "adaptive"),
    ),
    # ------------------------------------------------------------------
    # Experimental / research
    # ------------------------------------------------------------------
    Optimization(
        name="triple-vector-qmm",
        tagline="3 outputs per weight-tile read — amortize bandwidth across batched inputs",
        description=(
            "Custom Metal kernel for quantized_matmul that produces 3 "
            "independent outputs from one weight-tile read. Microbenchmarked "
            "at ~1.04x M=1 cost vs ~3.0x for naive three separate calls. "
            "Useful where you have 3 related queries (e.g. Q/K/V of a single "
            "head) to run against the same weight matrix."
        ),
        use_case=(
            "Experimental. Constraints: 4-bit, group_size=64, K % 512 = 0, "
            "N % 8 = 0. Dispatches to stock mx.quantized_matmul on violation."
        ),
        caveats="Not wired into the default decode path — opt-in via enable_triple_patch().",
        speedup="~3x for 3-vector batches vs 3 separate matmul calls",
        location="mlx_mtp/kernels/triple_kernel.py, triple_patch.py",
        flag="from mlx_mtp.kernels import enable_triple_patch",
        tags=("kernel", "experimental"),
    ),
    Optimization(
        name="socratic-signals",
        tagline="Per-token callback exposing KV stats, attention entropy, zone activations",
        description=(
            "Fork adds a token_callback to mlx_lm.generate_step that fires "
            "per token with access to logits, logprobs, KV cache, and "
            "attention weights. InternalsExtractor computes statistics on-"
            "device (mean, max, std, sparsity) aggregated by neurotransmitter "
            "zone (GLU/GABA/ACh/NE/DA) so only scalars cross the CPU bus."
        ),
        use_case=(
            "Socratic tuning: detect confidence collapse, attention drift, "
            "refusal direction activation in real-time. Zero overhead when "
            "callback is absent."
        ),
        caveats="~40% overhead in ZONES mode (16% sync + 24% extraction).",
        speedup="N/A — this is an observability feature, not a speedup",
        location="mlx_mtp/tools/internals.py, mlx-lm/mlx_lm/internals.py",
        flag="token_callback= in stream_generate",
        tags=("signals", "observability"),
    ),
]


def all_optimizations() -> list[Optimization]:
    return list(_OPTIMIZATIONS)


def by_name(name: str) -> Optimization | None:
    for o in _OPTIMIZATIONS:
        if o.name == name:
            return o
    return None


def by_tag(tag: str) -> list[Optimization]:
    return [o for o in _OPTIMIZATIONS if tag in o.tags]
