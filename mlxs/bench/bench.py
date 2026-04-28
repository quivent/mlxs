"""
Unified benchmark module for mlxs.

Modes (select via --mode):
  v7      - V7 speculative decoding benchmark (bench_v7.py)
  v5      - MTP V5 split-recurrence rollback benchmark (mtp_v5_bench.py)
  profile - Non-matmul gap profiler (profile_gap_v2.py)
  adaptive - Run adaptive MTP controller (run_adaptive_mtp.py)
"""

import argparse
import sys
import time
import json
import mlx.core as mx
import mlx.nn as nn
import mlx_lm


# --- V7 Benchmark ---

PROMPT_V7 = "Explain the theory of general relativity in detail, covering spacetime curvature, the equivalence principle, and gravitational waves."
MAX_TOKENS_V7 = 256
WARMUP_TOKENS_V7 = 16


def measure_memory():
    mx.metal.reset_peak_memory()
    mx.eval(mx.zeros(1))
    return mx.metal.get_peak_memory() / 1e9


def bench_generate(model, tokenizer, prompt, max_tokens, draft_model=None, num_draft_tokens=None, label=""):
    """Run generation and measure throughput."""
    mx.metal.reset_peak_memory()

    kwargs = {"max_tokens": max_tokens, "verbose": False}
    if draft_model is not None:
        kwargs["draft_model"] = draft_model
        kwargs["num_draft_tokens"] = num_draft_tokens

    # Warmup
    _ = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=WARMUP_TOKENS_V7, verbose=False)
    mx.metal.reset_peak_memory()

    # Timed run
    t0 = time.perf_counter()
    output = mlx_lm.generate(model, tokenizer, prompt=prompt, **kwargs)
    mx.eval(mx.zeros(1))  # sync
    t1 = time.perf_counter()

    elapsed = t1 - t0
    # Count output tokens
    out_tokens = len(tokenizer.encode(output)) - len(tokenizer.encode(prompt))
    if out_tokens <= 0:
        out_tokens = max_tokens  # fallback estimate
    tps = out_tokens / elapsed
    peak_mem = mx.metal.get_peak_memory() / 1e9

    return {
        "label": label,
        "tokens": out_tokens,
        "elapsed_s": round(elapsed, 3),
        "tok_per_s": round(tps, 1),
        "peak_mem_gb": round(peak_mem, 2),
        "output_preview": output[:200],
    }


def bench_stream(model, tokenizer, prompt, max_tokens, draft_model=None, num_draft_tokens=None, label=""):
    """Run streaming generation to measure per-token timing and acceptance rate."""
    kwargs = {"max_tokens": max_tokens}
    if draft_model is not None:
        kwargs["draft_model"] = draft_model
        kwargs["num_draft_tokens"] = num_draft_tokens

    # Warmup
    for _ in mlx_lm.stream_generate(model, tokenizer, prompt=prompt, max_tokens=WARMUP_TOKENS_V7):
        pass
    mx.metal.reset_peak_memory()

    t0 = time.perf_counter()
    n_tokens = 0
    n_draft = 0
    n_total = 0
    prompt_tps = 0.0

    for resp in mlx_lm.stream_generate(model, tokenizer, prompt=prompt, **kwargs):
        n_total += 1
        if resp.from_draft:
            n_draft += 1
        if resp.prompt_tps > 0:
            prompt_tps = resp.prompt_tps
        if resp.finish_reason:
            break

    t1 = time.perf_counter()
    elapsed = t1 - t0
    tps = n_total / elapsed if elapsed > 0 else 0
    accept_rate = n_draft / n_total if n_total > 0 else 0
    peak_mem = mx.metal.get_peak_memory() / 1e9

    return {
        "label": label,
        "tokens": n_total,
        "elapsed_s": round(elapsed, 3),
        "tok_per_s": round(tps, 1),
        "accept_rate": round(accept_rate, 3),
        "draft_tokens": n_draft,
        "prompt_tps": round(prompt_tps, 1),
        "peak_mem_gb": round(peak_mem, 2),
    }


def run_v7(main_model: str, draft_model: str, prompt: str = PROMPT_V7, max_tokens: int = MAX_TOKENS_V7):
    print("=" * 70)
    print("V7 Benchmark: Speculative Decoding for Qwen3.5-27B")
    print("=" * 70)

    # Load main model
    print(f"\nLoading main model: {main_model}")
    model, tokenizer = mlx_lm.load(main_model)
    print(f"  Peak memory after load: {mx.metal.get_peak_memory() / 1e9:.1f} GB")

    results = []

    # --- Benchmark 1: Stock baseline ---
    print("\n[1/6] Stock mlx_lm baseline...")
    r = bench_stream(model, tokenizer, prompt, max_tokens, label="Stock baseline")
    results.append(r)
    print(f"  {r['tok_per_s']} tok/s, {r['peak_mem_gb']} GB")

    # --- Benchmark 2: V5 monolithic compile ---
    print("\n[2/6] V5 monolithic compile...")
    from mlxs.kernels.gdn import patch_model, unpatch_model
    patch_model(model)
    r = bench_stream(model, tokenizer, prompt, max_tokens, label="V5 monolithic")
    results.append(r)
    print(f"  {r['tok_per_s']} tok/s, {r['peak_mem_gb']} GB")
    unpatch_model(model)

    # Load draft model
    print(f"\nLoading draft model: {draft_model}")
    draft_model_obj, _ = mlx_lm.load(draft_model)
    print(f"  Peak memory after draft load: {mx.metal.get_peak_memory() / 1e9:.1f} GB")

    # --- Benchmark 3: Stock + spec decode, sweep n ---
    for n in [2, 3, 4, 5, 6]:
        print(f"\n[3.{n}/6] Stock + spec decode (n={n})...")
        r = bench_stream(model, tokenizer, prompt, max_tokens,
                        draft_model=draft_model_obj, num_draft_tokens=n,
                        label=f"Stock + spec(n={n})")
        results.append(r)
        print(f"  {r['tok_per_s']} tok/s, accept={r['accept_rate']:.1%}, {r['peak_mem_gb']} GB")

    # --- Benchmark 4: V5 + spec decode (best n from above) ---
    best_spec = max([r for r in results if "spec" in r["label"]], key=lambda r: r["tok_per_s"])
    best_n = int(best_spec["label"].split("n=")[1].rstrip(")"))
    print(f"\n[4/6] V5 + spec decode (n={best_n}, best from sweep)...")
    patch_model(model)
    r = bench_stream(model, tokenizer, prompt, max_tokens,
                    draft_model=draft_model_obj, num_draft_tokens=best_n,
                    label=f"V5 + spec(n={best_n})")
    results.append(r)
    print(f"  {r['tok_per_s']} tok/s, accept={r['accept_rate']:.1%}, {r['peak_mem_gb']} GB")
    unpatch_model(model)

    # --- Correctness check ---
    print("\n[5/6] Correctness check (greedy decode)...")
    test_prompt = "The meaning of life is"
    out_stock = mlx_lm.generate(model, tokenizer, prompt=test_prompt, max_tokens=50, verbose=False, temperature=0.0)
    out_spec = mlx_lm.generate(model, tokenizer, prompt=test_prompt, max_tokens=50, verbose=False,
                               draft_model=draft_model_obj, num_draft_tokens=3, temp=0.0)
    match = out_stock == out_spec
    print(f"  Greedy match: {match}")
    if not match:
        print(f"  Stock:  {out_stock[:100]}")
        print(f"  Spec:   {out_spec[:100]}")

    # --- Summary ---
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Config':<30} {'tok/s':>8} {'Accept':>8} {'Memory':>8}")
    print("-" * 70)
    baseline_tps = results[0]["tok_per_s"]
    for r in results:
        accept = f"{r.get('accept_rate', 0):.1%}" if r.get('accept_rate', 0) > 0 else "N/A"
        speedup = r["tok_per_s"] / baseline_tps if baseline_tps > 0 else 0
        print(f"{r['label']:<30} {r['tok_per_s']:>7.1f} {accept:>8} {r['peak_mem_gb']:>7.1f}G  ({speedup:.2f}x)")

    # Theoretical analysis
    print(f"\nTheoretical bandwidth min: 40.8 tok/s (13.4 GB @ 546 GB/s)")
    print(f"Achievable at 85% sustained: 34.6 tok/s")

    # Save results
    with open("bench_v7_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nResults saved to bench_v7_results.json")


# --- V5 Benchmark ---

class GDNRollbackLayer:
    """Wraps a Qwen3.5 DecoderLayer (with GatedDeltaNet) for split recurrence.

    The split: input_proj and output_proj run batched at T=N.
    Only the conv1d+GDN recurrence runs at T=1 per token.
    """

    def __init__(self, decoder_layer, cache_entry):
        self.layer = decoder_layer
        self.gdn = decoder_layer.linear_attn
        self.mlp = decoder_layer.mlp
        self.cache = cache_entry  # ArraysCache [conv_state, rnn_state]

    def input_proj(self, x):
        # Full layer forward but we need to split it.
        # Actually the RecurrentLayer protocol wants us to split
        # projections from recurrence. But the GDN fuses everything.
        # Simplest approach: just return x. We'll do the full GDN
        # call in recurrence_step with T=1.
        return x

    def recurrence_step(self, x_t, state):
        """Run the full GDN layer on a single token.
        x_t: (B, 1, D) — one token of hidden states.
        state: (conv_state, rnn_state) tuple.
        """
        # Set cache to current state
        self.cache[0] = state[0]
        self.cache[1] = state[1]

        # Use the layernorm + GDN + MLP pipeline
        residual = x_t
        h = self.layer.input_layernorm(x_t)
        h = self.gdn(h, mask=None, cache=self.cache)
        h = residual + h

        residual = h
        h = self.layer.post_attention_layernorm(h)
        h = self.layer.mlp(h)
        h = residual + h

        # Return new state (immutable refs from cache)
        new_state = (self.cache[0], self.cache[1])
        return h, new_state

    def output_proj(self, x):
        return x  # Already done in recurrence_step

    def get_state(self):
        return (self.cache[0], self.cache[1])

    def set_state(self, state):
        self.cache[0] = state[0]
        self.cache[1] = state[1]


class AttnLayerWrapper:
    """Wraps an attention DecoderLayer for the split_recurrence protocol."""

    def __init__(self, decoder_layer, cache_entry):
        self.layer = decoder_layer
        self.cache = cache_entry

    def forward(self, x, cache):
        # Full attention layer forward
        residual = x
        h = self.layer.input_layernorm(x)
        h = self.layer.self_attn(h, mask=None, cache=self.cache)
        h = residual + h

        residual = h
        h = self.layer.post_attention_layernorm(h)
        h = self.layer.mlp(h)
        h = residual + h
        return h


def wrap_model(text_model, cache):
    """Wrap all layers for split_recurrence_forward."""
    wrapped = []
    for i, (layer, c) in enumerate(zip(text_model.layers, cache)):
        if layer.is_linear:
            wrapped.append(("recurrent", GDNRollbackLayer(layer, c)))
        else:
            wrapped.append(("attention", AttnLayerWrapper(layer, c)))
    return wrapped


def mtp_generate_rollback(model, tokenizer, prompt, max_tokens=128,
                          mtp_head=None, verbose=True):
    """MTP speculative decode with zero-cost rollback on rejection."""
    from mlxs.kernels.gdn import load_mtp, MTPHead, fused_gdn_step, fused_conv1d_silu, _fused_conv1d_silu, _fused_gdn_step
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    if hasattr(model, 'language_model'):
        text_model = model.language_model.model
        lm_head_fn = lambda h: model.language_model.lm_head(text_model.norm(h))
        lm_head = model.language_model.lm_head
    else:
        text_model = model.model
        lm_head_fn = lambda h: model.lm_head(text_model.norm(h))
        lm_head = model.lm_head

    if mtp_head is None:
        mtp_head = load_mtp(model)

    prompt_tokens = tokenizer.encode(prompt)
    cache = make_prompt_cache(model)
    layers = text_model.layers

    # --- Standard prefill (S>1, can't use split recurrence efficiently) ---
    t0 = time.perf_counter()
    h = text_model.embed_tokens(mx.array(prompt_tokens)[None])
    fa = create_attention_mask(h, cache[text_model.fa_idx])
    ss = create_ssm_mask(h, cache[text_model.ssm_idx])
    for layer, c in zip(layers, cache):
        h = layer(h, mask=(ss if layer.is_linear else fa), cache=c)
    logits = lm_head(text_model.norm(h))
    mx.eval(logits)
    token = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(token)
    t_prefill = time.perf_counter() - t0
    if verbose:
        print(f"Prefill: {len(prompt_tokens)} tokens, {t_prefill*1000:.0f}ms")

    # First MTP draft
    embed = text_model.embed_tokens(token.reshape(1)).reshape(1, 1, -1)
    mtp_logits, _ = mtp_head(h[:, -1:, :], embed, lm_head)
    draft = mx.argmax(mtp_logits[:, -1, :], axis=-1)
    mx.eval(draft)

    generated = [token.item()]
    n_accepted = 0
    n_rejected = 0
    n_steps = 0

    t_gen = time.perf_counter()
    while len(generated) < max_tokens:
        n_steps += 1

        # --- Save state for rollback (zero-copy refs) ---
        saved_states = []
        for layer, c in zip(layers, cache):
            if layer.is_linear:
                saved_states.append((c[0], c[1]))
            else:
                saved_states.append(c.offset)

        # --- T=2 verify: [token, draft] ---
        inp = mx.concatenate([token.reshape(1, 1), draft.reshape(1, 1)], axis=1)
        h2 = text_model.embed_tokens(inp)
        fa = create_attention_mask(h2, cache[text_model.fa_idx])
        ss = create_ssm_mask(h2, cache[text_model.ssm_idx])

        # --- Split recurrence: process token-by-token through DeltaNet layers,
        #     batch through attention layers ---
        mid_states = []  # DeltaNet state after token 0

        for layer, c in zip(layers, cache):
            if layer.is_linear:
                gdn = layer.linear_attn
                B_s = h2.shape[0]

                # --- Batched residual + layernorm + input_proj (T=2, one matmul) ---
                residual_gdn = h2
                h_ln = layer.input_layernorm(h2)  # (B, 2, D)

                # Full GDN input projection at T=2 (the expensive matmul)
                if hasattr(gdn, '_fused_w'):
                    combined = mx.quantized_matmul(
                        h_ln, gdn._fused_w, gdn._fused_s, gdn._fused_bi,
                        group_size=gdn._fused_gs, bits=gdn._fused_bits)
                else:
                    # Not patched — run full layer per token (fallback)
                    h_tok = layer(h2[:, 0:1, :], mask=None, cache=c)
                    mid_states.append((c[0], c[1]))
                    h_draft = layer(h2[:, 1:2, :], mask=None, cache=c)
                    h2 = mx.concatenate([h_tok, h_draft], axis=1)
                    continue

                qkv = combined[..., :gdn._qkv_end]
                z = combined[..., gdn._qkv_end:gdn._z_end].reshape(B_s, 2, gdn.num_v_heads, gdn.head_v_dim)
                b = combined[..., gdn._z_end:gdn._b_end]
                a = combined[..., gdn._b_end:]

                # --- Split conv1d + GDN recurrence: T=1 per token ---
                conv_state = c[0] if c[0] is not None else mx.zeros((B_s, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=h2.dtype)
                rnn_state = c[1]

                gdn_outs = []
                for t in range(2):
                    qkv_t = qkv[:, t:t+1, :]

                    # Conv1d + SiLU (T=1, fused kernel)
                    if _fused_conv1d_silu is not None:
                        conv_out, conv_state = fused_conv1d_silu(conv_state, qkv_t, gdn._conv_w_flat)
                    else:
                        conv_input = mx.concatenate([conv_state, qkv_t], axis=1)
                        conv_state = conv_input[:, -(gdn.conv_kernel_size - 1):]
                        conv_out = nn.silu(gdn.conv1d(conv_input))

                    # Split conv_out -> q, k, v
                    q_raw = conv_out[..., :gdn.key_dim].reshape(B_s, 1, gdn.num_k_heads, gdn.head_k_dim)
                    k_raw = conv_out[..., gdn.key_dim:2*gdn.key_dim].reshape(B_s, 1, gdn.num_k_heads, gdn.head_k_dim)
                    v = conv_out[..., 2*gdn.key_dim:].reshape(B_s, 1, gdn.num_v_heads, gdn.head_v_dim)

                    # GDN step (T=1, fused kernel)
                    if _fused_gdn_step is not None and mx.default_device() == mx.gpu:
                        out_t, rnn_state = fused_gdn_step(
                            q_raw, k_raw, v,
                            a[:, t:t+1, :], b[:, t:t+1, :],
                            gdn._A_exp, gdn.dt_bias, rnn_state, None)
                    else:
                        from mlx_lm.models.gated_delta import gated_delta_update
                        inv_scale = gdn.head_k_dim ** -0.5
                        q_n = (inv_scale ** 2) * mx.fast.rms_norm(q_raw, None, 1e-6)
                        k_n = inv_scale * mx.fast.rms_norm(k_raw, None, 1e-6)
                        out_t, rnn_state = gated_delta_update(
                            q_n, k_n, v, a[:, t:t+1, :], b[:, t:t+1, :],
                            gdn.A_log, gdn.dt_bias, rnn_state, None, use_kernel=True)

                    gdn_outs.append(out_t)

                    if t == 0:
                        # Save mid-state (after token 0, before draft)
                        mid_states.append((conv_state, rnn_state))

                c[0] = conv_state
                c[1] = rnn_state

                # --- Batched output_proj + norm (T=2, one matmul) ---
                gdn_cat = mx.concatenate(gdn_outs, axis=1)  # (B, 2, Hv, Dv)
                gdn_normed = gdn.norm(gdn_cat, z)
                gdn_projected = gdn.out_proj(gdn_normed.reshape(B_s, 2, -1))

                h2 = residual_gdn + gdn_projected

                # --- Batched MLP (T=2) ---
                residual_mlp = h2
                h2 = residual_mlp + layer.mlp(layer.post_attention_layernorm(h2))

            else:
                h2 = layer(h2, mask=fa, cache=c)

        logits2 = lm_head(text_model.norm(h2))
        verify = mx.argmax(logits2[:, 0, :], axis=-1)
        bonus = mx.argmax(logits2[:, 1, :], axis=-1)

        # Pipeline MTP draft for accept case
        embed_bonus = text_model.embed_tokens(bonus.reshape(1)).reshape(1, 1, -1)
        mtp_logits_b, _ = mtp_head(h2[:, -1:, :], embed_bonus, lm_head)
        next_draft = mx.argmax(mtp_logits_b[:, -1, :], axis=-1)

        mx.eval(verify, bonus, next_draft)

        if verify.item() == draft.item():
            # ACCEPT — hot path
            generated.append(draft.item())
            generated.append(bonus.item())
            n_accepted += 1
            token = bonus
            draft = next_draft
        else:
            # REJECT — zero-cost rollback to mid-state
            j = 0
            for layer, c in zip(layers, cache):
                if layer.is_linear:
                    c[0], c[1] = mid_states[j]
                    j += 1
                else:
                    c.offset -= 1  # trim draft token

            # verify already has the correct token. h2[:, 0:1] is hidden after token 0.
            correct = verify
            embed_c = text_model.embed_tokens(correct.reshape(1)).reshape(1, 1, -1)
            mtp_logits_r, _ = mtp_head(h2[:, 0:1, :], embed_c, lm_head)
            draft = mx.argmax(mtp_logits_r[:, -1, :], axis=-1)
            mx.eval(correct, draft)
            generated.append(correct.item())
            n_rejected += 1
            token = correct

        if token.item() == tokenizer.eos_token_id:
            break

    gen_time = time.perf_counter() - t_gen
    n = len(generated)

    eos = tokenizer.eos_token_id
    if eos is not None and eos in generated:
        generated = generated[:generated.index(eos)]
        n = len(generated)

    output = tokenizer.decode(generated)
    if verbose:
        tps = n / gen_time
        total = n_accepted + n_rejected
        print(f"Generate: {n} tokens, {gen_time*1000:.0f}ms ({tps:.1f} tok/s)")
        print(f"Accept: {n_accepted}/{total} ({n_accepted/max(total,1)*100:.1f}%)")
        print(f"Reject: {n_rejected}/{total} ({n_rejected/max(total,1)*100:.1f}%)")
        print(f"Tokens per step: {n/max(total,1):.2f}")
    return output


def run_v5(main_model: str, prompt: str = "Explain the theory of general relativity in detail.", max_tokens: int = 128):
    from mlxs.kernels.gdn import load_mtp
    from mlx_lm import load

    model, tok = load(main_model)
    mtp = load_mtp(model)

    # Warmup
    mtp_generate_rollback(model, tok, "hi", max_tokens=8, mtp_head=mtp, verbose=False)

    print("=" * 60)
    print("MTP + Split-Recurrence Rollback (zero-cost reject)")
    print("=" * 60)
    mtp_generate_rollback(model, tok, prompt, max_tokens=max_tokens, mtp_head=mtp, verbose=True)


# --- Profile Gap V2 ---

def time_batched(fn, n_reps=200, warmup=3, iters=10):
    """
    Time an operation by running it n_reps times, then ONE mx.eval().
    Returns per-op microseconds (total_time / n_reps).
    """
    # Warmup
    for _ in range(warmup):
        results = [fn() for _ in range(n_reps)]
        flat = []
        for r in results:
            if isinstance(r, tuple):
                flat.extend(r)
            else:
                flat.append(r)
        mx.eval(*flat)

    # Timed runs
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        results = [fn() for _ in range(n_reps)]
        flat = []
        for r in results:
            if isinstance(r, tuple):
                flat.extend(r)
            else:
                flat.append(r)
        mx.eval(*flat)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6 / n_reps)

    times.sort()
    # Use median
    return times[len(times) // 2]


def time_batched_baseline(n_reps=200, warmup=3, iters=10):
    """Measure the baseline overhead of creating n_reps trivial results + eval."""
    dummy = mx.array([1.0])
    mx.eval(dummy)

    for _ in range(warmup):
        results = [dummy + 0 for _ in range(n_reps)]
        mx.eval(*results)

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        results = [dummy + 0 for _ in range(n_reps)]
        mx.eval(*results)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6 / n_reps)

    times.sort()
    return times[len(times) // 2]


def run_profile(main_model: str):
    from mlxs.kernels.gdn import patch_model, fused_conv1d_silu, fused_gdn_step

    print("Loading model...")
    model, tok = mlx_lm.load(main_model)
    print("Patching model...")
    patch_model(model)
    print()

    if hasattr(model, 'language_model'):
        layers = model.language_model.model.layers
    else:
        layers = model.model.layers

    delta_layer = None
    attn_layer = None
    for layer in layers:
        if hasattr(layer, 'is_linear') and layer.is_linear and delta_layer is None:
            delta_layer = layer
        elif hasattr(layer, 'self_attn') and attn_layer is None:
            attn_layer = layer

    n_delta = sum(1 for l in layers if hasattr(l, 'is_linear') and l.is_linear)
    n_attn = sum(1 for l in layers if hasattr(l, 'self_attn') and not (hasattr(l, 'is_linear') and l.is_linear))

    print(f"Layer counts: {n_delta} DeltaNet, {n_attn} attention")

    # Measure baseline
    baseline = time_batched_baseline()
    print(f"Baseline per-op overhead: {baseline:.1f} us")
    print()

    dtype = mx.bfloat16
    N_REPS = 200

    # ==================== DeltaNet profiling ====================
    attn_mod = delta_layer.linear_attn
    Hv = attn_mod.num_v_heads
    Hk = attn_mod.num_k_heads
    Dv = attn_mod.head_v_dim
    Dk = attn_mod.head_k_dim
    kd = attn_mod.key_dim
    vd = Hv * Dv
    conv_dim = attn_mod.conv_dim

    # Inputs
    qkv_in = mx.random.normal((1, 1, conv_dim), dtype=dtype)
    z = mx.random.normal((1, 1, Hv, Dv), dtype=dtype)
    bv = mx.random.normal((1, 1, Hv), dtype=dtype)
    av = mx.random.normal((1, 1, Hv), dtype=dtype)
    conv_state = mx.random.normal((1, attn_mod.conv_kernel_size - 1, conv_dim), dtype=dtype)
    rnn_state = mx.random.normal((1, Hv, Dv, Dk), dtype=dtype)
    x_hidden = mx.random.normal((1, 1, 3584), dtype=dtype)
    r_hidden = mx.random.normal((1, 1, 3584), dtype=dtype)

    cw = attn_mod._conv_w_flat
    ae = attn_mod._A_exp
    db = attn_mod.dt_bias
    nw = attn_mod.norm.weight
    ne = attn_mod.norm.eps

    # Pre-compute intermediate results for isolated op timing
    co, new_cs = fused_conv1d_silu(conv_state, qkv_in, cw)
    qr = co[..., :kd].reshape(1, 1, Hk, Dk)
    kr = co[..., kd:2*kd].reshape(1, 1, Hk, Dk)
    v_delta = co[..., 2*kd:].reshape(1, 1, Hv, Dv)
    gdn_out, new_rnn = fused_gdn_step(qr, kr, v_delta, av, bv, ae, db, rnn_state, None)
    normed = mx.fast.rms_norm(gdn_out, nw, ne)
    silu_z = nn.silu(z)
    gate_out = silu_z * normed

    isz_delta = delta_layer.mlp.gate_proj.weight.shape[0]
    gu_delta = mx.random.normal((1, 1, isz_delta * 2), dtype=dtype)

    mx.eval(qkv_in, z, bv, av, conv_state, rnn_state, x_hidden, r_hidden,
            co, qr, kr, v_delta, gdn_out, normed, silu_z, gate_out, gu_delta)

    delta_results = {}

    print("=" * 70)
    print(f"DELTANET LAYER PROFILING (batched {N_REPS}x, x{n_delta} layers)")
    print("=" * 70)

    # 1. fused_conv1d_silu
    delta_results['fused_conv1d_silu'] = time_batched(
        lambda: fused_conv1d_silu(conv_state, qkv_in, cw), N_REPS)

    # 2. fused_gdn_step
    delta_results['fused_gdn_step'] = time_batched(
        lambda: fused_gdn_step(qr, kr, v_delta, av, bv, ae, db, rnn_state, None), N_REPS)

    # 3. silu(z) * rms_norm(out)
    delta_results['silu_x_rms_norm'] = time_batched(
        lambda: nn.silu(z) * mx.fast.rms_norm(gdn_out, nw, ne), N_REPS)

    delta_results['  silu_only'] = time_batched(
        lambda: nn.silu(z), N_REPS)

    delta_results['  rms_norm_only'] = time_batched(
        lambda: mx.fast.rms_norm(gdn_out, nw, ne), N_REPS)

    delta_results['  multiply_only'] = time_batched(
        lambda: silu_z * normed, N_REPS)

    # 4. Splits/reshapes
    delta_results['splits_reshapes'] = time_batched(
        lambda: (co[..., :kd].reshape(1,1,Hk,Dk),
                 co[..., kd:2*kd].reshape(1,1,Hk,Dk),
                 co[..., 2*kd:].reshape(1,1,Hv,Dv)), N_REPS)

    # 5. Reshape before out_proj
    delta_results['reshape_out'] = time_batched(
        lambda: gate_out.reshape(1, 1, vd), N_REPS)

    # 6. Residual add
    delta_results['residual_add'] = time_batched(
        lambda: x_hidden + r_hidden, N_REPS)

    # 7. Projection slices
    combined = mx.random.normal((1, 1, attn_mod._b_end + Hv), dtype=dtype)
    mx.eval(combined)
    qkv_end = attn_mod._qkv_end
    z_end = attn_mod._z_end
    b_end = attn_mod._b_end
    delta_results['projection_slices'] = time_batched(
        lambda: (combined[..., :qkv_end],
                 combined[..., qkv_end:z_end].reshape(1,1,Hv,Dv),
                 combined[..., z_end:b_end],
                 combined[..., b_end:]), N_REPS)

    # 8. MLP silu gate
    delta_results['mlp_silu_gate'] = time_batched(
        lambda: nn.silu(gu_delta[..., :isz_delta]) * gu_delta[..., isz_delta:], N_REPS)

    print(f"\n{'Operation':<35} {'Per-op (us)':>11} {'x{} (us)'.format(n_delta):>14} {'x{} (ms)'.format(n_delta):>12}")
    print("-" * 76)

    gap_ops_delta = ['fused_conv1d_silu', 'fused_gdn_step', 'silu_x_rms_norm',
                     'splits_reshapes', 'reshape_out', 'residual_add',
                     'projection_slices', 'mlp_silu_gate']
    delta_gap_total = 0
    for name, us in delta_results.items():
        is_gap = name in gap_ops_delta
        total = us * n_delta
        print(f"  {name:<33} {us:>9.2f}   {total:>12.1f}   {total/1000:>10.3f}")
        if is_gap:
            delta_gap_total += total

    # Two residual adds per layer
    extra_residual = delta_results['residual_add'] * n_delta
    delta_gap_total += extra_residual  # second residual

    print(f"\n  Note: 2 residual adds per layer (h2=x+r, out=h2+m)")
    print(f"  DeltaNet gap subtotal: {delta_gap_total:.0f} us ({delta_gap_total/1000:.3f} ms)")

    # ==================== Attention profiling ====================
    sa = attn_layer.self_attn
    nh = sa.num_attention_heads
    nkv = sa.num_key_value_heads
    hd = sa.head_dim
    scale = sa.scale
    max_len = 256
    offset_val = 100

    q = mx.random.normal((1, nh, 1, hd), dtype=dtype)
    k = mx.random.normal((1, nkv, 1, hd), dtype=dtype)
    v_attn = mx.random.normal((1, nkv, 1, hd), dtype=dtype)
    gate_attn = mx.random.normal((1, 1, nh * hd), dtype=dtype)
    cache_k = mx.zeros((1, nkv, max_len, hd), dtype=dtype)
    cache_v = mx.zeros((1, nkv, max_len, hd), dtype=dtype)
    offset = mx.array(offset_val)
    idx = offset.reshape(1, 1, 1, 1)

    rq = mx.fast.rope(q, 32, traditional=False, base=100000.0, scale=1.0, offset=offset)
    rk = mx.fast.rope(k, 32, traditional=False, base=100000.0, scale=1.0, offset=offset)
    ck = mx.put_along_axis(cache_k, idx, rk, axis=2)
    cv = mx.put_along_axis(cache_v, idx, v_attn, axis=2)
    positions = mx.arange(max_len)
    mask = positions[None, None, None, :] <= offset
    sdpa_out = mx.fast.scaled_dot_product_attention(rq, ck, cv, scale=scale, mask=mask)
    flat_out = sdpa_out.transpose(0, 2, 1, 3).reshape(1, 1, nh * hd)
    sig_gate = mx.sigmoid(gate_attn)
    gated_out = flat_out * sig_gate

    q_pre = mx.random.normal((1, 1, nh, hd), dtype=dtype)
    k_pre = mx.random.normal((1, 1, nkv, hd), dtype=dtype)
    v_pre = mx.random.normal((1, 1, nkv, hd), dtype=dtype)

    isz_attn = attn_layer.mlp.gate_proj.weight.shape[0]
    gu_attn = mx.random.normal((1, 1, isz_attn * 2), dtype=dtype)

    x_attn = mx.random.normal((1, 1, 3584), dtype=dtype)
    r_attn = mx.random.normal((1, 1, 3584), dtype=dtype)

    q_dim = nh * hd * 2
    k_dim_total = nkv * hd
    total_proj = q_dim + k_dim_total + nkv * hd
    fused_proj = mx.random.normal((1, 1, total_proj), dtype=dtype)

    qnw = sa.q_norm.weight
    qne = sa.q_norm.eps

    mx.eval(q, k, v_attn, gate_attn, cache_k, cache_v, offset, idx,
            rq, rk, ck, cv, mask, sdpa_out, flat_out, sig_gate, gated_out,
            q_pre, k_pre, v_pre, gu_attn, x_attn, r_attn, fused_proj)

    attn_results = {}

    print()
    print("=" * 70)
    print(f"ATTENTION LAYER PROFILING (batched {N_REPS}x, x{n_attn} layers)")
    print("=" * 70)

    attn_results['rope_q_k'] = time_batched(
        lambda: (mx.fast.rope(q, 32, traditional=False, base=100000.0, scale=1.0, offset=offset),
                 mx.fast.rope(k, 32, traditional=False, base=100000.0, scale=1.0, offset=offset)), N_REPS)

    attn_results['kv_cache_update'] = time_batched(
        lambda: (mx.put_along_axis(cache_k, idx, rk, axis=2),
                 mx.put_along_axis(cache_v, idx, v_attn, axis=2)), N_REPS)

    attn_results['mask_creation'] = time_batched(
        lambda: mx.arange(max_len)[None, None, None, :] <= offset, N_REPS)

    attn_results['sdpa'] = time_batched(
        lambda: mx.fast.scaled_dot_product_attention(rq, ck, cv, scale=scale, mask=mask), N_REPS)

    attn_results['transpose_reshape'] = time_batched(
        lambda: sdpa_out.transpose(0, 2, 1, 3).reshape(1, 1, nh * hd), N_REPS)

    attn_results['sigmoid_x_output'] = time_batched(
        lambda: flat_out * mx.sigmoid(gate_attn), N_REPS)

    attn_results['  sigmoid_only'] = time_batched(
        lambda: mx.sigmoid(gate_attn), N_REPS)

    attn_results['  gate_mul_only'] = time_batched(
        lambda: flat_out * sig_gate, N_REPS)

    attn_results['residual_add'] = time_batched(
        lambda: x_attn + r_attn, N_REPS)

    attn_results['mlp_silu_gate'] = time_batched(
        lambda: nn.silu(gu_attn[..., :isz_attn]) * gu_attn[..., isz_attn:], N_REPS)

    attn_results['pre_transpose_qkv'] = time_batched(
        lambda: (q_pre.transpose(0,2,1,3), k_pre.transpose(0,2,1,3), v_pre.transpose(0,2,1,3)), N_REPS)

    attn_results['attn_proj_slices'] = time_batched(
        lambda: (fused_proj[..., :q_dim].reshape(1,1,nh,hd*2),
                 fused_proj[..., q_dim:q_dim+k_dim_total].reshape(1,1,nkv,hd),
                 fused_proj[..., q_dim+k_dim_total:].reshape(1,1,nkv,hd)), N_REPS)

    gap_ops_attn = ['rope_q_k', 'kv_cache_update', 'mask_creation', 'sdpa',
                    'transpose_reshape', 'sigmoid_x_output', 'residual_add',
                    'mlp_silu_gate', 'pre_transpose_qkv', 'attn_proj_slices']

    print(f"\n{'Operation':<35} {'Per-op (us)':>11} {'x{} (us)'.format(n_attn):>14} {'x{} (ms)'.format(n_attn):>12}")
    print("-" * 76)

    attn_gap_total = 0
    for name, us in attn_results.items():
        is_gap = name in gap_ops_attn
        total = us * n_attn
        print(f"  {name:<33} {us:>9.2f}   {total:>12.1f}   {total/1000:>10.3f}")
        if is_gap:
            attn_gap_total += total

    # Two residual adds per attention layer too
    extra_res_attn = attn_results['residual_add'] * n_attn
    attn_gap_total += extra_res_attn

    print(f"\n  Note: 2 residual adds per layer")
    print(f"  Attention gap subtotal: {attn_gap_total:.0f} us ({attn_gap_total/1000:.3f} ms)")

    # ==================== Summary ====================
    print()
    print("=" * 70)
    print("TOTAL GAP BREAKDOWN")
    print("=" * 70)
    grand_total = delta_gap_total + attn_gap_total
    print(f"  DeltaNet ops ({n_delta} layers): {delta_gap_total/1000:.3f} ms")
    print(f"  Attention ops ({n_attn} layers): {attn_gap_total/1000:.3f} ms")
    print(f"  TOTAL measured gap:           {grand_total/1000:.3f} ms")
    print(f"  Expected gap:                 5.100 ms")

    # ==================== Top contributors ====================
    print()
    print("=" * 70)
    print("TOP CONTRIBUTORS (sorted by total cost)")
    print("=" * 70)

    all_ops = []
    # DeltaNet: count residual_add twice
    for name, us in delta_results.items():
        if name.startswith('  '): continue
        if name in gap_ops_delta:
            mult = 2 if name == 'residual_add' else 1
            all_ops.append((name, us, n_delta, us * n_delta * mult, 'delta'))
    for name, us in attn_results.items():
        if name.startswith('  '): continue
        if name in gap_ops_attn:
            mult = 2 if name == 'residual_add' else 1
            all_ops.append((name, us, n_attn, us * n_attn * mult, 'attn'))

    all_ops.sort(key=lambda x: -x[3])

    print(f"\n{'Rank':<6} {'Operation':<35} {'Type':<8} {'Per-layer':>10} {'Total (ms)':>12}")
    print("-" * 75)
    for i, (name, per_layer, count, total, ltype) in enumerate(all_ops, 1):
        print(f"  {i:<4} {name:<35} {ltype:<8} {per_layer:>8.2f}us  {total/1000:>10.3f}ms")

    # ==================== Optimization analysis ====================
    print()
    print("=" * 70)
    print("OPTIMIZATION OPPORTUNITIES")
    print("=" * 70)

    print("""
    1. fused_conv1d_silu: Custom Metal kernel, already optimized.
       Could potentially be folded into fused_gdn_step for 1 fewer dispatch.

    2. fused_gdn_step: Main GDN recurrence kernel. Already fused.
       The recurrence itself is irreducible compute.

    3. silu(z) * rms_norm(out): 3 separate GPU dispatches (silu, rms_norm, mul).
       CANDIDATE: Write a fused silu_mul_rms_norm Metal kernel.
       Expected savings: ~2 dispatch barriers.

    4. mlp_silu_gate: nn.silu(gu[:isz]) * gu[isz:] = 2 dispatches (silu, mul)
       plus a slice. CANDIDATE: Fuse into 1 kernel (SiLU-gate).

    5. residual_add: Simple elementwise add. 2x per layer.
       Hard to eliminate but can potentially be folded into adjacent norms
       (add+rms_norm → fused kernel, like in V6 attempt).

    6. sigmoid * output (attention): 2 dispatches.
       CANDIDATE: Fuse sigmoid+mul into 1 kernel.

    7. mask_creation (attention): Creates mask every call.
       CANDIDATE: Pre-compute mask once and slice, or use offset-based SDPA.

    8. Reshapes/slices/transposes: Mostly free (pointer arithmetic).
       Only transposes that copy data have cost.
    """)


# --- Adaptive MTP Runner ---

def _build_and_run(args, model, tok, bank, label=None):
    from mlxs.kernels.gdn import mtp_generate_adaptive
    from mlxs.speculative.adaptive import AdaptiveMTPController, HeadBankController

    adaptive = AdaptiveMTPController(max_positions=args.chain)
    bank_ctrl = HeadBankController(
        num_heads=len(bank),
        max_positions=args.chain,
        per_pos=args.per_pos_bank,
    )

    if label:
        print(f"\n### {label} ###")
    return mtp_generate_adaptive(
        model, tok, args.prompt,
        max_tokens=args.max_tokens,
        mtp_bank=bank,
        max_chain=args.chain,
        adaptive_ctrl=adaptive,
        bank_ctrl=bank_ctrl,
        use_adaptive=not args.no_adaptive,
        use_bank=not args.no_bank,
        conf_threshold=args.conf_threshold,
        verbose=True,
    )


def run_adaptive(args):
    """Run adaptive MTP controller (port of run_adaptive_mtp.py)."""
    from mlxs.kernels.gdn import patch_model
    from mlxs.speculative.adaptive import load_mtp_bank

    print(f"Loading {args.model} ...")
    model, tok = mlx_lm.load(args.model)
    patch_model(model)

    sigmas = [args.sigma_step * i for i in range(args.heads)]
    bank = load_mtp_bank(model, K=args.heads, sigmas=sigmas)

    print(f"\nPrompt: {args.prompt}")
    print(f"Config: chain={args.chain} heads={args.heads} "
          f"max_tokens={args.max_tokens}\n")

    if args.benchmark:
        # Run 4 variants: baseline / V1 conf / V2 perpos / V3 both
        # Warmup once to eliminate first-run compile cost
        print("### Warmup ###")
        saved_conf, saved_pp = args.conf_threshold, args.per_pos_bank
        args.conf_threshold = None
        args.per_pos_bank = False
        orig_tokens = args.max_tokens
        args.max_tokens = 16
        _build_and_run(args, model, tok, bank, label=None)
        args.max_tokens = orig_tokens

        # Baseline
        args.conf_threshold = None
        args.per_pos_bank = False
        _build_and_run(args, model, tok, bank, label="BASELINE (no gate, simple bank)")

        # V1: conf gate only
        args.conf_threshold = 0.6
        args.per_pos_bank = False
        _build_and_run(args, model, tok, bank, label="V1 (conf gate τ=0.6)")

        # V2: per-pos bank only
        args.conf_threshold = None
        args.per_pos_bank = True
        _build_and_run(args, model, tok, bank, label="V2 (per-(head,pos) bank)")

        # V3: both
        args.conf_threshold = 0.6
        args.per_pos_bank = True
        _build_and_run(args, model, tok, bank, label="V3 (conf gate + per-pos bank)")
    else:
        print("=" * 60)
        output = _build_and_run(args, model, tok, bank)
        print("=" * 60)
        print(output)


# --- Dispatcher ---

def main():
    parser = argparse.ArgumentParser(description="mlxs benchmark dispatcher")
    parser.add_argument("--mode", choices=["v7", "v5", "profile", "adaptive"], required=True,
                        help="Benchmark mode to run")
    from mlxs.models_registry import resolve as _resolve_alias
    parser.add_argument("--model", default=_resolve_alias("qwen"),
                        help="Main model path or HuggingFace repo")
    parser.add_argument("--draft-model", default=_resolve_alias("qwen-draft"),
                        help="Draft model for speculative decoding (v7 mode)")
    parser.add_argument("--prompt", default=None,
                        help="Generation prompt (uses mode-specific default if omitted)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Maximum tokens to generate")

    # Adaptive-specific args
    parser.add_argument("--heads", type=int, default=7)
    parser.add_argument("--chain", type=int, default=7)
    parser.add_argument("--no-adaptive", action="store_true")
    parser.add_argument("--no-bank", action="store_true")
    parser.add_argument("--conf-threshold", type=float, default=None,
                        help="Per-head logit confidence gate (V1).")
    parser.add_argument("--per-pos-bank", action="store_true",
                        help="Route heads via per-(head,position) EMA (V2).")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run 4-way benchmark: baseline, V1, V2, V3.")
    parser.add_argument("--sigma-step", type=float, default=0.005)

    args = parser.parse_args()

    if args.mode == "v7":
        prompt = args.prompt or PROMPT_V7
        max_tokens = args.max_tokens or MAX_TOKENS_V7
        run_v7(args.model, args.draft_model, prompt=prompt, max_tokens=max_tokens)

    elif args.mode == "v5":
        prompt = args.prompt or "Explain the theory of general relativity in detail."
        max_tokens = args.max_tokens or 128
        run_v5(args.model, prompt=prompt, max_tokens=max_tokens)

    elif args.mode == "profile":
        run_profile(args.model)

    elif args.mode == "adaptive":
        if args.prompt is None:
            args.prompt = "Explain how diffusion models work in plain English."
        if args.max_tokens is None:
            args.max_tokens = 128
        run_adaptive(args)


if __name__ == "__main__":
    main()
