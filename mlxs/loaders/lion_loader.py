"""mlxs.loaders.lion_loader — parse a `.lion` weight bundle.

References: lithos/docs/runtime/lion-format.md, lion-schema-llama-mlx4.md,
            decode/kernels.ls (canonical scalar positions).

A .lion file is an 80-byte header + canonical-ordered tensor cargo (64-B
aligned between tensors). For schema_id=2 (Llama MLX-4bit), a scalar tail
holding eps, inv_sqrt_d, theta, D is appended after the last tensor — or
shipped as a sibling `.scalar` sidecar for 70B (full copy doesn't fit).

Returns a `LionBundle` with:
    - weights_handle: mmap of the .lion (read-only, no slurp)
    - model_map:      {cargo_position: scalar_value} (the scalar tail)
    - tokenizer:      tokenizers.Tokenizer from sibling tokenizer.json

Bad bundle → exception at the byte offset of the problem. No swallowed errors.
"""
from __future__ import annotations

import math
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants — straight from lion-format.md and append_scalars.py
# ---------------------------------------------------------------------------
LION_MAGIC = b"LION"
LION_HEADER_SIZE = 80
SCHEMA_LLAMA_MLX4 = 2
SCALAR_SLOT_BYTES = 64

# Header field offsets (all u64 LE except magic + version u32 LE).
OFF_MAGIC = 0          # 4B ASCII
OFF_VERSION = 4        # u32 LE
OFF_SCHEMA = 8         # u64
OFF_N_LAYERS = 16
OFF_D_MODEL = 24
OFF_HEAD_DIM = 32
OFF_N_KV_HEADS = 40
OFF_D_FF = 48
OFF_VOCAB = 56
OFF_HASH_LO = 64
OFF_HASH_HI = 72


# ---------------------------------------------------------------------------
# Bundle dataclass
# ---------------------------------------------------------------------------
@dataclass
class LionHeader:
    version: int
    schema_id: int
    n_layers: int
    d_model: int
    head_dim: int
    n_kv_heads: int
    d_ff: int
    vocab: int
    cargo_hash_lo: int
    cargo_hash_hi: int


@dataclass
class LionBundle:
    path: Path
    sidecar_path: Path | None
    header: LionHeader
    weights_handle: mmap.mmap            # mmap of main .lion (cargo + scalar tail if folded)
    sidecar_handle: mmap.mmap | None     # mmap of `.scalar` sidecar, if any
    model_map: dict[int, Any]            # cargo position -> scalar value
    tokenizer: Any                       # tokenizers.Tokenizer

    @property
    def cargo_offset(self) -> int:
        return LION_HEADER_SIZE


# ---------------------------------------------------------------------------
# Header parse — strict, byte-offset errors
# ---------------------------------------------------------------------------
def _parse_header(buf: bytes, path: Path) -> LionHeader:
    if len(buf) < LION_HEADER_SIZE:
        raise ValueError(
            f"{path}: short header at offset 0: got {len(buf)} bytes, "
            f"need {LION_HEADER_SIZE}"
        )
    magic = bytes(buf[OFF_MAGIC:OFF_MAGIC + 4])
    if magic != LION_MAGIC:
        raise ValueError(
            f"{path}: bad magic at offset {OFF_MAGIC}: {magic!r} (expected b'LION')"
        )
    version = struct.unpack_from("<I", buf, OFF_VERSION)[0]
    schema_id = struct.unpack_from("<Q", buf, OFF_SCHEMA)[0]
    n_layers = struct.unpack_from("<Q", buf, OFF_N_LAYERS)[0]
    d_model = struct.unpack_from("<Q", buf, OFF_D_MODEL)[0]
    head_dim = struct.unpack_from("<Q", buf, OFF_HEAD_DIM)[0]
    n_kv_heads = struct.unpack_from("<Q", buf, OFF_N_KV_HEADS)[0]
    d_ff = struct.unpack_from("<Q", buf, OFF_D_FF)[0]
    vocab = struct.unpack_from("<Q", buf, OFF_VOCAB)[0]
    cargo_hash_lo = struct.unpack_from("<Q", buf, OFF_HASH_LO)[0]
    cargo_hash_hi = struct.unpack_from("<Q", buf, OFF_HASH_HI)[0]
    return LionHeader(version, schema_id, n_layers, d_model, head_dim,
                      n_kv_heads, d_ff, vocab, cargo_hash_lo, cargo_hash_hi)


# ---------------------------------------------------------------------------
# Cargo size — schema_id=2 only. Mirrors append_scalars.sum_lion_cargo.
# Used to detect whether lm_head is tied (sets scalar base position).
# ---------------------------------------------------------------------------
def _align64(n: int) -> int:
    return (n + 63) & ~63


def _schema2_cargo_bytes(h: LionHeader, *, tied_lm_head: bool) -> int:
    """Total bare-cargo bytes for schema_id=2 (mirrors append_scalars.sum_lion_cargo)."""
    d_kv = h.head_dim * h.n_kv_heads
    u32 = lambda e: _align64(e * 4)
    f16 = lambda e: _align64(e * 2)
    embed_triplet = u32(h.vocab * h.d_model // 8) + 2 * f16(h.vocab * h.d_model // 64)
    qkv_o_per_dim = lambda dim: u32(dim * h.d_model // 8) + 2 * f16(dim * h.d_model // 64)
    ff_per = lambda a, b: u32(a * b // 8) + 2 * f16(a * b // 64)
    per_layer = (
        2 * f16(h.d_model)                              # attn_norm + ffn_norm
        + qkv_o_per_dim(h.d_model)                      # q
        + qkv_o_per_dim(d_kv)                           # k
        + qkv_o_per_dim(d_kv)                           # v
        + qkv_o_per_dim(h.d_model)                      # o
        + ff_per(h.d_ff, h.d_model)                     # gate
        + ff_per(h.d_ff, h.d_model)                     # up
        + ff_per(h.d_model, h.d_ff)                     # down
    )
    sz = embed_triplet + h.n_layers * per_layer + f16(h.d_model)  # +final_norm
    if not tied_lm_head:
        sz += embed_triplet
    return sz


def _detect_tied(h: LionHeader, file_size: int) -> bool:
    """Tied vs untied: pick the layout whose bare-cargo size leaves a small
    (< one max-tail) remainder. The tail is bounded by 3*64 + align64(64*4)."""
    half_max = 64
    max_tail = 3 * SCALAR_SLOT_BYTES + _align64(half_max * 4)  # 448 in practice
    bare_t = LION_HEADER_SIZE + _schema2_cargo_bytes(h, tied_lm_head=True)
    bare_u = LION_HEADER_SIZE + _schema2_cargo_bytes(h, tied_lm_head=False)
    for tied, bare in ((True, bare_t), (False, bare_u)):
        if bare <= file_size <= bare + max_tail:
            return tied
    raise ValueError(
        f"cannot reconcile file size {file_size} with schema_id=2 hyperparams "
        f"(tied bare={bare_t}, untied bare={bare_u}); bundle malformed"
    )


# ---------------------------------------------------------------------------
# Scalar tail — parse from a buffer at a given byte offset.
# ---------------------------------------------------------------------------
def _parse_scalar_tail(buf, tail_offset: int, head_dim: int, base_pos: int,
                       label: str) -> dict[int, Any]:
    """Read 4 scalar slots starting at `tail_offset`. Returns {position: value}.

    Slot layout per lion-schema-llama-mlx4.md "Scalar cargo tail":
        base+0  eps         f32 + 60B pad      = 64B
        base+1  inv_sqrt_d  f32 + 60B pad      = 64B
        base+2  theta       f32[head_dim/2]    = align64(half*4) bytes
        base+3  D           f32 + 60B pad      = 64B
    """
    half = head_dim // 2
    theta_bytes = _align64(half * 4)
    expected = SCALAR_SLOT_BYTES + SCALAR_SLOT_BYTES + theta_bytes + SCALAR_SLOT_BYTES
    end = tail_offset + expected
    if end > len(buf):
        raise ValueError(
            f"{label}: short scalar tail at offset {tail_offset}: "
            f"need {expected} bytes, have {len(buf) - tail_offset}"
        )
    pos = tail_offset
    eps = struct.unpack_from("<f", buf, pos)[0]
    pos += SCALAR_SLOT_BYTES
    inv_sqrt_d = struct.unpack_from("<f", buf, pos)[0]
    pos += SCALAR_SLOT_BYTES
    theta = struct.unpack_from(f"<{half}f", buf, pos)
    pos += theta_bytes
    d_model_f = struct.unpack_from("<f", buf, pos)[0]

    # Sanity-cross-check: inv_sqrt_d should equal 1/sqrt(head_dim) (within fp32 tol).
    expect_inv = 1.0 / math.sqrt(head_dim)
    if abs(inv_sqrt_d - expect_inv) > 1e-5:
        raise ValueError(
            f"{label}: inv_sqrt_d at scalar slot 1 (file offset {tail_offset + SCALAR_SLOT_BYTES}) "
            f"= {inv_sqrt_d} but 1/sqrt({head_dim}) = {expect_inv}"
        )
    return {
        base_pos + 0: eps,
        base_pos + 1: inv_sqrt_d,
        base_pos + 2: tuple(theta),
        base_pos + 3: d_model_f,
    }


# ---------------------------------------------------------------------------
# Tokenizer discovery — sibling tokenizer.json or HF cache lookup.
# ---------------------------------------------------------------------------
def _find_tokenizer(lion_path: Path, header: LionHeader,
                    explicit: Path | None = None) -> Any:
    from tokenizers import Tokenizer

    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {explicit}")
        return Tokenizer.from_file(str(explicit))

    # 1. sibling tokenizer.json next to .lion
    sib = lion_path.with_name("tokenizer.json")
    if sib.is_file():
        return Tokenizer.from_file(str(sib))

    # 2. HF cache. Map (n_layers, d_model) → known mlx-community repo.
    repo_for = {
        (16, 2048): "mlx-community--Llama-3.2-1B-Instruct-4bit",
        (28, 3072): "mlx-community--Llama-3.2-3B-Instruct-4bit",
        (80, 8192): "mlx-community--Llama-3.3-70B-Instruct-4bit",
    }
    repo_dir_name = repo_for.get((header.n_layers, header.d_model))
    if repo_dir_name is None:
        raise FileNotFoundError(
            f"no tokenizer.json sibling at {sib}, and unknown (n_layers={header.n_layers}, "
            f"d_model={header.d_model}) for HF-cache fallback. Pass tokenizer_path."
        )
    hub_root = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_dir_name}" / "snapshots"
    if not hub_root.is_dir():
        raise FileNotFoundError(
            f"no tokenizer.json sibling at {sib}; HF cache miss at {hub_root}"
        )
    snaps = sorted(hub_root.iterdir())
    for snap in snaps:
        cand = snap / "tokenizer.json"
        if cand.is_file():
            return Tokenizer.from_file(str(cand))
    raise FileNotFoundError(
        f"no tokenizer.json under {hub_root} (looked at {len(snaps)} snapshots)"
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def load_lion(path: str | Path,
              tokenizer_path: str | Path | None = None) -> LionBundle:
    """Parse the .lion at `path`. Returns a LionBundle.

    See module docstring for layout. `tokenizer_path` overrides discovery.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"lion bundle not found: {path}")

    file_size = path.stat().st_size
    if file_size < LION_HEADER_SIZE:
        raise ValueError(
            f"{path}: file size {file_size} smaller than header ({LION_HEADER_SIZE})"
        )

    fd = os.open(str(path), os.O_RDONLY)
    try:
        weights_handle = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
    finally:
        # mmap holds its own ref to the fd; we can close ours.
        os.close(fd)

    header = _parse_header(weights_handle[:LION_HEADER_SIZE], path)
    if header.schema_id != SCHEMA_LLAMA_MLX4:
        raise ValueError(
            f"{path}: schema_id={header.schema_id} at offset {OFF_SCHEMA} — "
            f"this loader only handles schema_id=2 (Llama MLX-4bit)"
        )

    tied = _detect_tied(header, file_size)
    base_pos = 4 + 23 * header.n_layers + (0 if tied else 3)
    bare_cargo = _schema2_cargo_bytes(header, tied_lm_head=tied)
    tail_offset_in_main = LION_HEADER_SIZE + bare_cargo

    # Where do the scalar bytes live? Three cases:
    #   (a) folded into main file (file_size > bare → tail in `weights_handle`)
    #   (b) sidecar `.scalar` next to the .lion (sized 64+64+align64(half*4)+64)
    #   (c) absent — gap; raise.
    sidecar_path: Path | None = None
    sidecar_handle: mmap.mmap | None = None
    half = header.head_dim // 2
    expected_tail_bytes = SCALAR_SLOT_BYTES * 3 + _align64(half * 4)

    if file_size >= tail_offset_in_main + expected_tail_bytes:
        # Folded scalar tail.
        model_map = _parse_scalar_tail(weights_handle, tail_offset_in_main,
                                       header.head_dim, base_pos, str(path))
    else:
        # Look for sidecar.
        sidecar_path = path.with_suffix(path.suffix + ".scalar")
        if not sidecar_path.is_file():
            # tools/lion/append_scalars.py emits foo.lion.scalar — i.e. appends
            # `.scalar` to the full filename, not replacing extension. Match that.
            sidecar_path = Path(str(path) + ".scalar")
        if not sidecar_path.is_file():
            raise FileNotFoundError(
                f"{path}: scalar tail missing — no folded tail at offset "
                f"{tail_offset_in_main} (file size {file_size}) and no sibling "
                f"{path.name}.scalar"
            )
        sc_size = sidecar_path.stat().st_size
        if sc_size < expected_tail_bytes:
            raise ValueError(
                f"{sidecar_path}: short sidecar — got {sc_size} bytes, "
                f"expected at least {expected_tail_bytes}"
            )
        sc_fd = os.open(str(sidecar_path), os.O_RDONLY)
        try:
            sidecar_handle = mmap.mmap(sc_fd, 0, prot=mmap.PROT_READ)
        finally:
            os.close(sc_fd)
        model_map = _parse_scalar_tail(sidecar_handle, 0, header.head_dim,
                                       base_pos, str(sidecar_path))

    tok_path = Path(tokenizer_path).expanduser() if tokenizer_path else None
    tokenizer = _find_tokenizer(path, header, tok_path)

    return LionBundle(
        path=path,
        sidecar_path=sidecar_path,
        header=header,
        weights_handle=weights_handle,
        sidecar_handle=sidecar_handle,
        model_map=model_map,
        tokenizer=tokenizer,
    )
