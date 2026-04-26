"""genome — heritable state for mlxs reproduction.

Reproduction in the body model. Each generation distills the prior's
operational knowledge into an inheritable bundle:

  • recipes  — heal-recipes.jsonl   (the epigenome of fixes)
  • mind     — train/mind.db        (operational history, sessions, rewards)
  • contexts — in-tree contexts/    (learned framing)
  • lineage  — chain of parent generation IDs

Operations:
  export   bundle current state → ~/.mlx/genomes/<id>.tar.gz
  roll     export with a generation label (alias)
  import   ADDITIVE merge from a genome tarball into ~/.mlx/
           (recipes deduped, contexts no-overwrite, mind copied as
           sidecar — no destructive replacement, ever)
  list     show local genomes
  diff     compare two genomes by id

Imports never overwrite. Each generation strictly extends the past;
selection happens via mlx mend's PASS/FAIL feedback into the recipe
library, not by clobbering inheritance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any


GENOME_DIR = Path.home() / ".mlx" / "genomes"
RECIPES_PATH = Path.home() / ".mlx" / "heal-recipes.jsonl"
LINEAGE_PATH = Path.home() / ".mlx" / "lineage.jsonl"

# Mind DB lives under train/ in this installation; resolve at runtime in
# case future versions move it.
_MIND_CANDIDATES = (
    Path.home() / ".mlx" / "train" / "mind.db",
    Path.home() / ".mlx" / "mind" / "mind.db",
    Path.home() / ".mlx" / "mind.db",
)

# Contexts: in-tree canonical home
_IN_TREE_CONTEXTS = Path(__file__).parent / "contexts"


def _mind_db() -> Path | None:
    for p in _MIND_CANDIDATES:
        if p.exists() and p.is_file():
            return p
    return None


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H-%M-%SZ", time.gmtime())


def _gen_id(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()[:12]


# ─── Lineage ──────────────────────────────────────────────────────────────

def _read_lineage() -> list[dict]:
    if not LINEAGE_PATH.exists():
        return []
    out: list[dict] = []
    try:
        with LINEAGE_PATH.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return out


def _append_lineage(entry: dict) -> None:
    LINEAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LINEAGE_PATH.open("a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


# ─── Export ───────────────────────────────────────────────────────────────

def export_genome(out_dir: Path | None = None, *, label: str | None = None) -> Path:
    """Bundle current heritable state into out_dir/<id>.tar.gz."""
    out_dir = out_dir or GENOME_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    parent_lineage = _read_lineage()
    parent_id = parent_lineage[-1].get("id") if parent_lineage else None

    with tempfile.TemporaryDirectory() as td:
        staging = Path(td) / "staging"
        staging.mkdir()

        manifest: dict[str, Any] = {
            "version": 1,
            "created_at": _now_iso(),
            "label": label or "",
            "parent": parent_id,
            "host": os.uname().nodename if hasattr(os, "uname") else "unknown",
            "files": [],
        }

        if RECIPES_PATH.exists():
            shutil.copy2(RECIPES_PATH, staging / "heal-recipes.jsonl")
            manifest["files"].append("heal-recipes.jsonl")

        if _IN_TREE_CONTEXTS.exists():
            ctx_target = staging / "contexts"
            ctx_target.mkdir()
            for ctx in _IN_TREE_CONTEXTS.glob("*.md"):
                shutil.copy2(ctx, ctx_target / ctx.name)
                manifest["files"].append(f"contexts/{ctx.name}")

        mind = _mind_db()
        if mind is not None:
            shutil.copy2(mind, staging / "mind.db")
            manifest["files"].append("mind.db")
            manifest["mind_source"] = str(mind)

        if LINEAGE_PATH.exists():
            shutil.copy2(LINEAGE_PATH, staging / "lineage.jsonl")
            manifest["files"].append("lineage.jsonl")

        # Compute id from manifest body + monotonic time so two exports
        # in the same second still differ.
        seed = json.dumps(manifest, sort_keys=True).encode() + str(time.time_ns()).encode()
        gid = _gen_id(seed)
        manifest["id"] = gid

        with (staging / "manifest.json").open("w") as f:
            json.dump(manifest, f, indent=2)

        out_path = out_dir / f"{gid}.tar.gz"
        with tarfile.open(out_path, "w:gz") as tar:
            tar.add(staging, arcname=gid)

    _append_lineage({
        "id": gid,
        "parent": parent_id,
        "created_at": manifest["created_at"],
        "label": manifest.get("label", ""),
        "path": str(out_path),
        "kind": "export",
    })
    return out_path


# ─── Import (additive only) ───────────────────────────────────────────────

def _read_existing_recipes(target_home: Path) -> list[dict]:
    p = target_home / ".mlx" / "heal-recipes.jsonl"
    if not p.exists():
        return []
    out: list[dict] = []
    try:
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return out


def _append_recipe_into(target_home: Path, rec: dict) -> None:
    p = target_home / ".mlx" / "heal-recipes.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with p.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def import_genome(tar_path: Path, *, target_home: Path | None = None) -> dict:
    """Additive merge from a genome into target_home/.mlx/. Never overwrites."""
    target_home = target_home or Path.home()
    out: dict[str, Any] = {"applied": [], "skipped": []}

    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(tar_path) as tar:
            tar.extractall(td)
        roots = [p for p in Path(td).iterdir() if p.is_dir()]
        if not roots:
            raise RuntimeError("genome tarball is empty")
        gid_root = roots[0]

        manifest_path = gid_root / "manifest.json"
        if not manifest_path.exists():
            raise RuntimeError("genome missing manifest.json")
        with manifest_path.open() as f:
            manifest = json.load(f)
        gid = manifest.get("id", "unknown")

        # Recipes — append + dedupe on sig
        src_recipes = gid_root / "heal-recipes.jsonl"
        if src_recipes.exists():
            cur = _read_existing_recipes(target_home)
            cur_sigs = {r.get("sig", "") for r in cur if r.get("sig")}
            new_count = 0
            with src_recipes.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("sig", "") in cur_sigs:
                        continue
                    _append_recipe_into(target_home, rec)
                    new_count += 1
            out["applied"].append(f"recipes:+{new_count}")

        # Contexts — write only if not present
        src_ctx = gid_root / "contexts"
        if src_ctx.exists():
            target_ctx = target_home / ".mlx" / "mind" / "contexts"
            target_ctx.mkdir(parents=True, exist_ok=True)
            written = 0
            for ctx in src_ctx.glob("*.md"):
                dest = target_ctx / ctx.name
                if dest.exists():
                    out["skipped"].append(f"context:{ctx.name}")
                    continue
                shutil.copy2(ctx, dest)
                written += 1
            out["applied"].append(f"contexts:+{written}")

        # Mind: never overwrite. Park as sidecar named by genome id.
        src_mind = gid_root / "mind.db"
        if src_mind.exists():
            sidecar_dir = target_home / ".mlx" / "train" / "mind_inherited"
            sidecar_dir.mkdir(parents=True, exist_ok=True)
            sidecar = sidecar_dir / f"mind.{gid}.db"
            shutil.copy2(src_mind, sidecar)
            out["applied"].append(f"mind→{sidecar}")

        # Extend lineage
        _append_lineage({
            "id": gid,
            "parent": manifest.get("parent"),
            "imported_at": _now_iso(),
            "label": manifest.get("label", ""),
            "from": str(tar_path),
            "kind": "import",
        })
        out["genome_id"] = gid
    return out


# ─── List / diff ──────────────────────────────────────────────────────────

def list_genomes(out_dir: Path | None = None) -> list[dict]:
    out_dir = out_dir or GENOME_DIR
    if not out_dir.exists():
        return []
    rows: list[dict] = []
    for p in sorted(out_dir.glob("*.tar.gz")):
        try:
            with tarfile.open(p) as tar:
                for member in tar.getmembers():
                    if member.name.endswith("/manifest.json"):
                        f = tar.extractfile(member)
                        if f is None:
                            break
                        manifest = json.load(f)
                        rows.append({
                            "id": manifest.get("id"),
                            "parent": manifest.get("parent"),
                            "created_at": manifest.get("created_at"),
                            "label": manifest.get("label", ""),
                            "size": p.stat().st_size,
                            "files": manifest.get("files", []),
                            "path": str(p),
                        })
                        break
        except (tarfile.TarError, json.JSONDecodeError, OSError):
            continue
    return rows


def diff_genomes(a_id: str, b_id: str, out_dir: Path | None = None) -> dict:
    """Return summary of what differs between two genomes (recipes-by-sig, contexts, mind size)."""
    out_dir = out_dir or GENOME_DIR
    a = out_dir / f"{a_id}.tar.gz"
    b = out_dir / f"{b_id}.tar.gz"
    if not a.exists() or not b.exists():
        raise RuntimeError(f"missing genome(s): {a if not a.exists() else ''} {b if not b.exists() else ''}")

    def _scan(tar_path: Path) -> dict:
        info: dict[str, Any] = {"recipe_sigs": set(), "contexts": set(), "mind_bytes": 0}
        with tarfile.open(tar_path) as tar:
            for m in tar.getmembers():
                base = m.name.split("/", 1)[-1]
                if base == "heal-recipes.jsonl":
                    f = tar.extractfile(m)
                    if f is None:
                        continue
                    for line in f.read().decode("utf-8", errors="replace").splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            info["recipe_sigs"].add(json.loads(line).get("sig", ""))
                        except json.JSONDecodeError:
                            pass
                elif base.startswith("contexts/") and base.endswith(".md"):
                    info["contexts"].add(base.split("/", 1)[-1])
                elif base == "mind.db":
                    info["mind_bytes"] = m.size
        return info

    sa = _scan(a)
    sb = _scan(b)
    return {
        "a": a_id,
        "b": b_id,
        "recipes_only_in_a": sorted(sa["recipe_sigs"] - sb["recipe_sigs"]),
        "recipes_only_in_b": sorted(sb["recipe_sigs"] - sa["recipe_sigs"]),
        "contexts_only_in_a": sorted(sa["contexts"] - sb["contexts"]),
        "contexts_only_in_b": sorted(sb["contexts"] - sa["contexts"]),
        "mind_bytes_delta": sb["mind_bytes"] - sa["mind_bytes"],
    }


# ─── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mlx genome",
                                  description="Heritable state — export, import, list, diff.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_export = sub.add_parser("export", help="Bundle current state into a genome")
    p_export.add_argument("--label", default=None, help="Optional human label")
    p_export.add_argument("--out-dir", default=None,
                          help="Target dir (default: ~/.mlx/genomes)")

    p_roll = sub.add_parser("roll",
                            help="Snapshot current state as a new generation (export with date label)")
    p_roll.add_argument("--label", default=None)

    p_import = sub.add_parser("import",
                              help="Additive merge from a genome (recipes deduped, contexts no-overwrite)")
    p_import.add_argument("path", help="Path to .tar.gz genome")

    sub.add_parser("list", help="List local genomes")

    p_diff = sub.add_parser("diff", help="Compare two genomes by id")
    p_diff.add_argument("a", help="first genome id")
    p_diff.add_argument("b", help="second genome id")

    sub.add_parser("lineage", help="Print lineage chain")

    args = ap.parse_args(argv)

    if args.cmd == "export":
        out = export_genome(
            out_dir=Path(args.out_dir).expanduser() if args.out_dir else None,
            label=args.label,
        )
        print(f"exported → {out}")
        return 0

    if args.cmd == "roll":
        label = args.label or f"gen-{_now_iso()}"
        out = export_genome(label=label)
        print(f"rolled new generation → {out}  ({label})")
        return 0

    if args.cmd == "import":
        result = import_genome(Path(args.path).expanduser().resolve())
        print(json.dumps(result, indent=2))
        return 0

    if args.cmd == "list":
        rows = list_genomes()
        if not rows:
            print("(no genomes)")
            return 0
        for r in rows:
            print(f"  {r['id']}  parent={(r.get('parent') or '-'):<14}  "
                  f"{r['created_at']}  {r.get('size', 0):>10} B  "
                  f"label={r.get('label', '')}")
        return 0

    if args.cmd == "diff":
        d = diff_genomes(args.a, args.b)
        print(json.dumps(d, indent=2))
        return 0

    if args.cmd == "lineage":
        for entry in _read_lineage():
            kind = entry.get("kind", "?")
            print(f"  {entry.get('id')}  parent={(entry.get('parent') or '-'):<14}  "
                  f"{entry.get('created_at') or entry.get('imported_at')}  "
                  f"[{kind}]  {entry.get('label', '')}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
