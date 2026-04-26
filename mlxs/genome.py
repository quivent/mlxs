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
import re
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


# ─── Distillation (Llama-driven generation rollover) ─────────────────────

_DISTILL_SYSTEM = """\
You are distilling operational knowledge for the next generation of mlxs's
self-healing system. Your output replaces the recipe library and adds one
new context block. Be ruthless: the goal is *more capability per token*,
not more entries.

INPUTS will be provided as two blocks:
  <recipes>...</recipes>      current recipe library (JSONL with sig/fix/wins/losses)
  <history>...</history>      recent operational outcomes from the mind

YOUR REPLY MUST CONTAIN exactly two blocks:

  <new-recipes>
  {valid JSONL, one object per line, fields: sig, fix, wins, losses}
  ...
  </new-recipes>

  <lessons>
  # Lessons from generation N
  Markdown body. Cover:
    - Which bug classes are recurrent and now have reliable recipes
    - Which classes still resist diagnosis (Godel residue)
    - Any new framings that would help a future Llama session diagnose faster
  Keep it under ~500 tokens.
  </lessons>

Rules:
  - Consolidate near-duplicates into a single entry whose `sig` regex covers both.
  - Drop entries with high losses and zero wins (they didn't work).
  - Preserve wins and losses counters when carrying forward an entry.
  - When unsure, keep the entry rather than drop it; selection happens
    over time, not in one distillation pass.
"""


_TAG_NEW_RECIPES = re.compile(r"<new-recipes>(.*?)</new-recipes>", re.S | re.I)
_TAG_LESSONS = re.compile(r"<lessons>(.*?)</lessons>", re.S | re.I)


def _gather_history_summary(limit: int = 80) -> str:
    """Pull recent operational rows from the mind, as a compact text block."""
    try:
        from mlxs.train import mind as M
        from mlxs.train import db as D
    except Exception as e:  # noqa: BLE001
        return f"(mind unavailable: {type(e).__name__}: {e})"

    rows: list[str] = []
    try:
        with D.connect() as c:
            cur = c.execute(
                "SELECT ts, role, target, method, reward, hp "
                "FROM turns "
                "WHERE method LIKE 'code:%' OR method LIKE 'arch:%' "
                "    OR method LIKE 'mend:%' OR method LIKE 'heal:%' "
                "ORDER BY ts DESC LIMIT ?", (limit,))
            for ts, role, target, method, reward, hp in cur.fetchall():
                rows.append(f"{ts}  {role}/{method}  reward={reward}  "
                             f"target={target}  hp={hp[:80] if hp else ''}")
    except Exception as e:  # noqa: BLE001
        rows.append(f"(query failed: {type(e).__name__}: {e})")
    return "\n".join(rows) if rows else "(no recent operational rows)"


def _read_recipes_text() -> str:
    if not RECIPES_PATH.exists():
        return ""
    try:
        return RECIPES_PATH.read_text()
    except OSError:
        return ""


def distill_via_llama(server: str = "http://127.0.0.1:8081",
                      *, model: str = "default",
                      max_tokens: int = 4096) -> dict[str, Any]:
    """Run one distillation pass; return {'recipes': str, 'lessons': str}.

    Raises if the server is unreachable.
    """
    from mlxs.train.drive import can_reach, _llama_chat

    ok, reason = can_reach(server)
    if not ok:
        raise RuntimeError(f"server unreachable for distillation: {reason}")

    recipes_text = _read_recipes_text()
    history_text = _gather_history_summary()

    user_msg = (
        "<recipes>\n" + recipes_text + "\n</recipes>\n\n"
        "<history>\n" + history_text + "\n</history>"
    )
    history = [{"role": "user", "content": user_msg}]
    reply = _llama_chat(server, _DISTILL_SYSTEM, history,
                        model=model, temperature=0.3, max_tokens=max_tokens)

    m_r = _TAG_NEW_RECIPES.search(reply)
    m_l = _TAG_LESSONS.search(reply)
    return {
        "recipes": (m_r.group(1).strip() if m_r else ""),
        "lessons": (m_l.group(1).strip() if m_l else ""),
        "raw": reply,
    }


def roll_distilled(server: str = "http://127.0.0.1:8081", *,
                    model: str = "default",
                    label: str | None = None,
                    out_dir: Path | None = None) -> Path:
    """Distill current state via Llama, write the new recipes + a lessons
    context, then export a new genome whose parent is the current head.
    """
    out_dir = out_dir or GENOME_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    distillation = distill_via_llama(server, model=model)
    new_recipes = distillation.get("recipes") or ""
    lessons = distillation.get("lessons") or ""

    # Validate the recipes block: each non-empty line must parse as JSON.
    valid_lines: list[str] = []
    for line in new_recipes.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            json.loads(line)
            valid_lines.append(line)
        except json.JSONDecodeError:
            continue

    # Replace the recipe library *only if* distillation produced ≥1 valid line.
    # Otherwise this generation is a no-op (still recorded in lineage).
    if valid_lines:
        if RECIPES_PATH.exists():
            backup = RECIPES_PATH.with_suffix(
                f".jsonl.before-{_now_iso()}.bak")
            shutil.copy2(RECIPES_PATH, backup)
        RECIPES_PATH.write_text("\n".join(valid_lines) + "\n")

    # Write the lessons context — into in-tree contexts/, named by lineage.
    if lessons:
        parent_lineage = _read_lineage()
        gen_n = sum(1 for e in parent_lineage if e.get("kind") == "distill") + 1
        ctx_name = f"lessons-gen-{gen_n}.md"
        ctx_path = _IN_TREE_CONTEXTS / ctx_name
        body = (
            f"---\nname: lessons-gen-{gen_n}\n"
            f"title: \"Lessons — generation {gen_n}\"\n"
            f"source: contexts/{ctx_name} (in-tree at mlxs/mlxs/contexts/)\n"
            f"description: \"Llama-distilled operational lessons from "
            f"prior generation. Auto-generated; treat as a window onto a "
            f"prior epoch.\"\ntags: [\"mlxs\", \"lessons\", "
            f"\"distilled\", \"gen-{gen_n}\"]\n---\n"
        ) + lessons + "\n"
        ctx_path.write_text(body)

    # Export the new genome with a distill label.
    out = export_genome(out_dir=out_dir,
                         label=label or f"distill-{_now_iso()}")

    # Re-tag the just-written lineage entry as kind=distill.
    if LINEAGE_PATH.exists():
        try:
            entries = _read_lineage()
            if entries and entries[-1].get("path") == str(out):
                entries[-1]["kind"] = "distill"
                entries[-1]["distill_recipes"] = len(valid_lines)
                entries[-1]["distill_lessons_chars"] = len(lessons)
                LINEAGE_PATH.write_text(
                    "\n".join(json.dumps(e) for e in entries) + "\n")
        except (OSError, json.JSONDecodeError):
            pass
    return out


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


# ─── Twin sync (H) ────────────────────────────────────────────────────────
# Two mlxs nodes share heritable state via ssh+rsync. Each twin is the
# other's "outside layer" — the diploid pattern made real.

import subprocess


def _have_cmd(name: str) -> bool:
    try:
        subprocess.run(["which", name], capture_output=True, timeout=3)
        return True
    except (subprocess.SubprocessError, OSError):
        return False


def _ssh_run(host: str, cmd: str, *, timeout: int = 30) -> tuple[bool, str]:
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, cmd],
            capture_output=True, text=True, timeout=timeout)
        out = (r.stdout or "") + (r.stderr or "")
        return r.returncode == 0, out
    except (subprocess.SubprocessError, OSError) as e:
        return False, f"ssh error: {type(e).__name__}: {e}"


def push_to_peer(host: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Push latest genome + recipes to a peer via rsync over ssh."""
    out: dict[str, Any] = {"host": host, "pushed": [], "errors": []}

    # Latest genome
    rows = list_genomes()
    if not rows:
        out["errors"].append("no genomes locally to push")
        return out
    latest = sorted(rows, key=lambda r: r["created_at"] or "")[-1]
    src = latest["path"]

    rsync_args = ["rsync", "-az", "--mkpath" if not dry_run else "-n",
                   src, f"{host}:.mlx/genomes/"]
    if dry_run:
        rsync_args = ["rsync", "-azn", src, f"{host}:.mlx/genomes/"]
    try:
        r = subprocess.run(rsync_args, capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            out["pushed"].append(f"genome:{latest['id']}")
        else:
            out["errors"].append(f"rsync genome: {(r.stderr or '').strip()[:200]}")
    except (subprocess.SubprocessError, OSError) as e:
        out["errors"].append(f"rsync genome failed: {type(e).__name__}: {e}")

    # Recipes
    if RECIPES_PATH.exists():
        try:
            rsync_args2 = ["rsync", "-az" + ("n" if dry_run else ""),
                            str(RECIPES_PATH), f"{host}:.mlx/heal-recipes.peer.jsonl"]
            r2 = subprocess.run(rsync_args2, capture_output=True, text=True, timeout=60)
            if r2.returncode == 0:
                out["pushed"].append("recipes:as-peer")
            else:
                out["errors"].append(f"rsync recipes: {(r2.stderr or '').strip()[:200]}")
        except (subprocess.SubprocessError, OSError) as e:
            out["errors"].append(f"rsync recipes failed: {type(e).__name__}: {e}")
    return out


def pull_from_peer(host: str) -> dict[str, Any]:
    """Pull every peer genome into local cache; additively merge any new ones."""
    out: dict[str, Any] = {"host": host, "pulled": [], "imported": [], "errors": []}

    # rsync the peer's genome dir (additive — only new ones)
    GENOME_DIR.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(
            ["rsync", "-az", "--ignore-existing",
             f"{host}:.mlx/genomes/", str(GENOME_DIR) + "/"],
            capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            out["errors"].append(f"rsync: {(r.stderr or '').strip()[:200]}")
            return out
    except (subprocess.SubprocessError, OSError) as e:
        out["errors"].append(f"rsync failed: {type(e).__name__}: {e}")
        return out

    # Identify any new genomes (those not already in our lineage)
    known_ids = {e.get("id") for e in _read_lineage()}
    for row in list_genomes():
        gid = row.get("id")
        if gid and gid not in known_ids:
            try:
                result = import_genome(Path(row["path"]))
                out["imported"].append({"id": gid, "result": result})
            except Exception as e:  # noqa: BLE001
                out["errors"].append(f"import {gid}: {type(e).__name__}: {e}")
        else:
            out["pulled"].append(gid)

    # Recipe-level conflict resolution: prefer entries with higher win ratio
    peer_recipes_path = Path.home() / ".mlx" / "heal-recipes.peer.jsonl"
    try:
        r = subprocess.run(
            ["rsync", "-az", f"{host}:.mlx/heal-recipes.jsonl",
             str(peer_recipes_path)],
            capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and peer_recipes_path.exists():
            merged = _merge_recipe_files(RECIPES_PATH, peer_recipes_path)
            out["recipes_merged"] = merged
    except (subprocess.SubprocessError, OSError) as e:
        out["errors"].append(f"recipe pull failed: {type(e).__name__}: {e}")

    return out


def _merge_recipe_files(local: Path, peer: Path) -> int:
    """Conflict resolution by win/loss ratio. Returns count of new/upgraded entries."""
    def _load(p: Path) -> list[dict]:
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

    by_sig: dict[str, dict] = {}
    for r in _load(local):
        s = r.get("sig", "")
        if s:
            by_sig[s] = r

    n_changed = 0
    for r in _load(peer):
        s = r.get("sig", "")
        if not s:
            continue
        if s not in by_sig:
            by_sig[s] = r
            n_changed += 1
            continue
        ours = by_sig[s]
        ours_total = int(ours.get("wins", 0)) + int(ours.get("losses", 0))
        theirs_total = int(r.get("wins", 0)) + int(r.get("losses", 0))
        ours_ratio = (int(ours.get("wins", 0)) / ours_total) if ours_total else 0.0
        theirs_ratio = (int(r.get("wins", 0)) / theirs_total) if theirs_total else 0.0
        # Prefer the entry with the higher win ratio AND more samples
        if theirs_ratio > ours_ratio or (theirs_ratio == ours_ratio
                                          and theirs_total > ours_total):
            by_sig[s] = r
            n_changed += 1

    if n_changed:
        with local.open("w") as f:
            for r in by_sig.values():
                f.write(json.dumps(r) + "\n")
    return n_changed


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
    p_roll.add_argument("--distill", action="store_true",
                        help="Llama-distill recent state into a sharpened "
                             "recipe library + new lessons context, then export")
    p_roll.add_argument("--server", default="http://127.0.0.1:8081",
                        help="Llama server URL (only used with --distill)")
    p_roll.add_argument("--model", default="default")

    p_import = sub.add_parser("import",
                              help="Additive merge from a genome (recipes deduped, contexts no-overwrite)")
    p_import.add_argument("path", help="Path to .tar.gz genome")

    sub.add_parser("list", help="List local genomes")

    p_diff = sub.add_parser("diff", help="Compare two genomes by id")
    p_diff.add_argument("a", help="first genome id")
    p_diff.add_argument("b", help="second genome id")

    sub.add_parser("lineage", help="Print lineage chain")

    p_push = sub.add_parser("push", help="Push latest genome to a peer (twin sync)")
    p_push.add_argument("host", help="ssh-reachable peer hostname")
    p_push.add_argument("--dry-run", action="store_true")

    p_pull = sub.add_parser("pull", help="Pull peer's genomes; additive import; recipe merge by win-ratio")
    p_pull.add_argument("host", help="ssh-reachable peer hostname")

    args = ap.parse_args(argv)

    if args.cmd == "export":
        out = export_genome(
            out_dir=Path(args.out_dir).expanduser() if args.out_dir else None,
            label=args.label,
        )
        print(f"exported → {out}")
        return 0

    if args.cmd == "roll":
        if getattr(args, "distill", False):
            try:
                out = roll_distilled(server=args.server, model=args.model,
                                      label=args.label)
            except RuntimeError as e:
                print(f"distill failed: {e}", file=sys.stderr)
                print("hint: start a server with `mlx serve llama` first",
                      file=sys.stderr)
                return 1
            print(f"rolled distilled generation → {out}")
            return 0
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

    if args.cmd == "push":
        result = push_to_peer(args.host, dry_run=args.dry_run)
        print(json.dumps(result, indent=2))
        return 0 if not result.get("errors") else 1

    if args.cmd == "pull":
        result = pull_from_peer(args.host)
        print(json.dumps(result, indent=2, default=str))
        return 0 if not result.get("errors") else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
