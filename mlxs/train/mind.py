"""High-level interface to the train suite's persistent mind.

The DB at db.py is the substrate. This module is the API the rest of
the suite uses to record events and ask questions of accumulated
history.

  observe       record an event (session start, turn, adapter saved, …)
  recall        run typed queries against the DB (best method for X, …)
  reflect       turn the most recent N sessions into a pattern row
  summarize     produce a digest dict the CLI renders

Mind is intentionally small — it wraps SQL with the right schema, so
auto/live/minds/etc. don't have to know SQL themselves. It NEVER throws
on bad inputs; the worst case is a no-op (this is a session-trace, not
a system-of-record — losing one row is fine, breaking a training run
is not).
"""
from __future__ import annotations

import json
import time
from typing import Any, Iterable

from . import db


# ─── Recording (observe) ──────────────────────────────────────────────────

def observe_session_start(*, session_id: str, role: str, target: str | None,
                          target_kind: str | None, model_alias: str | None,
                          model_repo: str | None,
                          methods: list[str] | None) -> None:
    try:
        with db.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO sessions(id, started_at, role, target, "
                "target_kind, model_alias, model_repo, methods) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, time.time(), role, target, target_kind,
                 model_alias, model_repo,
                 json.dumps(methods or [], default=str)),
            )
            c.commit()
    except Exception:
        pass


def observe_session_end(*, session_id: str, n_turns: int, n_kept: int,
                        n_undone: int, n_skipped: int,
                        last_shift: float | None) -> None:
    try:
        with db.connect() as c:
            c.execute(
                "UPDATE sessions SET ended_at=?, n_turns=?, n_kept=?, "
                "n_undone=?, n_skipped=?, last_shift=? WHERE id=?",
                (time.time(), n_turns, n_kept, n_undone, n_skipped,
                 last_shift, session_id),
            )
            c.commit()
    except Exception:
        pass


def observe_turn(*, session_id: str, turn_idx: int, target: str | None,
                 method: str, hp: dict | None, total_delta: float,
                 metacog_n: int, shift: float | None, reward: float,
                 action: str, skipped_reason: str | None,
                 extras: dict | None = None) -> None:
    try:
        with db.connect() as c:
            # Auto-stub a session row if the caller didn't (test paths,
            # imports from older history, anything bypassing the
            # session-start hook). Keeps the FK satisfied without
            # forcing every entry point to learn the schema.
            c.execute(
                "INSERT OR IGNORE INTO sessions(id, started_at, role, target) "
                "VALUES (?, ?, ?, ?)",
                (session_id, time.time(), "imported", target),
            )
            c.execute(
                "INSERT INTO turns(session_id, turn_idx, ts, target, method, hp, "
                "total_delta, metacog_n, shift, reward, action, skipped_reason, extras) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, int(turn_idx), time.time(), target, method,
                 json.dumps(hp or {}, default=str),
                 float(total_delta), int(metacog_n),
                 None if shift is None else float(shift),
                 None if reward is None else float(reward),
                 action, skipped_reason,
                 json.dumps(extras or {}, default=str)),
            )
            c.commit()
    except Exception:
        pass


def observe_adapter(*, kind: str, name: str, path: str,
                    model_alias: str | None = None, method: str | None = None,
                    rank: int | None = None, scale: float | None = None,
                    num_layers: int | None = None,
                    n_turns_trained: int | None = None) -> None:
    try:
        with db.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO adapters(kind, name, path, model_alias, method, "
                "rank, scale, num_layers, trained_at, n_turns_trained) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (kind, name, path, model_alias, method, rank, scale,
                 num_layers, time.time(), n_turns_trained),
            )
            c.commit()
    except Exception:
        pass


def observe_pattern(*, kind: str, description: str, target: str | None = None,
                    method: str | None = None, confidence: float | None = None,
                    n_observations: int | None = None) -> int | None:
    try:
        with db.connect() as c:
            cur = c.execute(
                "INSERT INTO patterns(discovered_at, kind, target, method, "
                "description, confidence, n_observations) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (time.time(), kind, target, method, description,
                 confidence, n_observations),
            )
            c.commit()
            return int(cur.lastrowid)
    except Exception:
        return None


def observe_hardware(snapshot: dict) -> None:
    try:
        with db.connect() as c:
            c.execute(
                "INSERT INTO hardware_snapshots(ts, cpu_brand, memsize, gpu_name, "
                "gpu_cores, disk_free, mlx_device, extras) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(),
                 snapshot.get("cpu_brand"),
                 snapshot.get("memsize"),
                 snapshot.get("gpu_name"),
                 snapshot.get("gpu_cores"),
                 snapshot.get("disk_free"),
                 snapshot.get("mlx_device"),
                 json.dumps({k: v for k, v in snapshot.items()
                             if k not in ("cpu_brand", "memsize", "gpu_name",
                                          "gpu_cores", "disk_free", "mlx_device")},
                            default=str)),
            )
            c.commit()
    except Exception:
        pass


def observe_report(*, kind: str, target: str | None, path: str,
                   summary: str | None = None) -> None:
    try:
        with db.connect() as c:
            c.execute(
                "INSERT INTO reports(ts, kind, target, path, summary) "
                "VALUES (?, ?, ?, ?, ?)",
                (time.time(), kind, target, path, summary),
            )
            c.commit()
    except Exception:
        pass


class _Observe:
    """Fluent namespace — `mind.observe.turn(...)` reads better than
    `mind.observe_turn(...)`. Both still work; this is a thin proxy.

    Use `from mlxs.train import mind` then `mind.observe.turn(...)`,
    `mind.observe.session_start(...)`, `mind.observe.adapter(...)`, …
    """
    @staticmethod
    def session_start(**kw): return observe_session_start(**kw)
    @staticmethod
    def session_end(**kw): return observe_session_end(**kw)
    @staticmethod
    def turn(**kw): return observe_turn(**kw)
    @staticmethod
    def adapter(**kw): return observe_adapter(**kw)
    @staticmethod
    def pattern(**kw): return observe_pattern(**kw)
    @staticmethod
    def hardware(snapshot): return observe_hardware(snapshot)
    @staticmethod
    def report(**kw): return observe_report(**kw)
    @staticmethod
    def reflection(**kw): return observe_reflection(**kw)


observe = _Observe()


def observe_reflection(*, text: str, session_id: str | None = None) -> None:
    try:
        with db.connect() as c:
            c.execute(
                "INSERT INTO reflections(session_id, ts, text) VALUES (?, ?, ?)",
                (session_id, time.time(), text),
            )
            c.commit()
    except Exception:
        pass


# ─── Recall (typed queries) ───────────────────────────────────────────────

def best_method_for(target: str) -> list[dict]:
    """For a given target: each method's mean reward, n_pulls, last_used."""
    try:
        with db.connect() as c:
            rows = c.execute(
                "SELECT method, "
                "       AVG(reward) AS mean_reward, "
                "       COUNT(*)    AS n, "
                "       MAX(ts)     AS last_used "
                "FROM turns WHERE target=? AND reward IS NOT NULL "
                "GROUP BY method ORDER BY mean_reward DESC",
                (target,),
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def session_history(*, target: str | None = None, limit: int = 50) -> list[dict]:
    try:
        with db.connect() as c:
            if target:
                rows = c.execute(
                    "SELECT * FROM sessions WHERE target=? "
                    "ORDER BY started_at DESC LIMIT ?",
                    (target, limit),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def turn_history(*, session_id: str | None = None, target: str | None = None,
                 method: str | None = None, limit: int = 200) -> list[dict]:
    try:
        with db.connect() as c:
            clauses, params = [], []
            if session_id:
                clauses.append("session_id=?"); params.append(session_id)
            if target:
                clauses.append("target=?"); params.append(target)
            if method:
                clauses.append("method=?"); params.append(method)
            where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = c.execute(
                f"SELECT * FROM turns{where} ORDER BY ts DESC LIMIT ?",
                params + [limit],
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def all_patterns(*, kind: str | None = None, target: str | None = None,
                 limit: int = 50) -> list[dict]:
    try:
        with db.connect() as c:
            clauses, params = [], []
            if kind:
                clauses.append("kind=?"); params.append(kind)
            if target:
                clauses.append("target=?"); params.append(target)
            where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = c.execute(
                f"SELECT * FROM patterns{where} ORDER BY discovered_at DESC LIMIT ?",
                params + [limit],
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def trained_adapters(*, kind: str | None = None) -> list[dict]:
    try:
        with db.connect() as c:
            if kind:
                rows = c.execute(
                    "SELECT * FROM adapters WHERE kind=? ORDER BY trained_at DESC",
                    (kind,)
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM adapters ORDER BY trained_at DESC"
                ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def list_catalog(*, family: str | None = None) -> list[dict]:
    """Every entry in the model catalog. Auto-seeds from registry on first call."""
    try:
        # Idempotent seed — safe on every invocation
        db.seed_catalog()
        with db.connect() as c:
            if family:
                rows = c.execute(
                    "SELECT * FROM model_catalog WHERE family=? ORDER BY estimated_bytes",
                    (family,)
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM model_catalog ORDER BY family, estimated_bytes"
                ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def catalog_lookup(alias: str) -> dict | None:
    try:
        db.seed_catalog()
        with db.connect() as c:
            row = c.execute(
                "SELECT * FROM model_catalog WHERE alias=?", (alias,)
            ).fetchone()
        return dict(row) if row else None
    except Exception:
        return None


def record_signature(*, alias: str, fingerprint: dict) -> None:
    """Capture a model 'signature' — a behavioral fingerprint at load time."""
    try:
        with db.connect() as c:
            c.execute(
                "INSERT INTO model_signatures(alias, captured_at, fingerprint) "
                "VALUES (?, ?, ?)",
                (alias, time.time(),
                 json.dumps(fingerprint, default=str)),
            )
            c.commit()
    except Exception:
        pass


def latest_reflection(*, target: str | None = None) -> dict | None:
    try:
        with db.connect() as c:
            if target:
                row = c.execute(
                    "SELECT r.* FROM reflections r "
                    "JOIN sessions s ON s.id = r.session_id "
                    "WHERE s.target=? ORDER BY r.ts DESC LIMIT 1",
                    (target,)
                ).fetchone()
            else:
                row = c.execute(
                    "SELECT * FROM reflections ORDER BY ts DESC LIMIT 1"
                ).fetchone()
        return dict(row) if row else None
    except Exception:
        return None


# ─── Reflect (pattern detection on the DB) ────────────────────────────────

def reflect_method_winners() -> list[int]:
    """Scan turns by (target, method); record a 'method_winner' pattern when
    a method has ≥3 pulls AND mean reward > 0.05 AND beats the runner-up
    by ≥0.1. Returns list of inserted pattern row ids.
    """
    inserted: list[int] = []
    try:
        with db.connect() as c:
            rows = c.execute(
                "SELECT target, method, AVG(reward) AS mu, COUNT(*) AS n "
                "FROM turns WHERE reward IS NOT NULL "
                "GROUP BY target, method"
            ).fetchall()
        if not rows:
            return inserted
        by_target: dict[str | None, list[dict]] = {}
        for r in rows:
            by_target.setdefault(r["target"], []).append(dict(r))
        for target, methods in by_target.items():
            methods.sort(key=lambda x: -x["mu"])
            if len(methods) < 2:
                continue
            top, runner = methods[0], methods[1]
            if top["n"] >= 3 and top["mu"] > 0.05 and (top["mu"] - runner["mu"]) >= 0.1:
                pid = observe_pattern(
                    kind="method_winner", target=target, method=top["method"],
                    description=(
                        f"On target `{target}`, `{top['method']}` (μ={top['mu']:+.3f} over {top['n']} pulls) "
                        f"outperforms `{runner['method']}` (μ={runner['mu']:+.3f}) by {top['mu']-runner['mu']:.3f}."
                    ),
                    confidence=min(0.95, top["n"] / 20.0),
                    n_observations=top["n"],
                )
                if pid is not None:
                    inserted.append(pid)
    except Exception:
        pass
    return inserted


# ─── Summarize ────────────────────────────────────────────────────────────

def summarize() -> dict:
    """Top-level dashboard the `mlx train mind` command renders."""
    out = db.stats()
    if not out.get("exists"):
        return out
    try:
        with db.connect() as c:
            cur = c.cursor()
            row = cur.execute(
                "SELECT MAX(started_at) AS last_started FROM sessions"
            ).fetchone()
            out["last_session_started"] = row["last_started"] if row else None
            row = cur.execute(
                "SELECT COUNT(*) AS n FROM sessions WHERE ended_at IS NULL"
            ).fetchone()
            out["unfinished_sessions"] = int(row["n"]) if row else 0
            rows = cur.execute(
                "SELECT method, AVG(reward) AS mu, COUNT(*) AS n "
                "FROM turns WHERE reward IS NOT NULL "
                "GROUP BY method ORDER BY mu DESC LIMIT 5"
            ).fetchall()
            out["top_methods"] = [dict(r) for r in rows]
            rows = cur.execute(
                "SELECT target, COUNT(*) AS n FROM turns "
                "WHERE target IS NOT NULL GROUP BY target ORDER BY n DESC LIMIT 5"
            ).fetchall()
            out["top_targets"] = [dict(r) for r in rows]
            rows = cur.execute(
                "SELECT kind, COUNT(*) AS n FROM patterns "
                "GROUP BY kind ORDER BY n DESC"
            ).fetchall()
            out["pattern_counts"] = [dict(r) for r in rows]
    except Exception as e:
        out["summary_error"] = str(e)
    return out
