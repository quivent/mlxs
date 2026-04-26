"""mlxs.train mind — SQLite substrate.

A single embedded database that holds everything the system has ever
learned. Ships next to the package; copies to user-writable location on
first run if a bundled seed exists. Otherwise initialized fresh.

  Bundled (compiled):  <package_dir>/mind.seed.db    (read-only)
  User-writable:       ~/.mlx/train/mind.db          (live)

On first call, if user DB doesn't exist:
  - if seed exists, copy seed → user DB
  - else, create empty schema

Schema is versioned via the `meta` table key `schema_version`. Every
table carries a `schema_version` column too (defaulted) so older rows
remain identifiable after a future migration.

Schema (mlxs.train.mind v1):

  meta                key/value (schema_version, db_birth, last_compaction_at)
  sessions            every auto/live/minds/operator session
  turns               every turn within those sessions
  adapters            every trained adapter slot
  patterns            patterns the system has noticed about itself
  hardware_snapshots  hardware at session start
  reports             generated reports (eval, choir, shuffle, observatory)
  reflections         pattern + lessons emitted by `mlx train auto` after a session
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "mlxs.train.mind v1"


# ─── Paths ────────────────────────────────────────────────────────────────

_PACKAGE_DIR = Path(__file__).parent
_SEED_DB = _PACKAGE_DIR / "mind.seed.db"           # bundled when compiled
_USER_DB = Path.home() / ".mlx" / "train" / "mind.db"


def db_path() -> Path:
    """Return the path the live database lives at (creating dirs as needed)."""
    _USER_DB.parent.mkdir(parents=True, exist_ok=True)
    return _USER_DB


def seed_path() -> Path:
    return _SEED_DB


# ─── DDL ──────────────────────────────────────────────────────────────────

_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,
    started_at      REAL NOT NULL,
    ended_at        REAL,
    role            TEXT NOT NULL,
    target          TEXT,
    target_kind     TEXT,
    model_alias     TEXT,
    model_repo      TEXT,
    methods         TEXT,
    n_turns         INTEGER DEFAULT 0,
    n_kept          INTEGER DEFAULT 0,
    n_undone        INTEGER DEFAULT 0,
    n_skipped       INTEGER DEFAULT 0,
    last_shift      REAL,
    schema_version  TEXT NOT NULL DEFAULT 'mlxs.train.mind v1',
    extras          TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_target ON sessions(target);
CREATE INDEX IF NOT EXISTS idx_sessions_role ON sessions(role);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at);

CREATE TABLE IF NOT EXISTS turns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    turn_idx        INTEGER NOT NULL,
    ts              REAL NOT NULL,
    target          TEXT,
    method          TEXT,
    hp              TEXT,
    total_delta     REAL,
    metacog_n       INTEGER,
    shift           REAL,
    reward          REAL,
    action          TEXT,
    skipped_reason  TEXT,
    schema_version  TEXT NOT NULL DEFAULT 'mlxs.train.mind v1',
    extras          TEXT,
    FOREIGN KEY(session_id) REFERENCES sessions(id)
);
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_turns_target_method ON turns(target, method);
CREATE INDEX IF NOT EXISTS idx_turns_method ON turns(method);
CREATE INDEX IF NOT EXISTS idx_turns_ts ON turns(ts);

CREATE TABLE IF NOT EXISTS adapters (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    kind            TEXT NOT NULL,
    name            TEXT NOT NULL,
    path            TEXT NOT NULL,
    model_alias     TEXT,
    method          TEXT,
    rank            INTEGER,
    scale           REAL,
    num_layers      INTEGER,
    trained_at      REAL,
    n_turns_trained INTEGER,
    schema_version  TEXT NOT NULL DEFAULT 'mlxs.train.mind v1',
    extras          TEXT,
    UNIQUE(kind, name)
);
CREATE INDEX IF NOT EXISTS idx_adapters_kind ON adapters(kind);

CREATE TABLE IF NOT EXISTS patterns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    discovered_at   REAL NOT NULL,
    kind            TEXT NOT NULL,
    target          TEXT,
    method          TEXT,
    description     TEXT NOT NULL,
    confidence      REAL,
    n_observations  INTEGER,
    schema_version  TEXT NOT NULL DEFAULT 'mlxs.train.mind v1',
    extras          TEXT
);
CREATE INDEX IF NOT EXISTS idx_patterns_kind ON patterns(kind);
CREATE INDEX IF NOT EXISTS idx_patterns_target ON patterns(target);

CREATE TABLE IF NOT EXISTS hardware_snapshots (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL NOT NULL,
    cpu_brand       TEXT,
    memsize         INTEGER,
    gpu_name        TEXT,
    gpu_cores       INTEGER,
    disk_free       INTEGER,
    mlx_device      TEXT,
    schema_version  TEXT NOT NULL DEFAULT 'mlxs.train.mind v1',
    extras          TEXT
);

CREATE TABLE IF NOT EXISTS reports (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL NOT NULL,
    kind            TEXT NOT NULL,
    target          TEXT,
    path            TEXT,
    summary         TEXT,
    schema_version  TEXT NOT NULL DEFAULT 'mlxs.train.mind v1',
    extras          TEXT
);
CREATE INDEX IF NOT EXISTS idx_reports_kind ON reports(kind);

CREATE TABLE IF NOT EXISTS reflections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT,
    ts              REAL NOT NULL,
    text            TEXT NOT NULL,
    schema_version  TEXT NOT NULL DEFAULT 'mlxs.train.mind v1',
    extras          TEXT
);

CREATE TABLE IF NOT EXISTS model_catalog (
    alias              TEXT PRIMARY KEY,
    repo               TEXT NOT NULL,
    family             TEXT,           -- llama, qwen, ...
    parameters_label   TEXT,           -- "1B", "3B", "70B"
    n_layers           INTEGER,
    hidden_dim         INTEGER,
    vocab_size         INTEGER,
    default_lora_rank  INTEGER,
    default_lora_scale REAL,
    default_num_lora   INTEGER,
    recommended_max_tokens INTEGER,
    estimated_bytes    INTEGER,        -- 4-bit RAM footprint
    good_as_draft      INTEGER,        -- 0 / 1
    backend            TEXT,           -- mlx | llamacpp
    description        TEXT,
    schema_version     TEXT NOT NULL DEFAULT 'mlxs.train.mind v1',
    extras             TEXT
);

CREATE TABLE IF NOT EXISTS model_signatures (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    alias           TEXT NOT NULL,
    captured_at     REAL NOT NULL,
    fingerprint     TEXT NOT NULL,    -- JSON-encoded summary
    schema_version  TEXT NOT NULL DEFAULT 'mlxs.train.mind v1',
    FOREIGN KEY(alias) REFERENCES model_catalog(alias)
);
CREATE INDEX IF NOT EXISTS idx_signatures_alias ON model_signatures(alias);
"""


# ─── Catalog seed ─────────────────────────────────────────────────────────

# Per-model defaults known at design time. Anything not here has empty
# rows and the registry fallback. These numbers are conservative: the
# `estimated_bytes` is what `awareness.estimate_model_bytes` already uses.

_CATALOG_SEED: list[dict] = [
    # Llama 3.x family
    {"alias": "llama-tiny",  "family": "llama", "parameters_label": "1B",
     "n_layers": 16,  "hidden_dim": 2048,  "vocab_size": 128256,
     "default_lora_rank": 32, "default_lora_scale": 20.0, "default_num_lora": 16,
     "recommended_max_tokens": 256, "estimated_bytes": int(1.5 * (1024**3)),
     "good_as_draft": 1, "backend": "mlx",
     "description": "Llama-3.2-1B-Instruct — fastest substrate, 16 transformer layers."},
    {"alias": "llama-small", "family": "llama", "parameters_label": "3B",
     "n_layers": 28,  "hidden_dim": 3072,  "vocab_size": 128256,
     "default_lora_rank": 32, "default_lora_scale": 20.0, "default_num_lora": 16,
     "recommended_max_tokens": 256, "estimated_bytes": int(2.5 * (1024**3)),
     "good_as_draft": 1, "backend": "mlx",
     "description": "Llama-3.2-3B-Instruct — middle substrate, 28 layers."},
    {"alias": "llama",       "family": "llama", "parameters_label": "70B",
     "n_layers": 80,  "hidden_dim": 8192,  "vocab_size": 128256,
     "default_lora_rank": 32, "default_lora_scale": 20.0, "default_num_lora": 16,
     "recommended_max_tokens": 512, "estimated_bytes": int(42 * (1024**3)),
     "good_as_draft": 0, "backend": "mlx",
     "description": "Llama-3.3-70B-Instruct — synthesis-grade reasoning, 80 layers."},
    # Qwen
    {"alias": "qwen",        "family": "qwen", "parameters_label": "27B",
     "n_layers": 64,  "hidden_dim": 5120,  "vocab_size": 152064,
     "default_lora_rank": 32, "default_lora_scale": 20.0, "default_num_lora": 16,
     "recommended_max_tokens": 512, "estimated_bytes": int(18 * (1024**3)),
     "good_as_draft": 0, "backend": "mlx",
     "description": "Qwen3.5-27B — historic MTP target."},
    {"alias": "qwen-small",  "family": "qwen", "parameters_label": "2B",
     "n_layers": None, "hidden_dim": None, "vocab_size": None,
     "default_lora_rank": 32, "default_lora_scale": 20.0, "default_num_lora": 16,
     "recommended_max_tokens": 256, "estimated_bytes": int(2 * (1024**3)),
     "good_as_draft": 1, "backend": "mlx",
     "description": "Qwen3.5-2B — small Qwen draft."},
    {"alias": "qwen-tiny",   "family": "qwen", "parameters_label": "0.6B",
     "n_layers": None, "hidden_dim": None, "vocab_size": None,
     "default_lora_rank": 16, "default_lora_scale": 20.0, "default_num_lora": 16,
     "recommended_max_tokens": 256, "estimated_bytes": int(0.6 * (1024**3)),
     "good_as_draft": 1, "backend": "mlx",
     "description": "Qwen3-0.6B — tiniest known."},
]


def seed_catalog() -> int:
    """Populate model_catalog from the design-time seed.

    Idempotent: INSERT OR IGNORE so this is safe to call on every
    `mlx train mind` invocation. Returns rows added (best-effort count).
    """
    n_added = 0
    try:
        with connect() as c:
            cur = c.cursor()
            for entry in _CATALOG_SEED:
                # Look up the live repo at registration time, not at seed-write time.
                try:
                    from mlxs.models_registry import by_alias
                    p = by_alias(entry["alias"])
                    repo = p.repo if p else ""
                except Exception:
                    repo = ""
                cur.execute(
                    "INSERT OR IGNORE INTO model_catalog("
                    "alias, repo, family, parameters_label, n_layers, hidden_dim, "
                    "vocab_size, default_lora_rank, default_lora_scale, default_num_lora, "
                    "recommended_max_tokens, estimated_bytes, good_as_draft, "
                    "backend, description) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (entry["alias"], repo, entry["family"], entry["parameters_label"],
                     entry.get("n_layers"), entry.get("hidden_dim"), entry.get("vocab_size"),
                     entry["default_lora_rank"], entry["default_lora_scale"],
                     entry["default_num_lora"], entry["recommended_max_tokens"],
                     entry["estimated_bytes"], entry["good_as_draft"],
                     entry["backend"], entry["description"]),
                )
                if cur.rowcount > 0:
                    n_added += 1
            c.commit()
    except Exception:
        pass
    return n_added


# ─── Connection / init ────────────────────────────────────────────────────

def _initialize_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA_DDL)
    cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                ("schema_version", SCHEMA_VERSION))
    cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                ("db_birth", str(time.time())))
    conn.commit()


def _ensure_user_db() -> Path:
    p = db_path()
    if p.exists():
        # Always migrate-up: an older user DB from before model_catalog
        # was added needs the new tables installed. _SCHEMA_DDL is all
        # CREATE TABLE IF NOT EXISTS so this is safe to run every time.
        try:
            conn = sqlite3.connect(str(p))
            _initialize_schema(conn)
            conn.close()
        except Exception:
            pass
        try:
            maybe_backup()  # throttled — one per hour by default
        except Exception:
            pass
        return p
    seed = seed_path()
    if seed.exists():
        shutil.copy2(seed, p)
        # Same migrate-up step on the copied seed.
        try:
            conn = sqlite3.connect(str(p))
            _initialize_schema(conn)
            conn.close()
        except Exception:
            pass
        return p
    # Create empty
    conn = sqlite3.connect(str(p))
    try:
        _initialize_schema(conn)
    finally:
        conn.close()
    return p


# ─── Memory residency ────────────────────────────────────────────────────
#
# A file on disk is a journal. A memory is something the body holds in
# its body. SQLite supports mmap'ing the entire DB file into the process
# address space — reads then become direct memory access, no syscall
# overhead per query. WAL journal mode permits concurrent readers
# (multiple `mlx` processes querying the same mind without blocking).
# Together these turn the mind from "a file we read" into "a contiguous
# region of our memory."

MMAP_SIZE_BYTES = 256 * 1024 * 1024   # 256 MiB upper bound (lazy — only
                                       # actual pages are paged in)
PAGE_CACHE_KIB  = 65536                # 64 MiB of in-memory page cache


def _apply_residency_pragmas(conn: sqlite3.Connection) -> None:
    """Map the DB into memory, enable WAL, configure the page cache.

    Idempotent — every connect() re-applies these. journal_mode and
    synchronous are persisted in the DB header; the rest are
    per-connection.
    """
    cur = conn.cursor()
    cur.execute(f"PRAGMA mmap_size = {MMAP_SIZE_BYTES}")
    cur.execute(f"PRAGMA cache_size = -{PAGE_CACHE_KIB}")
    cur.execute("PRAGMA journal_mode = WAL")
    cur.execute("PRAGMA synchronous = NORMAL")
    cur.execute("PRAGMA temp_store = MEMORY")
    cur.execute("PRAGMA foreign_keys = ON")


def memory_layout() -> dict:
    """Snapshot the current SQLite memory configuration.

    Surfaced by `mlx train mind --memory` — confirms mmap is sized
    correctly, WAL is on, page cache is configured.
    """
    out: dict = {}
    p = db_path()
    if not p.exists():
        return out
    try:
        conn = sqlite3.connect(str(p))
        try:
            _apply_residency_pragmas(conn)
            cur = conn.cursor()
            for k in ("mmap_size", "cache_size", "journal_mode",
                      "synchronous", "temp_store", "page_size",
                      "page_count", "foreign_keys"):
                row = cur.execute(f"PRAGMA {k}").fetchone()
                if row is not None:
                    out[k] = row[0]
            if "page_size" in out and "page_count" in out:
                out["bytes_in_db"] = int(out["page_size"]) * int(out["page_count"])
            out["disk_bytes"] = p.stat().st_size
            out["mmap_size_human"] = (
                f"{int(out.get('mmap_size', 0)) / (1024 ** 2):.0f} MiB"
            )
        finally:
            conn.close()
    except Exception as e:
        out["error"] = str(e)
    return out


@contextmanager
def connect():
    """Yield a sqlite3.Connection with the mind RESIDENT in memory.

    Every connection runs `_apply_residency_pragmas`: mmap the DB file
    into our address space, set up the page cache, enable WAL.
    """
    p = _ensure_user_db()
    conn = sqlite3.connect(str(p))
    conn.row_factory = sqlite3.Row
    _apply_residency_pragmas(conn)
    try:
        yield conn
    finally:
        conn.close()


def schema_text() -> str:
    """The DDL used to bootstrap a fresh DB. Useful for `mlx train mind --schema`."""
    return _SCHEMA_DDL.strip()


def is_initialized() -> bool:
    p = db_path()
    if not p.exists():
        return False
    try:
        with connect() as c:
            r = c.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='meta'"
            ).fetchone()
            return r is not None
    except Exception:
        return False


# ─── Backup ──────────────────────────────────────────────────────────────

_BACKUP_INTERVAL_SECS = 3600.0   # one auto-backup at most every hour


def maybe_backup(*, force: bool = False) -> Path | None:
    """Snapshot mind.db → mind_backups/mind.db.bak.<timestamp>.

    Cheap insurance against SQLite corruption mid-write. Throttled to
    one backup per hour unless `force=True`. Keeps the 5 most recent.
    """
    p = db_path()
    if not p.exists():
        return None
    backup_dir = p.parent / "mind_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    if not force:
        existing = sorted(backup_dir.glob("mind.db.bak.*"))
        if existing:
            try:
                last = existing[-1].stat().st_mtime
                if (time.time() - last) < _BACKUP_INTERVAL_SECS:
                    return None
            except OSError:
                pass
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    target = backup_dir / f"mind.db.bak.{stamp}"
    try:
        shutil.copy2(p, target)
    except OSError:
        return None
    # Prune to the 5 most recent
    existing = sorted(backup_dir.glob("mind.db.bak.*"))
    for stale in existing[:-5]:
        try:
            stale.unlink()
        except OSError:
            pass
    return target


# ─── Bundle / seed helpers ────────────────────────────────────────────────

def export_seed(out_path: Path | None = None) -> Path:
    """Snapshot the current user DB into a seed file ready to bundle.

    Use case: `mlx train mind --bundle` exports the live mind into
    `mind.seed.db` next to the package, so the next compile/build picks
    it up and ships with that knowledge baked in.
    """
    p = db_path()
    out = out_path or _SEED_DB
    if not p.exists():
        # Initialize an empty DB and seed from that
        _ensure_user_db()
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, out)
    return out


def import_jsonl_history(history_path: Path) -> int:
    """Backfill the DB from an existing auto/learnings history.jsonl.

    Returns the number of turns inserted.
    """
    if not history_path.exists():
        return 0
    n = 0
    with connect() as conn, history_path.open() as fh:
        cur = conn.cursor()
        seen_sessions: set[str] = set()
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            sid = r.get("session_id")
            if not sid:
                continue
            if sid not in seen_sessions:
                cur.execute(
                    "INSERT OR IGNORE INTO sessions(id, started_at, role, target, "
                    "target_kind, model_alias) VALUES (?, ?, ?, ?, ?, ?)",
                    (sid, float(r.get("ts") or 0), "auto",
                     r.get("target"), r.get("target_kind"),
                     r.get("model_alias")),
                )
                seen_sessions.add(sid)
            cur.execute(
                "INSERT INTO turns(session_id, turn_idx, ts, target, method, hp, "
                "total_delta, metacog_n, shift, reward, action, skipped_reason, extras) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sid, int(r.get("turn") or 0), float(r.get("ts") or 0),
                 r.get("target"), r.get("method"),
                 json.dumps(r.get("hp") or {}, default=str),
                 r.get("total_delta"), r.get("metacog_n"),
                 r.get("shift"), r.get("reward"), r.get("action"),
                 r.get("skipped_reason"), json.dumps(r.get("extras") or {}, default=str)),
            )
            n += 1
        conn.commit()
    return n


def stats() -> dict:
    """Quick row counts for every table — used by `mlx train mind`.

    Always ensures the DB exists (creating from seed or fresh) so the
    `mlx train mind` dashboard never reports `?`. Also surfaces the
    mmap configuration so the dashboard can show the mind is RESIDENT,
    not just durable.
    """
    p = _ensure_user_db()
    out: dict[str, Any] = {"path": str(p), "exists": p.exists(),
                           "bytes": p.stat().st_size if p.exists() else 0,
                           "memory": memory_layout()}
    try:
        with connect() as c:
            cur = c.cursor()
            for table in ("sessions", "turns", "adapters", "patterns",
                          "hardware_snapshots", "reports", "reflections",
                          "model_catalog", "model_signatures"):
                row = cur.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
                out[table] = int(row["n"]) if row else 0
            row = cur.execute(
                "SELECT value FROM meta WHERE key='schema_version'"
            ).fetchone()
            out["schema_version"] = row["value"] if row else None
            row = cur.execute(
                "SELECT value FROM meta WHERE key='db_birth'"
            ).fetchone()
            out["db_birth"] = float(row["value"]) if row else None
    except Exception as e:
        out["error"] = str(e)
    return out
