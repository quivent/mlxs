from __future__ import annotations

import json
from typing import Any

from ._shared import TASKS_PATH, _ensure_state_dir


def _load_tasks() -> list[dict[str, Any]]:
    _ensure_state_dir()
    if not TASKS_PATH.exists():
        return []
    try:
        data = json.loads(TASKS_PATH.read_text())
        if isinstance(data, list):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return []


def _save_tasks(tasks: list[dict[str, Any]]) -> None:
    _ensure_state_dir()
    TASKS_PATH.write_text(json.dumps(tasks, indent=2))


def _next_id(tasks: list[dict[str, Any]]) -> int:
    return max((int(t.get("id", 0)) for t in tasks), default=0) + 1


def tool_tasks(op: str = "list", **kwargs: Any) -> dict[str, Any]:
    """Task list at ~/.mlx/develop/tasks.json. Ops: list, add, update, done, delete, next."""
    tasks = _load_tasks()

    if op == "list":
        status = kwargs.get("status")
        out = [t for t in tasks if status is None or t.get("status") == status]
        return {"count": len(out), "tasks": out}

    if op == "add":
        subject = kwargs.get("subject")
        if not subject:
            return {"error": "subject required"}
        t = {"id": _next_id(tasks), "subject": subject, "status": "pending", "notes": kwargs.get("notes", "")}
        tasks.append(t)
        _save_tasks(tasks)
        return {"added": t, "count": len(tasks)}

    if op == "update":
        tid = kwargs.get("id")
        if tid is None:
            return {"error": "id required"}
        for t in tasks:
            if int(t.get("id", 0)) == int(tid):
                for field in ("subject", "status", "notes"):
                    if field in kwargs and kwargs[field] is not None:
                        t[field] = kwargs[field]
                if t.get("status") not in (None, "pending", "in_progress", "done"):
                    return {"error": f"bad status: {t['status']}"}
                _save_tasks(tasks)
                return {"updated": t}
        return {"error": f"no task id={tid}"}

    if op == "done":
        tid = kwargs.get("id")
        if tid is None:
            return {"error": "id required"}
        for t in tasks:
            if int(t.get("id", 0)) == int(tid):
                t["status"] = "done"
                _save_tasks(tasks)
                return {"done": t}
        return {"error": f"no task id={tid}"}

    if op == "delete":
        tid = kwargs.get("id")
        if tid is None:
            return {"error": "id required"}
        remaining = [t for t in tasks if int(t.get("id", 0)) != int(tid)]
        if len(remaining) == len(tasks):
            return {"error": f"no task id={tid}"}
        _save_tasks(remaining)
        return {"deleted": int(tid), "count": len(remaining)}

    if op == "next":
        for t in tasks:
            if t.get("status") == "in_progress":
                return {"next": t, "reason": "in_progress"}
        for t in tasks:
            if t.get("status") == "pending":
                return {"next": t, "reason": "pending"}
        return {"next": None, "reason": "nothing queued"}

    return {"error": f"unknown op: {op}"}
