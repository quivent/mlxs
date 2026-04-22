"""Inter-model discourse — local models consulting and conversing with each other.

No external API. No API key. Self-reliant by design.

Two tools:
  discourse  — send a prompt to any running local server, with optional persona injection.
  converse   — run a structured multi-turn exchange between two model/persona configurations.

Server discovery mirrors cli._find_servers() via ps, kept self-contained to avoid
importing from cli.py.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from ._shared import BRILLIANT_MINDS_ROOT

_SERVER_PATTERN = re.compile(
    r"mlx_lm\.server|mlx_mtp.*serve|mlx_mtp.*server|llama-server"
)


# ─────────────────────────── server discovery ───────────────────────────────

def _find_local_servers() -> list[dict]:
    """Find running local serve processes via ps. Returns list of {port, model, pid}."""
    try:
        lines = subprocess.run(
            ["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True,
        ).stdout.splitlines()[1:]
    except Exception:
        return []

    out: list[dict] = []
    for line in lines:
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_s, args = parts
        if not _SERVER_PATTERN.search(args) or "grep" in args:
            continue
        if re.search(r"\bproxy\b", args):
            continue
        port_m = re.search(r"--port[= ](\d+)", args)
        model_m = re.search(r"--model[= ](\S+)", args) or re.search(r"\s-m\s+(\S+)", args)
        if not port_m:
            continue
        try:
            out.append({
                "pid": int(pid_s),
                "port": int(port_m.group(1)),
                "model": model_m.group(1) if model_m else "?",
            })
        except ValueError:
            continue
    return out


def _probe(host: str, port: int) -> bool:
    from urllib import request
    try:
        request.urlopen(f"http://{host}:{port}/health", timeout=2)
        return True
    except Exception:
        return False


def _shortname(model_path: str) -> str:
    name = Path(model_path).name.lower()
    for alias in ("llama", "qwen", "gemma", "mistral", "phi", "deepseek", "smollm"):
        if alias in name:
            return alias
    return name[:20]


def _select_server(model: str | None, servers: list[dict]) -> dict | None:
    host = "127.0.0.1"
    if model is not None:
        if model.isdigit():
            for s in servers:
                if str(s["port"]) == model and _probe(host, s["port"]):
                    return s
        else:
            for s in servers:
                m = model.lower()
                if (_shortname(s["model"]) == m or m in s["model"].lower()) and _probe(host, s["port"]):
                    return s
    # any healthy
    for s in servers:
        if _probe(host, s["port"]):
            return s
    return None


# ─────────────────────────── persona loading ────────────────────────────────

def _load_persona(name: str) -> str | None:
    """Load a mind's IDENTITY.md from the brilliant minds corpus."""
    minds_root = BRILLIANT_MINDS_ROOT / "minds"
    if not minds_root.exists():
        return None
    norm = name.lower().replace("-", "_").replace(" ", "_")
    for d in sorted(minds_root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if d.name == norm or d.name.endswith(f"_{norm}") or d.name.startswith(f"{norm}_"):
            identity = d / "IDENTITY.md"
            if identity.exists():
                try:
                    return identity.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    return None
    return None


# ─────────────────────────── discourse ──────────────────────────────────────

def tool_discourse(prompt: str, model: str | None = None,
                   persona: str | None = None,
                   messages: list[dict] | None = None,
                   max_tokens: int = 512) -> dict[str, Any]:
    """Send a prompt to a running local model. Self-reliant oracle — no API key needed.

    model:     alias (e.g. 'llama', 'qwen') or port number. Default: first healthy server.
    persona:   mind name from the brilliant minds corpus, injected as system prompt
               (e.g. 'feynman', 'shannon', 'turing'). Use the minds tool to list options.
    messages:  prior conversation history for multi-turn. The tool returns updated messages
               so you can pass them back for continued dialogue.
    """
    host = "127.0.0.1"
    servers = _find_local_servers()
    if not servers:
        return {"error": "no running local servers. Start one with: mlx serve <model>"}

    server = _select_server(model, servers)
    if server is None:
        return {
            "error": "no healthy server matched",
            "available": [{"port": s["port"], "model": _shortname(s["model"])} for s in servers],
        }

    port = server["port"]
    model_label = _shortname(server["model"])

    # Build message list
    msgs: list[dict] = list(messages) if messages else []

    # Persona injection — prepend or replace system message
    persona_name: str | None = None
    if persona:
        persona_text = _load_persona(persona)
        if persona_text is None:
            return {"error": f"persona not found: {persona!r}. Use minds tool (op=list) to see options."}
        msgs = [{"role": "system", "content": persona_text}] + [
            m for m in msgs if m.get("role") != "system"
        ]
        persona_name = persona

    msgs.append({"role": "user", "content": prompt})

    body = json.dumps({"messages": msgs, "max_tokens": max_tokens}).encode()
    from urllib import request as _req
    req = _req.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    try:
        with _req.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode())
    except Exception as e:
        return {"error": f"request failed: {type(e).__name__}: {e}"}

    choice = payload.get("choices", [{}])[0]
    content = choice.get("message", {}).get("content") or ""

    updated_msgs = msgs + [{"role": "assistant", "content": content}]
    return {
        "response": content,
        "model": model_label,
        "port": port,
        "persona": persona_name,
        "messages": updated_msgs,  # pass back for continued conversation
    }


# ─────────────────────────── converse ───────────────────────────────────────

def tool_converse(topic: str, persona_a: str | None = None, persona_b: str | None = None,
                  model_a: str | None = None, model_b: str | None = None,
                  rounds: int = 2, max_tokens: int = 300) -> dict[str, Any]:
    """Run a structured multi-turn dialogue between two model/persona configurations.

    One model (or persona) opens on the topic; the other responds; they alternate.
    Both can run on the same physical server with different personas, or on different servers.

    persona_a / persona_b: mind names (feynman, shannon, linus, turing, ...).
    model_a / model_b:     server alias or port. Default: first healthy server for both.
    rounds:                number of full A→B exchanges (total turns = rounds * 2).
    max_tokens:            token budget per turn.
    """
    transcript: list[dict] = []
    label_a = persona_a or model_a or "model_a"
    label_b = persona_b or model_b or "model_b"

    # A opens
    r = tool_discourse(prompt=topic, model=model_a, persona=persona_a, max_tokens=max_tokens)
    if "error" in r:
        return {"error": f"{label_a} failed to open: {r['error']}"}

    a_text = r["response"]
    transcript.append({"speaker": label_a, "text": a_text})

    for i in range(rounds):
        # B responds to A's last utterance
        r = tool_discourse(prompt=a_text, model=model_b, persona=persona_b, max_tokens=max_tokens)
        if "error" in r:
            return {
                "error": f"{label_b} failed (round {i + 1}): {r['error']}",
                "transcript": transcript,
            }
        b_text = r["response"]
        transcript.append({"speaker": label_b, "text": b_text})

        if i < rounds - 1:
            # A responds to B before the next round
            r = tool_discourse(prompt=b_text, model=model_a, persona=persona_a, max_tokens=max_tokens)
            if "error" in r:
                return {
                    "error": f"{label_a} failed (round {i + 1}): {r['error']}",
                    "transcript": transcript,
                }
            a_text = r["response"]
            transcript.append({"speaker": label_a, "text": a_text})

    return {
        "topic": topic,
        "participants": [label_a, label_b],
        "turns": len(transcript),
        "transcript": transcript,
    }
