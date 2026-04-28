"""interpreter — the second inference (model-of-a-model).

A SECOND inference call reads Llama's prose and outputs Intent. No regex,
no JSON envelope on Llama's side, no reserved tokens. Just prose in →
Intent out via another OpenAI-compat /v1/chat/completions hit.

Few-shot prompt is assembled at call time from the seed examples and the
current Params. The interpreter is deliberately constrained: it only ever
asks "should this prose trigger an action?" — it does not interpret the
chat itself.

If the inference fails, we RAISE. There is no try/except → MLX fallback;
the architecture requires the second inference to succeed or for the
caller to know it didn't.
"""
from __future__ import annotations

import json
import urllib.request as _ureq
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlxs.cooperate.params import Params


_EXAMPLES_DIR = Path(__file__).parent / "examples"


@dataclass(frozen=True)
class Intent:
    action: str | None
    args: dict = field(default_factory=dict)
    confidence: float = 0.0
    reason: str = ""


# ─── Prompt assembly ─────────────────────────────────────────────────────


_SYSTEM = (
    "You are an interpreter. You read another model's last response and "
    "decide whether the prose IMPLIES a single concrete tooling action. "
    "Output Intent JSON ONLY — never repeat the prose, never explain. "
    "Confidence reflects how clearly an action is implied, not how good "
    "the action would be. action=null when the prose is conversation, "
    "commentary, reasoning, or describes the system rather than directing "
    "it. Commentary about the auto-tuner, thresholds, or tuning itself is "
    "ALWAYS action=null — the system tunes from outcomes, not from prose "
    "about tuning.\n"
    "\n"
    "Output schema (one line, valid JSON):\n"
    '{"action": <string|null>, "args": <flat dict of strings>, '
    '"confidence": <float in [0,1]>, "reason": <one short clause>}\n'
)


def _load_examples(name: str) -> str:
    path = _EXAMPLES_DIR / f"{name}.txt"
    if not path.exists():
        # The seed file ships in the package — its absence is a packaging bug.
        raise FileNotFoundError(
            f"interpreter examples missing: {path}. "
            f"The package shipped without its few-shot seed."
        )
    return path.read_text(encoding="utf-8")


def _scope_clause(scope: str) -> str:
    if scope == "commands":
        return "Restrict actions to shell commands (action=\"shell\")."
    if scope == "files":
        return "Restrict actions to file edits (action=\"edit_file\")."
    if scope == "proxy":
        return "Restrict actions to proxy/server lifecycle commands."
    return "All action types are eligible."


def _build_prompt(prose: str, params: "Params", history: list) -> list[dict]:
    """Compose system + few-shot + the live prose into chat-completion messages."""
    examples = _load_examples(params.examples)
    sys_msg = (
        _SYSTEM
        + "\n"
        + _scope_clause(params.scope)
        + "\n\nFew-shot examples (PROSE → INTENT):\n\n"
        + examples
    )
    user_msg = (
        "PROSE:\n"
        + prose.strip()
        + "\n\nINTENT:"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


# ─── Inference call ──────────────────────────────────────────────────────


def _post_chat(endpoint: str, model: str, messages: list[dict],
               *, timeout: float = 30.0) -> str:
    body = json.dumps({
        "model": model if model and model != "same" else "default",
        "messages": messages,
        "max_tokens": 256,
        "temperature": 0.0,
    }).encode()
    req = _ureq.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _ureq.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"interpreter: no choices in response: {payload!r}")
    msg = choices[0].get("message") or {}
    text = msg.get("content")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"interpreter: empty content in response: {payload!r}")
    return text


# ─── Parsing ─────────────────────────────────────────────────────────────


def _parse_intent(text: str) -> Intent:
    """Take the interpreter's literal output and turn it into an Intent.

    The interpreter is prompted to return Intent JSON only. We tolerate a
    leading sentinel ("INTENT:") if the model echoes it, and we locate
    the JSON object by finding the first '{' and matching brace.
    """
    s = text.strip()
    if s.upper().startswith("INTENT:"):
        s = s.split(":", 1)[1].strip()

    start = s.find("{")
    if start < 0:
        raise ValueError(f"interpreter: no JSON object in: {text!r}")
    depth = 0
    end = -1
    for i, ch in enumerate(s[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end < 0:
        raise ValueError(f"interpreter: unbalanced JSON in: {text!r}")

    obj = json.loads(s[start:end])
    action = obj.get("action")
    if action is not None and not isinstance(action, str):
        raise ValueError(f"interpreter: action must be string|null: {obj!r}")
    args = obj.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError(f"interpreter: args must be a dict: {obj!r}")
    args = {str(k): str(v) for k, v in args.items()}
    confidence = float(obj.get("confidence", 0.0))
    confidence = max(0.0, min(1.0, confidence))
    reason = str(obj.get("reason", "") or "")

    if action is None:
        # Discard any args/confidence drift on no-action — keep it clean.
        return Intent(action=None, args={}, confidence=0.0, reason=reason)
    return Intent(action=action, args=args, confidence=confidence, reason=reason)


# ─── Public API ──────────────────────────────────────────────────────────


def interpret(prose: str, *, params: "Params", history: list[dict] | None = None) -> Intent:
    """Run a second inference over Llama's last response.

    Few-shot prompt is assembled at call time from the configured examples
    and the current params (scope, etc.). Hits the same OpenAI-compat
    endpoint mlxs uses for chat. Returns Intent.

    Raises on inference or parsing failure — there is no MLX fallback. The
    second inference IS the interpretation.
    """
    history = history or []
    messages = _build_prompt(prose, params, history)
    text = _post_chat(params.endpoint, params.interpreter_model, messages)
    return _parse_intent(text)
