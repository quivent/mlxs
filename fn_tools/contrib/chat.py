"""Route a prompt to the running local MLX / llama.cpp server."""

from __future__ import annotations

import json
import socket
import subprocess
import urllib.error
import urllib.request

from mlx_mtp.fn_tools import Tool

_PREFER_PORT = 8001
_FALLBACK_PORTS = [8080, 8082, 11434, 5000]
_TIMEOUT = 60
_CONNECT_TIMEOUT = 1


def _find_server() -> tuple[str, int] | None:
    """Return (host, port) for the first responding local server.

    Checks preferred port 8001 first, then discovers via process scan,
    then falls back to a list of common ports.
    """
    candidates: list[int] = [_PREFER_PORT]

    # Discover via running processes (same pattern as discourse.py)
    try:
        result = subprocess.run(
            ["ps", "-eo", "pid,args"],
            capture_output=True, text=True, timeout=3,
        )
        for line in result.stdout.splitlines():
            if ("mlx_lm.server" in line or "mlx_mtp" in line or "llama-server" in line) \
                    and "grep" not in line:
                import re
                m = re.search(r"--port[= ](\d+)", line)
                if m:
                    p = int(m.group(1))
                    if p not in candidates:
                        candidates.append(p)
    except Exception:
        pass

    candidates.extend(p for p in _FALLBACK_PORTS if p not in candidates)

    for port in candidates:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=_CONNECT_TIMEOUT):
                return ("127.0.0.1", port)
        except OSError:
            continue

    return None


def _chat(
    prompt: str,
    model: str = "",
    system: str = "",
    max_tokens: int = 1024,
    temperature: float = 0.7,
    port: int = 0,
) -> dict:
    endpoint = ("127.0.0.1", port) if port else _find_server()
    if endpoint is None:
        checked = [_PREFER_PORT] + _FALLBACK_PORTS
        return {
            "error": (
                f"No local server found on ports {checked}. "
                "Start one with: mlx serve qwen  (or mlx serve llama)"
            )
        }

    host, resolved_port = endpoint
    url = f"http://{host}:{resolved_port}/v1/chat/completions"

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    body: dict = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if model:
        body["model"] = model

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            data = json.loads(resp.read())
            content = data["choices"][0]["message"]["content"]
            return {
                "reply": content,
                "model": data.get("model", ""),
                "server": f"{host}:{resolved_port}",
                "usage": data.get("usage", {}),
            }
    except urllib.error.HTTPError as exc:
        body_text = exc.read().decode(errors="replace")
        return {"error": f"HTTP {exc.code}: {body_text}"}
    except Exception as exc:
        return {"error": str(exc)}


TOOL = Tool(
    name="chat",
    description=(
        "Send a message to the running local MLX or llama.cpp model server and get a reply. "
        "Discovers the server automatically — checks port 8001 first, then running processes, "
        "then common fallback ports. Supply `port` to target a specific server."
    ),
    parameters={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The message to send to the model.",
            },
            "model": {
                "type": "string",
                "description": "Model name hint (optional; server default used if omitted).",
            },
            "system": {
                "type": "string",
                "description": "System message prepended before the prompt (optional).",
            },
            "max_tokens": {
                "type": "integer",
                "description": "Maximum tokens to generate. Default 1024.",
            },
            "temperature": {
                "type": "number",
                "description": "Sampling temperature 0.0–2.0. Default 0.7.",
            },
            "port": {
                "type": "integer",
                "description": "Target a specific port instead of auto-discovering. 0 = auto.",
            },
        },
        "required": ["prompt"],
    },
    handler=_chat,
)
