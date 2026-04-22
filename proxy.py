"""Claude Messages API → OpenAI chat-completions reverse proxy.

This proxy does NOT load any model weights. It just translates Anthropic-style
`/v1/messages` requests into OpenAI-style `/v1/chat/completions` requests and
forwards them to a running `mlx serve` backend (default http://127.0.0.1:8081).

Memory: ~50 MB. Adds zero model overhead on top of the backend server.

Launched by `mlx proxy` (cli.py::_cmd_proxy).
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional, Union

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


# ─── Claude Messages API request/response models ──────────────────────────

class ContentBlockText(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ContentBlockImage(BaseModel):
    type: Literal["image"] = "image"
    source: dict[str, Any]


class ContentBlockToolUse(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any]


class ContentBlockToolResult(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: Union[str, list[dict[str, Any]], dict[str, Any], list[Any], Any]


class SystemContent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ThinkingConfig(BaseModel):
    # Claude sends at least "enabled", "disabled", "adaptive" — accept anything.
    type: str
    budget_tokens: Optional[int] = None


class Tool(BaseModel):
    name: str
    description: Optional[str] = None
    input_schema: dict[str, Any]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: Union[
        str,
        list[Union[ContentBlockText, ContentBlockImage,
                   ContentBlockToolUse, ContentBlockToolResult]],
    ]


class MessagesRequest(BaseModel):
    model: str
    max_tokens: int
    messages: list[Message]
    system: Optional[Union[str, list[SystemContent]]] = None
    stop_sequences: Optional[list[str]] = None
    stream: Optional[bool] = False
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    metadata: Optional[dict[str, Any]] = None
    tools: Optional[list[Tool]] = None
    tool_choice: Optional[dict[str, Any]] = None
    thinking: Optional[ThinkingConfig] = None
    original_model: Optional[str] = None


class TokenCountRequest(BaseModel):
    model: str
    messages: list[Message]
    system: Optional[Union[str, list[SystemContent]]] = None
    tools: Optional[list[Tool]] = None
    thinking: Optional[ThinkingConfig] = None
    tool_choice: Optional[dict[str, Any]] = None
    original_model: Optional[str] = None


# ─── Globals ──────────────────────────────────────────────────────────────

_state: dict[str, Any] = {
    "backend_url": "http://127.0.0.1:8081",
    "api_name": "claude-4-sonnet-20250514",
    "client": None,  # shared httpx.AsyncClient
}


# ─── Translation: Claude → OpenAI ─────────────────────────────────────────

def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if hasattr(block, "type") and block.type == "text":
            parts.append(block.text)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return " ".join(parts)


def _extract_system(system) -> Optional[str]:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        return " ".join(c.text for c in system)
    return None


def _resolve_thinking(req_thinking: Optional["ThinkingConfig"]) -> bool:
    """Thinking is OFF by default on every model, period.

    Llama doesn't have a thinking template; qwen3 emits `<think>...</think>`
    blocks that Claude Code renders as prose and confuse the output. Net loss.

    Opt in with `MLX_PROXY_THINKING=on` if you really want it, OR send
    `thinking.type=enabled` explicitly in the request.
    """
    if os.environ.get("MLX_PROXY_THINKING", "").lower() == "on":
        return True
    return bool(req_thinking and (req_thinking.type or "").lower() == "enabled")


def _to_openai_payload(req: MessagesRequest) -> dict:
    """Convert a Claude Messages request to OpenAI chat-completions format."""
    msgs: list[dict] = []
    sys_text = _extract_system(req.system)
    if sys_text:
        msgs.append({"role": "system", "content": sys_text})
    for m in req.messages:
        msgs.append({"role": m.role, "content": _extract_text(m.content)})

    payload: dict = {
        "messages": msgs,
        "max_tokens": req.max_tokens,
        "stream": bool(req.stream),
        "chat_template_args": {
            "enable_thinking": _resolve_thinking(req.thinking),
        },
    }
    if req.temperature is not None:
        payload["temperature"] = req.temperature
    if req.top_p is not None:
        payload["top_p"] = req.top_p
    if req.stop_sequences:
        payload["stop"] = req.stop_sequences
    return payload


def _estimate_tokens(text: str) -> int:
    """Cheap char/4 estimate. Backend tokenization isn't exposed via HTTP."""
    return max(1, len(text or "") // 4)


# ─── FastAPI app ──────────────────────────────────────────────────────────

@asynccontextmanager
async def _lifespan(app: FastAPI):
    backend = _state["backend_url"]
    print(f"[mlx-proxy] reverse-proxy → {backend}", flush=True)
    _state["client"] = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=5.0))
    # Probe backend once at startup; warn but don't fail if unreachable.
    try:
        r = await _state["client"].get(f"{backend}/health")
        if r.status_code == 200:
            print(f"[mlx-proxy] backend healthy", flush=True)
        else:
            print(f"[mlx-proxy] backend /health returned {r.status_code}", flush=True)
    except Exception as e:
        print(f"[mlx-proxy] backend not reachable yet: {e}", flush=True)
    yield
    await _state["client"].aclose()
    print("[mlx-proxy] shutting down", flush=True)


app = FastAPI(lifespan=_lifespan)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "backend": _state["backend_url"]}


@app.get("/")
async def root():
    return {
        "message": "mlx_mtp Claude reverse-proxy",
        "status": "running",
        "backend": _state["backend_url"],
        "api_name": _state["api_name"],
    }


@app.post("/v1/messages")
async def create_message(request: MessagesRequest):
    payload = _to_openai_payload(request)
    if os.environ.get("MLX_PROXY_DEBUG"):
        # Dump what came in vs what we forward, so we can compare to a clean baseline.
        sys_text = _extract_system(request.system) or ""
        n_msgs = len(request.messages)
        n_tools = len(request.tools or [])
        first_user = next((_extract_text(m.content)[:80] for m in request.messages
                           if m.role == "user"), "")
        sys_chars = len(sys_text)
        print(f"[mlx-proxy DEBUG] req: msgs={n_msgs} tools={n_tools} sys_chars={sys_chars} "
              f"first_user={first_user!r} thinking={request.thinking and request.thinking.type}",
              flush=True)
        print(f"[mlx-proxy DEBUG] fwd: msgs={len(payload['messages'])} "
              f"max_tokens={payload['max_tokens']} stream={payload['stream']} "
              f"chat_args={payload.get('chat_template_args')} "
              f"temp={payload.get('temperature')} top_p={payload.get('top_p')}",
              flush=True)
    backend = _state["backend_url"]
    client: httpx.AsyncClient = _state["client"]

    if request.stream:
        return StreamingResponse(
            _stream_response(client, backend, payload, request.model),
            media_type="text/event-stream",
        )

    try:
        r = await client.post(f"{backend}/v1/chat/completions", json=payload)
        r.raise_for_status()
        data = r.json()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"backend error: {e}")

    text = data["choices"][0]["message"].get("content", "") or ""
    usage = data.get("usage", {}) or {}
    response_id = "msg_" + str(abs(hash(text)) % 10**8)
    return {
        "id": response_id,
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "model": request.model,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", _estimate_tokens(json.dumps(payload["messages"]))),
            "output_tokens": usage.get("completion_tokens", _estimate_tokens(text)),
        },
    }


@app.post("/v1/messages/count_tokens")
async def count_tokens_endpoint(request: TokenCountRequest):
    # Backend doesn't expose tokenizer over HTTP; estimate from char count.
    sys_text = _extract_system(request.system) or ""
    msgs_text = " ".join(_extract_text(m.content) for m in request.messages)
    return {"input_tokens": _estimate_tokens(sys_text) + _estimate_tokens(msgs_text)}


async def _stream_response(client: httpx.AsyncClient, backend: str,
                           payload: dict, model_label: str):
    """Forward a streaming OpenAI chat-completions response as Claude SSE."""
    response_id = "msg_" + str(abs(hash(json.dumps(payload["messages"]))) % 10**8)

    yield "event: message_start\ndata: " + json.dumps({
        "type": "message_start",
        "message": {
            "id": response_id, "type": "message", "role": "assistant",
            "content": [], "model": model_label,
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    }) + "\n\n"

    yield "event: content_block_start\ndata: " + json.dumps({
        "type": "content_block_start", "index": 0,
        "content_block": {"type": "text", "text": ""},
    }) + "\n\n"

    full_text = ""
    output_tokens = 0
    try:
        async with client.stream("POST", f"{backend}/v1/chat/completions",
                                 json=payload) as r:
            r.raise_for_status()
            async for raw in r.aiter_lines():
                if not raw or not raw.startswith("data: "):
                    continue
                data = raw[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                piece = delta.get("content")
                if not piece:
                    # Backend may also send usage in the final chunk
                    if "usage" in chunk:
                        output_tokens = chunk["usage"].get("completion_tokens", output_tokens)
                    continue
                full_text += piece
                yield "event: content_block_delta\ndata: " + json.dumps({
                    "type": "content_block_delta", "index": 0,
                    "delta": {"type": "text_delta", "text": piece},
                }) + "\n\n"
    except httpx.HTTPError as e:
        yield "event: error\ndata: " + json.dumps(
            {"type": "error", "error": {"type": "api_error", "message": str(e)}}
        ) + "\n\n"
        return

    if not output_tokens:
        output_tokens = _estimate_tokens(full_text)

    yield "event: content_block_stop\ndata: " + json.dumps({
        "type": "content_block_stop", "index": 0,
    }) + "\n\n"
    yield "event: message_delta\ndata: " + json.dumps({
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    }) + "\n\n"
    yield "event: message_stop\ndata: " + json.dumps({"type": "message_stop"}) + "\n\n"


def main(*, backend_url: str, host: str = "127.0.0.1", port: int = 8888,
         api_name: str = "claude-4-sonnet-20250514") -> None:
    """Run the reverse proxy. Blocks until shutdown."""
    _state["backend_url"] = backend_url.rstrip("/")
    _state["api_name"] = api_name
    print(f"[mlx-proxy] starting on http://{host}:{port}  →  {backend_url}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
