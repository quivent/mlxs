"""Persistent OpenAI-compatible server for text-only Gemma 4 MTP decoding."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from mlxs.speculative.gemma4_assistant import (
    GenerationAborted,
    load_assistant,
    speculative_generate_greedy,
)
from mlxs.speculative.prefix_cache import (
    PrefixState,
    make_prefix_cache,
    snapshot_enabled,
)


def resolve_model_dir(path_or_repo: str) -> str:
    """Return a local directory for `path_or_repo`.

    Accepts an existing local path (returned as-is, ~ expanded) or an HF repo
    id such as `mlx-community/gemma-4-12B-it-qat-OptiQ-4bit`, which is
    resolved to its snapshot directory in the HF cache — downloading first if
    it isn't cached yet. Both the target and the assistant loaders need a real
    directory (`config.json` is opened directly), so the CLI can pass repo ids
    and this function does the translation.
    """
    local = Path(os.path.expanduser(path_or_repo))
    if local.exists():
        return str(local)
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(path_or_repo, local_files_only=True)
    except Exception:
        print(f"Downloading {path_or_repo} ...", flush=True)
        return snapshot_download(path_or_repo)

# Gemma 4 emits its reasoning inside a "thought" channel. mlx_lm's tokenizer
# wrapper defaults enable_thinking=True whenever the model has thinking tokens,
# so the caller has to say "off" explicitly or the chat template never renders
# the empty-thought suffix and the model reasons into the visible answer.
THOUGHT_OPEN = "<|channel>thought"
THOUGHT_CLOSE = "<channel|>"


def split_thinking(text: str) -> tuple[str, str | None]:
    """Return (content, reasoning) with any thought channel removed from content.

    An unterminated channel (max_tokens hit mid-thought) is treated as reasoning
    with no visible content, so a truncated reply never leaks scratchpad.
    """
    if THOUGHT_OPEN not in text:
        return text, None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    rest = text
    while THOUGHT_OPEN in rest:
        before, _, after = rest.partition(THOUGHT_OPEN)
        content_parts.append(before)
        thought, closed, rest = after.partition(THOUGHT_CLOSE)
        reasoning_parts.append(thought.strip("\n"))
        if not closed:
            rest = ""
    content_parts.append(rest)
    content = "".join(content_parts).lstrip("\n")
    reasoning = "\n".join(part for part in reasoning_parts if part) or None
    return content, reasoning


# Gemma 4 renders a requested call as <|tool_call>call:name{k:v,...}<tool_call|>
# and then emits <|tool_response> (token 50, an eos id), so generation stops on
# its own at the point the caller is expected to run the tool. Argument values
# use the template's own syntax, not JSON: strings are wrapped in <|"|>, keys
# are bare, and numbers/booleans/null are literal.
TOOL_CALL_OPEN = "<|tool_call>"
TOOL_CALL_CLOSE = "<tool_call|>"
TOOL_STRING_QUOTE = '<|"|>'


def _parse_tool_value(text: str, i: int) -> tuple[object, int]:
    """Parse one template-syntax argument value; return (value, next index)."""
    if text.startswith(TOOL_STRING_QUOTE, i):
        start = i + len(TOOL_STRING_QUOTE)
        end = text.find(TOOL_STRING_QUOTE, start)
        if end == -1:
            return text[start:], len(text)
        return text[start:end], end + len(TOOL_STRING_QUOTE)
    if text.startswith("{", i):
        return _parse_tool_object(text, i)
    if text.startswith("[", i):
        items: list[object] = []
        i += 1
        while i < len(text) and not text.startswith("]", i):
            value, i = _parse_tool_value(text, i)
            items.append(value)
            if text.startswith(",", i):
                i += 1
        return items, i + 1
    for literal, value in (("true", True), ("false", False), ("null", None)):
        if text.startswith(literal, i):
            return value, i + len(literal)
    end = i
    while end < len(text) and text[end] not in ",}]":
        end += 1
    raw = text[i:end].strip()
    for cast in (int, float):
        try:
            return cast(raw), end
        except ValueError:
            continue
    return raw, end


def _parse_tool_object(text: str, i: int) -> tuple[dict, int]:
    """Parse a {bare_key:value,...} block; return (mapping, next index)."""
    out: dict[str, object] = {}
    i += 1  # past '{'
    while i < len(text) and not text.startswith("}", i):
        key_end = text.find(":", i)
        if key_end == -1:
            break
        key = text[i:key_end].strip()
        if key.startswith(TOOL_STRING_QUOTE):
            key, _ = _parse_tool_value(text, i)
            key_end = text.find(":", text.find(TOOL_STRING_QUOTE, i + len(TOOL_STRING_QUOTE)))
        value, i = _parse_tool_value(text, key_end + 1)
        out[str(key)] = value
        if text.startswith(",", i):
            i += 1
    return out, i + 1


def split_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Return (content, tool_calls) with every call block removed from content.

    Emitted in OpenAI shape: arguments is a JSON *string*, because that is what
    every OpenAI client parses. The inbound direction is the opposite — see
    normalize_tool_arguments.
    """
    if TOOL_CALL_OPEN not in text:
        return text, []
    content_parts: list[str] = []
    calls: list[dict] = []
    rest = text
    while TOOL_CALL_OPEN in rest:
        before, _, after = rest.partition(TOOL_CALL_OPEN)
        content_parts.append(before)
        block, closed, rest = after.partition(TOOL_CALL_CLOSE)
        if not closed:
            rest = ""
        block = block.strip()
        if not block.startswith("call:"):
            continue
        name_end = block.find("{")
        if name_end == -1:
            name, arguments = block[len("call:"):].strip(), {}
        else:
            name = block[len("call:"):name_end].strip()
            arguments, _ = _parse_tool_object(block, name_end)
        if not name:
            continue
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:16]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        )
    content_parts.append(rest)
    return "".join(content_parts).strip(), calls


def extract_json_object(text: str) -> str | None:
    """Return the first balanced top-level JSON object in `text`, or None.

    The generation may still carry a fence or a stray sentence around the
    object. Consumers that decode with strict settings need the object alone,
    so scan for balanced braces while respecting strings and escapes.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    json.loads(candidate)
                except json.JSONDecodeError:
                    return None
                return candidate
    return None


def normalize_tool_arguments(messages: list[dict]) -> list[dict]:
    """Deserialize assistant tool_call arguments before templating.

    OpenAI clients send function.arguments as a JSON string; the Gemma 4 chat
    template raises outright on a string and demands a mapping. Without this,
    every second turn of a tool loop is a 400.
    """
    normalized: list[dict] = []
    for message in messages:
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        if not calls:
            normalized.append(message)
            continue
        copy = dict(message)
        fixed = []
        for call in calls:
            function = dict(call.get("function") or {})
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError:
                    function["arguments"] = {}
            fixed.append({**call, "function": function})
        copy["tool_calls"] = fixed
        normalized.append(copy)
    return normalized


class DeltaRouter:
    """Route streamed text into content / reasoning / tool-call deltas.

    The non-streaming path splits the finished text with ``split_thinking`` and
    ``split_tool_calls``; this is the same grammar applied incrementally.
    Text is held back while it could still be the beginning of a tag
    (``<|channel>`` alone is not ``<|channel>thought``), so a client never sees
    half a marker, and a tool-call block is emitted whole once it closes —
    the only unit a dispatching client can act on. Content is ``lstrip("\n")``-ed
    once at its start, exactly like ``split_thinking`` does for the buffered
    reply, so the two paths agree byte for byte on the visible answer.
    """

    TAGS = {
        "content": (THOUGHT_OPEN, TOOL_CALL_OPEN),
        "thought": (THOUGHT_CLOSE,),
        "tool": (TOOL_CALL_CLOSE,),
    }

    def __init__(self):
        self.state = "content"
        self.buffer = ""
        self.tool_buffer = ""
        self.content_started = False
        self.reasoning_started = False

    def _emit(self, events, text: str) -> None:
        if not text:
            return
        if self.state == "content":
            if not self.content_started:
                text = text.lstrip("\n")
                if not text:
                    return
                self.content_started = True
            events.append(("content", text))
        elif self.state == "thought":
            if not self.reasoning_started:
                text = text.lstrip("\n")
                if not text:
                    return
                self.reasoning_started = True
            events.append(("reasoning", text))
        else:
            self.tool_buffer += text

    def _close_tool(self, events) -> None:
        _, calls = split_tool_calls(TOOL_CALL_OPEN + self.tool_buffer + TOOL_CALL_CLOSE)
        for call in calls:
            events.append(("tool_call", call))
        self.tool_buffer = ""

    def feed(self, text: str) -> list:
        events: list = []
        self.buffer += text
        while True:
            tags = self.TAGS[self.state]
            found = None
            for tag in tags:
                idx = self.buffer.find(tag)
                if idx != -1 and (found is None or idx < found[0]):
                    found = (idx, tag)
            if found is None:
                hold = 0
                for tag in tags:
                    for n in range(min(len(tag) - 1, len(self.buffer)), 0, -1):
                        if tag.startswith(self.buffer[-n:]):
                            hold = max(hold, n)
                            break
                cut = len(self.buffer) - hold
                self._emit(events, self.buffer[:cut])
                self.buffer = self.buffer[cut:]
                return events
            idx, tag = found
            self._emit(events, self.buffer[:idx])
            self.buffer = self.buffer[idx + len(tag):]
            if self.state == "content":
                self.state = "thought" if tag == THOUGHT_OPEN else "tool"
                self.reasoning_started = False
            elif self.state == "thought":
                self.state = "content"
            else:
                self._close_tool(events)
                self.state = "content"

    def finish(self) -> list:
        events: list = []
        self._emit(events, self.buffer)
        self.buffer = ""
        if self.state == "tool":
            self._close_tool(events)
        self.state = "content"
        return events


class Runtime:
    def __init__(
        self,
        model_path: str,
        assistant_path: str,
        draft_tokens: int,
        default_thinking: bool = False,
    ):
        model_path = resolve_model_dir(model_path)
        assistant_path = resolve_model_dir(assistant_path)
        self.model_path = model_path
        self.model_name = "gemma-4-12b-it-mtp"
        self.draft_tokens = draft_tokens
        self.default_thinking = default_thinking
        self.lock = threading.Lock()

        print(f"Loading text target: {model_path}", flush=True)
        from mlx_lm import utils as lm_utils

        self.model, _ = lm_utils.load_model(
            Path(model_path), strict=False, model_config={"model_type": "gemma4"}
        )
        self.tokenizer = lm_utils.load_tokenizer(Path(model_path))
        print(f"Loading assistant: {assistant_path}", flush=True)
        self.assistant = load_assistant(assistant_path)

        with open(f"{model_path}/config.json") as config_file:
            eos = json.load(config_file).get("eos_token_id", [])
        self.eos_token_ids = [eos] if isinstance(eos, int) else eos

        # Live KV prefix + divergence snapshot (see prefix_cache.py). Prefill
        # runs in chunks of `prefill_chunk` tokens: bounds the transient
        # sliding buffers (window + chunk per layer) on the 16 GB box and is
        # the cadence of the streaming heartbeat.
        self.prefix = PrefixState(
            make_cache=lambda: make_prefix_cache(self.model),
            snapshots=snapshot_enabled(),
        )
        self.prefill_chunk = max(64, int(os.environ.get("MLXS_PREFILL_CHUNK", "1024") or 1024))

        # Warm the assistant loop and the target verification block shape.
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "Reply with: ready"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_ids = mx.array([self.tokenizer.encode(prompt)])
        speculative_generate_greedy(
            self.model,
            self.assistant,
            input_ids,
            max_tokens=16,
            num_draft_tokens=self.draft_tokens,
            eos_token_ids=self.eos_token_ids,
            prefix=self.prefix,
            prefill_chunk=self.prefill_chunk,
        )
        print(
            f"Ready: {mx.get_active_memory() / 1024**3:.2f} GiB active, "
            f"draft horizon {self.draft_tokens}, exact KV prefix reuse "
            f"(snapshots {'on' if self.prefix.snapshots else 'off'}), streaming on",
            flush=True,
        )

    @property
    def cached_tokens(self) -> list:
        return self.prefix.tokens

    def generate(
        self,
        messages,
        max_tokens: int,
        enable_thinking: bool = False,
        tools: list | None = None,
        json_mode: bool = False,
        on_token=None,
        on_progress=None,
    ):
        template_kwargs = {"tools": tools} if tools else {}
        prompt = self.tokenizer.apply_chat_template(
            normalize_tool_arguments(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            **template_kwargs,
        )
        if json_mode:
            # response_format=json_object with no constrained decoder: prefill
            # the model's own turn with the opening brace so continuing the
            # object is the only coherent path. Asking in the prompt alone is
            # what produced prose here, and a strict consumer then rejects it.
            prompt = prompt + "{"
        input_ids = mx.array([self.tokenizer.encode(prompt)])
        with self.lock:
            tokens, stats, _, _ = speculative_generate_greedy(
                self.model,
                self.assistant,
                input_ids,
                max_tokens=max_tokens,
                num_draft_tokens=self.draft_tokens,
                eos_token_ids=self.eos_token_ids,
                prefix=self.prefix,
                on_token=on_token,
                on_progress=on_progress,
                prefill_chunk=self.prefill_chunk,
            )
        visible = tokens[:-1] if tokens and tokens[-1] in self.eos_token_ids else tokens
        text = self.tokenizer.decode(visible)
        if json_mode:
            text = "{" + text
        acceptance = (
            stats["accepted"] / stats["drafted"] if stats["drafted"] else 0.0
        )
        return text, tokens, input_ids.shape[1], stats, acceptance


def parse_chat_request(body: dict, default_thinking: bool) -> dict:
    """Normalize one /v1/chat/completions body into the fields the runtime needs."""
    messages = body["messages"]
    max_tokens = int(body.get("max_completion_tokens", body.get("max_tokens", 512)))
    max_tokens = max(1, min(max_tokens, 4096))
    template_kwargs = body.get("chat_template_kwargs") or {}
    enable_thinking = bool(
        template_kwargs.get("enable_thinking", body.get("enable_thinking", default_thinking))
    )
    tools = body.get("tools") or None
    if body.get("tool_choice") == "none":
        tools = None
    response_format = body.get("response_format") or {}
    json_mode = isinstance(response_format, dict) and response_format.get("type") == "json_object"
    if json_mode:
        # A thought channel in front of the object defeats the prefill, and no
        # JSON consumer wants the scratchpad.
        enable_thinking = False
    stream_options = body.get("stream_options") or {}
    return {
        "messages": messages,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
        "tools": tools,
        "json_mode": json_mode,
        "stream": bool(body.get("stream", False)),
        "include_usage": bool(
            isinstance(stream_options, dict) and stream_options.get("include_usage")
        ),
    }


def finish_reason_for(tokens: list, eos_token_ids, tool_calls: list) -> str:
    if tool_calls:
        return "tool_calls"
    return "stop" if tokens and tokens[-1] in eos_token_ids else "length"


def usage_block(prompt_tokens: int, completion_tokens: int, stats: dict) -> dict:
    """OpenAI usage plus `prompt_tokens_details.cached_tokens`, the standard
    field for KV reuse, so a client can measure how much of the prompt was
    served from the prefix cache instead of re-prefilled."""
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": int(stats.get("prefix_cached_tokens", 0)),
        },
        # Same number where `mlxs chat` already looks for it (cache: X/Y hit).
        "prompt_tokens_cached": int(stats.get("prefix_cached_tokens", 0)),
    }


def mtp_block(draft_tokens: int, tokens: list, stats: dict, acceptance: float, elapsed: float, ttft=None) -> dict:
    block = {
        "draft_tokens": draft_tokens,
        "acceptance": acceptance,
        "decode_tokens_per_second": (
            len(tokens) / stats["decode_seconds"] if stats.get("decode_seconds") else 0.0
        ),
        "request_seconds": elapsed,
        "target_calls": stats.get("target_calls", 0),
        "prefix_cached_tokens": int(stats.get("prefix_cached_tokens", 0)),
        "prefix_reuse": stats.get("prefix_reuse", "fresh"),
        "prefill_tokens": int(stats.get("prefill_tokens", 0)),
        "prefill_seconds": stats.get("prefill_seconds", 0.0),
        "snapshot_tokens": int(stats.get("snapshot_tokens", 0)),
    }
    if stats.get("prefix_reuse_error"):
        block["prefix_reuse_error"] = stats["prefix_reuse_error"]
    if ttft is not None:
        block["time_to_first_token_seconds"] = ttft
    return block


def make_handler(runtime: Runtime):
    class Handler(BaseHTTPRequestHandler):
        server_version = "mlxs-gemma4-mtp/0.1"

        def log_message(self, fmt, *args):
            print(f"{self.address_string()} - {fmt % args}", flush=True)

        def _write(self, status: int, content_type: str, payload: bytes) -> None:
            """Send one complete response, tolerating a vanished client.

            Generation is blocking, so a client that times out mid-request is
            already gone by the time the first header is written. That is the
            client's business, not a server fault: log one line and drop the
            connection instead of raising a traceback out of the handler.
            """
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                self.log_message(
                    '"%s" %s - client disconnected before response',
                    self.path,
                    status,
                )
                self.close_connection = True

        def _json(self, status: int, body: dict):
            self._write(status, "application/json", json.dumps(body).encode())

        def do_GET(self):
            if self.path == "/health":
                return self._json(
                    200,
                    {
                        "status": "ok",
                        "model": runtime.model_name,
                        "draft_tokens": runtime.draft_tokens,
                        "active_memory_gib": round(
                            mx.get_active_memory() / 1024**3, 3
                        ),
                    },
                )
            if self.path == "/v1/models":
                return self._json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": runtime.model_name,
                                "object": "model",
                                "owned_by": "local",
                            }
                        ],
                    },
                )
            if self.path == "/v1/cache/status":
                cached_count = len(runtime.cached_tokens) if runtime.cached_tokens else 0
                snapshot = runtime.prefix.snapshot
                snapshot_tokens = snapshot.position if snapshot else 0
                return self._json(
                    200,
                    {
                        "entries": (1 if cached_count > 0 else 0) + (1 if snapshot_tokens else 0),
                        "max_entries": 2,
                        "total_cached_tokens": cached_count,
                        "snapshot_tokens": snapshot_tokens,
                        "estimated_memory_bytes": int(
                            sum(c.nbytes for c in runtime.prefix.cache)
                            + (sum(c.nbytes for c in snapshot.cache) if snapshot else 0)
                        ),
                        "prompt_cache": True,
                        "model": runtime.model_name,
                        "active_memory_bytes": mx.get_active_memory(),
                        "note": (
                            f"gemma4_mtp exact KV prefix reuse: live {cached_count} tokens, "
                            f"divergence snapshot {snapshot_tokens} tokens"
                        ),
                    },
                )
            return self._json(404, {"error": {"message": "Not found"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": {"message": "Not found"}})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                request = parse_chat_request(body, runtime.default_thinking)
            except Exception as exc:
                return self._json(
                    400, {"error": {"message": f"{type(exc).__name__}: {exc}"}}
                )
            if request["stream"]:
                return self._stream(request)

            try:
                started = time.perf_counter()
                text, tokens, prompt_tokens, stats, acceptance = runtime.generate(
                    request["messages"],
                    request["max_tokens"],
                    enable_thinking=request["enable_thinking"],
                    tools=request["tools"],
                    json_mode=request["json_mode"],
                )
                elapsed = time.perf_counter() - started
                text, reasoning = split_thinking(text)
                text, tool_calls = split_tool_calls(text)
                if request["json_mode"]:
                    extracted = extract_json_object(text)
                    if extracted is not None:
                        text = extracted
            except Exception as exc:
                return self._json(
                    400,
                    {"error": {"message": f"{type(exc).__name__}: {exc}"}},
                )

            completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            finish_reason = finish_reason_for(tokens, runtime.eos_token_ids, tool_calls)
            message = {"role": "assistant", "content": text}
            if reasoning:
                message["reasoning_content"] = reasoning
            if tool_calls:
                # A client dispatching tool_calls keys off finish_reason, not
                # off the presence of the array, so the two must agree.
                message["tool_calls"] = tool_calls
            response = {
                "id": completion_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": runtime.model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": usage_block(prompt_tokens, len(tokens), stats),
                "thinking": request["enable_thinking"],
                "mtp": mtp_block(runtime.draft_tokens, tokens, stats, acceptance, elapsed),
            }
            return self._json(200, response)

        def _stream(self, request: dict):
            """Real SSE: one chunk per committed token batch, as it is produced.

            Until 2026-08-19 `stream=true` generated the whole reply and then
            sent it as one chunk, so a client saw nothing for the full prefill
            plus decode (82.7 s measured for a 3-token answer behind a 7.4k
            prompt). Now the headers go out before generation, a `: prefill
            done/total` comment heartbeat follows every prefill chunk (SSE
            comments are ignored by clients but keep the connection visibly
            alive), and every accepted-draft batch from the MTP loop becomes a
            content / reasoning_content / tool_calls delta. The final chunk
            carries finish_reason and usage; `stream_options.include_usage`
            also gets the OpenAI-shaped trailing usage-only chunk.
            """
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            started = time.perf_counter()
            gone = False

            def write(raw: bytes) -> None:
                nonlocal gone
                if gone:
                    raise GenerationAborted()
                try:
                    self.wfile.write(raw)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    gone = True
                    self.close_connection = True
                    raise GenerationAborted()

            def chunk(delta: dict, finish_reason=None, usage=None, extra=None) -> None:
                payload = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": runtime.model_name,
                    "choices": [
                        {"index": 0, "delta": delta, "finish_reason": finish_reason}
                    ],
                }
                if usage is not None:
                    payload["usage"] = usage
                if extra:
                    payload.update(extra)
                write(f"data: {json.dumps(payload)}\n\n".encode())

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
                return

            router = DeltaRouter()
            detok = runtime.tokenizer.detokenizer
            detok.reset()
            eos = set(runtime.eos_token_ids)
            json_mode = request["json_mode"]
            json_parts: list[str] = []
            tool_index = 0
            first_token_at = None
            role_sent = False

            def emit_events(events) -> None:
                nonlocal tool_index, role_sent
                for kind, value in events:
                    delta: dict = {}
                    if not role_sent:
                        delta["role"] = "assistant"
                        role_sent = True
                    if kind == "content":
                        if json_mode:
                            json_parts.append(value)
                            continue
                        delta["content"] = value
                    elif kind == "reasoning":
                        delta["reasoning_content"] = value
                    else:
                        delta["tool_calls"] = [{**value, "index": tool_index}]
                        tool_index += 1
                    chunk(delta)

            def on_progress(done: int, total: int) -> None:
                write(f": prefill {done}/{total}\n\n".encode())

            def on_token(batch: list[int]) -> None:
                nonlocal first_token_at
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                text = ""
                for token in batch:
                    if token in eos:
                        continue
                    detok.add_token(token)
                    text += detok.last_segment
                if text:
                    emit_events(router.feed(text))

            try:
                if json_mode:
                    # The "{" prefill is part of the answer; in stream mode it
                    # is buffered with the rest until the object closes.
                    json_parts.append("{")
                text, tokens, prompt_tokens, stats, acceptance = runtime.generate(
                    request["messages"],
                    request["max_tokens"],
                    enable_thinking=request["enable_thinking"],
                    tools=request["tools"],
                    json_mode=json_mode,
                    on_token=on_token,
                    on_progress=on_progress,
                )
                detok.finalize()
                tail = detok.last_segment
                events = (router.feed(tail) if tail else []) + router.finish()
                emit_events(events)
            except GenerationAborted:
                self.log_message(
                    '"%s" stream - client disconnected during generation', self.path
                )
                return
            except Exception as exc:
                try:
                    write(
                        f"data: {json.dumps({'error': {'message': f'{type(exc).__name__}: {exc}'}})}\n\n".encode()
                    )
                    write(b"data: [DONE]\n\n")
                except GenerationAborted:
                    pass
                return

            elapsed = time.perf_counter() - started
            try:
                visible, tool_calls = split_tool_calls(split_thinking(text)[0])
                finish_reason = finish_reason_for(tokens, runtime.eos_token_ids, tool_calls)
                final_delta: dict = {}
                if json_mode:
                    joined = "".join(json_parts)
                    extracted = extract_json_object(joined)
                    final_delta["content"] = extracted if extracted is not None else joined
                    if not role_sent:
                        final_delta["role"] = "assistant"
                usage = usage_block(prompt_tokens, len(tokens), stats)
                extra = {
                    "thinking": request["enable_thinking"],
                    "mtp": mtp_block(
                        runtime.draft_tokens,
                        tokens,
                        stats,
                        acceptance,
                        elapsed,
                        ttft=(first_token_at - started) if first_token_at else None,
                    ),
                }
                chunk(final_delta, finish_reason=finish_reason, usage=usage, extra=extra)
                if request["include_usage"]:
                    payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": runtime.model_name,
                        "choices": [],
                        "usage": usage,
                    }
                    write(f"data: {json.dumps(payload)}\n\n".encode())
                write(b"data: [DONE]\n\n")
            except GenerationAborted:
                return

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--assistant", required=True)
    parser.add_argument("--draft-tokens", type=int, default=4)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--cache-mib", type=int, default=128)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="enable Gemma 4 thinking by default (per-request "
        "chat_template_kwargs.enable_thinking still overrides)",
    )
    args = parser.parse_args()

    mx.set_cache_limit(args.cache_mib * 1024**2)
    runtime = Runtime(
        args.model, args.assistant, args.draft_tokens, default_thinking=args.thinking
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"Listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
