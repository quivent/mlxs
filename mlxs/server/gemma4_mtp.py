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
    load_assistant,
    speculative_generate_greedy,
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

        self.kv_cache = None
        self.cached_tokens = []

        # Warm the assistant loop and the target verification block shape.
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "Reply with: ready"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_ids = mx.array([self.tokenizer.encode(prompt)])
        tokens, stats, self.kv_cache, self.cached_tokens = speculative_generate_greedy(
            self.model,
            self.assistant,
            input_ids,
            max_tokens=16,
            num_draft_tokens=self.draft_tokens,
            eos_token_ids=self.eos_token_ids,
            cache=self.kv_cache,
            cached_prompt=self.cached_tokens,
        )
        print(
            f"Ready: {mx.get_active_memory() / 1024**3:.2f} GiB active, "
            f"draft horizon {self.draft_tokens}, persistent KV prefix caching enabled",
            flush=True,
        )

    def generate(
        self,
        messages,
        max_tokens: int,
        enable_thinking: bool = False,
        tools: list | None = None,
        json_mode: bool = False,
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
            tokens, stats, self.kv_cache, self.cached_tokens = speculative_generate_greedy(
                self.model,
                self.assistant,
                input_ids,
                max_tokens=max_tokens,
                num_draft_tokens=self.draft_tokens,
                eos_token_ids=self.eos_token_ids,
                cache=self.kv_cache,
                cached_prompt=self.cached_tokens,
            )
        visible = tokens[:-1] if tokens and tokens[-1] in self.eos_token_ids else tokens
        text = self.tokenizer.decode(visible)
        if json_mode:
            text = "{" + text
        acceptance = (
            stats["accepted"] / stats["drafted"] if stats["drafted"] else 0.0
        )
        return text, tokens, input_ids.shape[1], stats, acceptance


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
                return self._json(
                    200,
                    {
                        "entries": 1 if cached_count > 0 else 0,
                        "max_entries": 1,
                        "total_cached_tokens": cached_count,
                        "estimated_memory_bytes": int(mx.get_active_memory() * 0.15),
                        "prompt_cache": True,
                        "model": runtime.model_name,
                        "active_memory_bytes": mx.get_active_memory(),
                        "note": f"gemma4_mtp persistent KV prefix cache ({cached_count} tokens cached)",
                    },
                )
            return self._json(404, {"error": {"message": "Not found"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": {"message": "Not found"}})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                messages = body["messages"]
                max_tokens = int(
                    body.get("max_completion_tokens", body.get("max_tokens", 512))
                )
                max_tokens = max(1, min(max_tokens, 4096))
                template_kwargs = body.get("chat_template_kwargs") or {}
                enable_thinking = bool(
                    template_kwargs.get(
                        "enable_thinking",
                        body.get("enable_thinking", runtime.default_thinking),
                    )
                )
                tools = body.get("tools") or None
                if body.get("tool_choice") == "none":
                    tools = None
                response_format = body.get("response_format") or {}
                json_mode = (
                    isinstance(response_format, dict)
                    and response_format.get("type") == "json_object"
                )
                if json_mode:
                    # A thought channel in front of the object defeats the
                    # prefill, and no JSON consumer wants the scratchpad.
                    enable_thinking = False
                started = time.perf_counter()
                text, tokens, prompt_tokens, stats, acceptance = runtime.generate(
                    messages,
                    max_tokens,
                    enable_thinking=enable_thinking,
                    tools=tools,
                    json_mode=json_mode,
                )
                elapsed = time.perf_counter() - started
                text, reasoning = split_thinking(text)
                text, tool_calls = split_tool_calls(text)
                if json_mode:
                    extracted = extract_json_object(text)
                    if extracted is not None:
                        text = extracted
            except Exception as exc:
                return self._json(
                    400,
                    {"error": {"message": f"{type(exc).__name__}: {exc}"}},
                )

            completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            finish_reason = (
                "stop"
                if tokens and tokens[-1] in runtime.eos_token_ids
                else "length"
            )
            message = {"role": "assistant", "content": text}
            if reasoning:
                message["reasoning_content"] = reasoning
            if tool_calls:
                # A client dispatching tool_calls keys off finish_reason, not
                # off the presence of the array, so the two must agree.
                message["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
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
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(tokens),
                    "total_tokens": prompt_tokens + len(tokens),
                },
                "thinking": enable_thinking,
                "mtp": {
                    "draft_tokens": runtime.draft_tokens,
                    "acceptance": acceptance,
                    "decode_tokens_per_second": (
                        len(tokens) / stats["decode_seconds"]
                        if stats["decode_seconds"]
                        else 0.0
                    ),
                    "request_seconds": elapsed,
                    "target_calls": stats["target_calls"],
                },
            }

            # Some clients require SSE when they send stream=true. Generation
            # is complete before this response, but the wire format remains
            # compatible and the resident model is unchanged.
            if body.get("stream", False):
                delta = {"role": "assistant", "content": text}
                if tool_calls:
                    delta["tool_calls"] = [
                        {**call, "index": i} for i, call in enumerate(tool_calls)
                    ]
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": response["created"],
                    "model": runtime.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
                payload = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                return self._write(200, "text/event-stream", payload)

            return self._json(200, response)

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
