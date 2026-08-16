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
        self.model, self.tokenizer = load(
            model_path, model_config={"model_type": "gemma4"}
        )
        print(f"Loading assistant: {assistant_path}", flush=True)
        self.assistant = load_assistant(assistant_path)

        with open(f"{model_path}/config.json") as config_file:
            eos = json.load(config_file).get("eos_token_id", [])
        self.eos_token_ids = [eos] if isinstance(eos, int) else eos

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
        )
        print(
            f"Ready: {mx.get_active_memory() / 1024**3:.2f} GiB active, "
            f"draft horizon {self.draft_tokens}",
            flush=True,
        )

    def generate(self, messages, max_tokens: int, enable_thinking: bool = False):
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        input_ids = mx.array([self.tokenizer.encode(prompt)])
        with self.lock:
            tokens, stats = speculative_generate_greedy(
                self.model,
                self.assistant,
                input_ids,
                max_tokens=max_tokens,
                num_draft_tokens=self.draft_tokens,
                eos_token_ids=self.eos_token_ids,
            )
        visible = tokens[:-1] if tokens and tokens[-1] in self.eos_token_ids else tokens
        text = self.tokenizer.decode(visible)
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
                # `mlx cache status` and `mlx memory kv` probe this on every
                # server. This one re-encodes each prompt and keeps no KV
                # across requests, so the honest report is an empty cache —
                # not an unreachable endpoint, which reads as a dead server.
                return self._json(
                    200,
                    {
                        "entries": 0,
                        "max_entries": 0,
                        "total_cached_tokens": 0,
                        "estimated_memory_bytes": 0,
                        "prompt_cache": False,
                        "model": runtime.model_name,
                        "active_memory_bytes": mx.get_active_memory(),
                        "note": "gemma4_mtp holds no reusable prompt cache",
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
                started = time.perf_counter()
                text, tokens, prompt_tokens, stats, acceptance = runtime.generate(
                    messages, max_tokens, enable_thinking=enable_thinking
                )
                elapsed = time.perf_counter() - started
                text, reasoning = split_thinking(text)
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
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": response["created"],
                    "model": runtime.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": text},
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
