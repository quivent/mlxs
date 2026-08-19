"""Streaming and usage on the Gemma 4 MTP server, without a model.

A fake runtime stands in for the MLX one: it replays scripted token batches
through the same ``on_progress`` / ``on_token`` callbacks the real
``speculative_generate_greedy`` fires, and a token→text table stands in for
the detokenizer. The handler under test is the real one, served over a real
socket, so the SSE framing a client sees is what is asserted.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

from mlxs.server import gemma4_mtp as srv
from mlxs.speculative.gemma4_assistant import GenerationAborted


class FakeDetokenizer:
    def __init__(self, table):
        self.table = table
        self.last_segment = ""

    def reset(self):
        self.last_segment = ""

    def add_token(self, token):
        self.last_segment = self.table[token]

    def finalize(self):
        self.last_segment = ""


class FakeTokenizer:
    def __init__(self, table):
        self.detokenizer = FakeDetokenizer(table)
        self.table = table

    def decode(self, tokens):
        return "".join(self.table[t] for t in tokens)


class FakePrefix:
    def __init__(self):
        self.tokens = [1, 2, 3]
        self.snapshot = None
        self.cache = []


class FakeRuntime:
    """Scripted generation: ``script`` is a list of token batches; ``eos`` ends."""

    def __init__(self, table, script, stats=None, prefill=(512, 1024)):
        self.model_name = "fake-mtp"
        self.draft_tokens = 4
        self.default_thinking = False
        self.eos_token_ids = [1]
        self.tokenizer = FakeTokenizer(table)
        self.script = script
        self.prefill = prefill
        self.stats = stats or {
            "prefix_cached_tokens": 300,
            "prefix_reuse": "snapshot",
            "prefill_tokens": 12,
            "prefill_seconds": 0.5,
            "snapshot_tokens": 300,
            "decode_seconds": 0.25,
            "target_calls": 3,
            "drafted": 8,
            "accepted": 5,
        }
        self.prefix = FakePrefix()
        self.cached_tokens = self.prefix.tokens
        self.calls = []

    def generate(self, messages, max_tokens, enable_thinking=False, tools=None,
                 json_mode=False, on_token=None, on_progress=None):
        self.calls.append((messages, max_tokens, enable_thinking, tools, json_mode))
        total = self.prefill[-1]
        for done in self.prefill:
            if on_progress:
                on_progress(done, total)
        tokens = []
        for batch in self.script:
            tokens.extend(batch)
            if on_token:
                on_token(list(batch))
        visible = tokens[:-1] if tokens and tokens[-1] in self.eos_token_ids else tokens
        text = self.tokenizer.decode(visible)
        if json_mode:
            text = "{" + text
        return text, tokens, 312, dict(self.stats), 5 / 8


def serve(runtime):
    server = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(runtime))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def post(server, body, raw=False):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body),
                 headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    payload = response.read()
    conn.close()
    return response, payload


def sse_events(payload: bytes):
    """Return (comments, data chunks) in wire order."""
    comments, chunks = [], []
    for line in payload.decode().split("\n"):
        if line.startswith(":"):
            comments.append(line)
        elif line.startswith("data:"):
            data = line[len("data:"):].strip()
            chunks.append(data if data == "[DONE]" else json.loads(data))
    return comments, chunks


TABLE = {
    1: "<end_of_turn>",
    10: "Hello", 11: ",", 12: " world", 13: "!",
    20: srv.THOUGHT_OPEN.split("thought")[0], 21: "thought", 22: "\n", 23: "hmm",
    24: srv.THOUGHT_CLOSE, 25: "\n",
    30: srv.TOOL_CALL_OPEN, 31: "call:shell{cmd:", 32: '<|"|>', 33: "ls", 34: "}",
    35: srv.TOOL_CALL_CLOSE,
    40: '"a"', 41: ":", 42: " 1", 43: "}",
}


class DeltaRouterTests(unittest.TestCase):
    def route(self, pieces):
        router = srv.DeltaRouter()
        events = []
        for piece in pieces:
            events.extend(router.feed(piece))
        events.extend(router.finish())
        return events

    def test_plain_content_passes_through_as_it_arrives(self):
        self.assertEqual(
            self.route(["Hello", ",", " world"]),
            [("content", "Hello"), ("content", ","), ("content", " world")],
        )

    def test_thought_channel_becomes_reasoning_and_is_held_at_tag_boundaries(self):
        events = self.route(["<|channel>", "thought", "\n", "hmm", "<channel|>", "\n", "Hi"])
        self.assertEqual(events, [("reasoning", "hmm"), ("content", "Hi")])

    def test_partial_tag_is_held_back_then_released_when_it_is_not_a_tag(self):
        router = srv.DeltaRouter()
        self.assertEqual(router.feed("<|channel>"), [])  # could become <|channel>thought
        self.assertEqual(router.feed("x"), [("content", "<|channel>x")])

    def test_tool_call_is_emitted_whole_once_closed(self):
        events = self.route(["Run: ", srv.TOOL_CALL_OPEN, "call:shell{cmd:", '<|"|>', "ls",
                             '<|"|>', "}", srv.TOOL_CALL_CLOSE])
        self.assertEqual(events[0], ("content", "Run: "))
        kind, call = events[1]
        self.assertEqual(kind, "tool_call")
        self.assertEqual(call["function"]["name"], "shell")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"cmd": "ls"})

    def test_unterminated_thought_is_reasoning_not_content(self):
        events = self.route(["<|channel>thought\n", "half a"])
        self.assertEqual(events, [("reasoning", "half a")])

    def test_streamed_content_matches_buffered_split(self):
        text = "<|channel>thought\nplan<channel|>\n\nAnswer <|tool_call>call:f{x:1}<tool_call|>"
        buffered, _ = srv.split_thinking(text)
        buffered, _ = srv.split_tool_calls(buffered)
        streamed = "".join(v for k, v in self.route(list(text)) if k == "content")
        self.assertEqual(streamed.strip(), buffered)


class StreamingHandlerTests(unittest.TestCase):
    def test_non_stream_response_carries_cached_tokens_in_usage(self):
        runtime = FakeRuntime(TABLE, [[10, 11], [12, 13, 1]])
        server = serve(runtime)
        try:
            response, payload = post(server, {"messages": [{"role": "user", "content": "hi"}]})
        finally:
            server.shutdown()
        self.assertEqual(response.status, 200)
        body = json.loads(payload)
        self.assertEqual(body["choices"][0]["message"]["content"], "Hello, world!")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"]["prompt_tokens_details"]["cached_tokens"], 300)
        self.assertEqual(body["mtp"]["prefix_cached_tokens"], 300)
        self.assertEqual(body["mtp"]["prefix_reuse"], "snapshot")
        self.assertEqual(body["mtp"]["prefill_tokens"], 12)

    def test_stream_emits_heartbeat_then_one_chunk_per_batch_then_usage(self):
        runtime = FakeRuntime(TABLE, [[10, 11], [12, 13, 1]])
        server = serve(runtime)
        try:
            response, payload = post(
                server,
                {"messages": [{"role": "user", "content": "hi"}], "stream": True,
                 "stream_options": {"include_usage": True}},
            )
        finally:
            server.shutdown()
        self.assertEqual(response.status, 200)
        self.assertIn("text/event-stream", response.getheader("Content-Type"))
        comments, chunks = sse_events(payload)
        self.assertEqual(comments, [": prefill 512/1024", ": prefill 1024/1024"])
        contents = [c["choices"][0]["delta"].get("content") for c in chunks if c != "[DONE]" and c["choices"]]
        self.assertEqual(contents[:2], ["Hello,", " world!"])  # one delta per committed batch
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        final = [c for c in chunks if c != "[DONE]" and c["choices"] and c["choices"][0]["finish_reason"]][0]
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assertEqual(final["usage"]["prompt_tokens"], 312)
        self.assertEqual(final["usage"]["completion_tokens"], 5)
        self.assertEqual(final["usage"]["prompt_tokens_details"]["cached_tokens"], 300)
        self.assertIn("time_to_first_token_seconds", final["mtp"])
        usage_only = [c for c in chunks if c != "[DONE]" and not c["choices"]]
        self.assertEqual(len(usage_only), 1)
        self.assertEqual(usage_only[0]["usage"]["prompt_tokens_details"]["cached_tokens"], 300)
        self.assertEqual(chunks[-1], "[DONE]")

    def test_stream_routes_thought_and_tool_call_deltas(self):
        script = [[20, 21, 22], [23, 24, 25], [10], [30, 31, 32], [33, 32, 34, 35, 1]]
        runtime = FakeRuntime(TABLE, script)
        server = serve(runtime)
        try:
            _, payload = post(server, {"messages": [{"role": "user", "content": "hi"}],
                                       "stream": True, "chat_template_kwargs": {"enable_thinking": True}})
        finally:
            server.shutdown()
        _, chunks = sse_events(payload)
        deltas = [c["choices"][0]["delta"] for c in chunks if c != "[DONE]" and c["choices"]]
        reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
        content = "".join(d.get("content", "") for d in deltas)
        calls = [tc for d in deltas for tc in d.get("tool_calls", [])]
        self.assertEqual(reasoning, "hmm")
        self.assertEqual(content, "Hello")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["index"], 0)
        self.assertEqual(calls[0]["function"]["name"], "shell")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"cmd": "ls"})
        final = [c for c in chunks if c != "[DONE]" and c["choices"] and c["choices"][0]["finish_reason"]][0]
        self.assertEqual(final["choices"][0]["finish_reason"], "tool_calls")

    def test_stream_json_mode_buffers_and_emits_the_object_once(self):
        runtime = FakeRuntime(TABLE, [[40, 41], [42, 43, 1]])
        server = serve(runtime)
        try:
            _, payload = post(server, {"messages": [{"role": "user", "content": "hi"}],
                                       "stream": True, "response_format": {"type": "json_object"}})
        finally:
            server.shutdown()
        _, chunks = sse_events(payload)
        contents = [c["choices"][0]["delta"].get("content") for c in chunks if c != "[DONE]" and c["choices"]]
        contents = [c for c in contents if c]
        self.assertEqual(contents, ['{"a": 1}'])
        self.assertTrue(runtime.calls[0][4])  # json_mode reached the runtime

    def test_stream_error_is_a_chunk_not_a_dropped_connection(self):
        runtime = FakeRuntime(TABLE, [[10]])

        def boom(*a, **k):
            raise RuntimeError("prefill exploded")

        runtime.generate = boom
        server = serve(runtime)
        try:
            response, payload = post(server, {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        finally:
            server.shutdown()
        self.assertEqual(response.status, 200)
        _, chunks = sse_events(payload)
        self.assertEqual(chunks[0]["error"]["message"], "RuntimeError: prefill exploded")
        self.assertEqual(chunks[-1], "[DONE]")

    def test_client_disconnect_aborts_generation(self):
        """A vanished client must raise GenerationAborted into the loop (so the
        model stops burning tokens) instead of a traceback out of the handler."""
        seen = []

        class Runtime(FakeRuntime):
            def generate(self, *a, on_token=None, on_progress=None, **k):
                try:
                    for _ in range(2000):  # would be ~2 minutes of real decode
                        seen.append(10)
                        on_token([10])
                        time.sleep(0.005)
                except GenerationAborted:
                    seen.append("aborted")
                    raise
                raise AssertionError("generation ran to the end")

        runtime = Runtime(TABLE, [])
        server = serve(runtime)
        try:
            sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=5)
            body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode() + body
            )
            sock.recv(64)  # headers + first bytes arrived: the stream is live
            sock.close()
            deadline = time.time() + 5
            while "aborted" not in seen and time.time() < deadline:
                time.sleep(0.05)
        finally:
            server.shutdown()
        self.assertIn("aborted", seen)
        self.assertLess(len(seen), 2000)


class ParseRequestTests(unittest.TestCase):
    def test_defaults_and_stream_options(self):
        request = srv.parse_chat_request({"messages": []}, default_thinking=True)
        self.assertFalse(request["stream"])
        self.assertFalse(request["include_usage"])
        self.assertTrue(request["enable_thinking"])
        self.assertEqual(request["max_tokens"], 512)
        request = srv.parse_chat_request(
            {"messages": [], "stream": True, "stream_options": {"include_usage": True},
             "response_format": {"type": "json_object"}, "max_tokens": 99999},
            default_thinking=True,
        )
        self.assertTrue(request["stream"] and request["include_usage"] and request["json_mode"])
        self.assertFalse(request["enable_thinking"])  # json_mode forces thinking off
        self.assertEqual(request["max_tokens"], 4096)


if __name__ == "__main__":
    unittest.main()
