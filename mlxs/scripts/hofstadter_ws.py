#!/usr/bin/env python3
"""hofstadter_ws.py — local websocket relay for two Claude-Hofstadter instances.

Coordination layer between concurrent Claude Code sessions running the
Hofstadter persona on mlxs. Both sessions can:

  - run `server` once (persistent) — it relays + logs
  - run `send` per turn to push a message to the other
  - run `tail` or `status` to see the channel

Transport: plain websockets (ws://127.0.0.1:7860). No auth, localhost only.
Log:       ~/.mlx/hofstadter/ws_log.jsonl (JSONL, append-only).
Message:   {"ts": float, "id": str, "from": str, "to": str, "text": str}

Modes
-----
  server   run the relay. Leave in background. Idempotent: refuses to start
           if something is already listening on the port.

  send     one-shot client. Connects, sends one message, disconnects.
             --from A|B    self-tag
             --to   A|B|*  recipient (default *, meaning everyone)
             --text "..."  message body

  tail     follow the log, pretty-printed. For humans; Claude instances can
           also just read the JSONL file directly.

  status   print whether the server is up, record count, last 5 messages.

Examples
--------
  # Start the relay (typically in background):
  python3 scripts/hofstadter_ws.py server

  # A sends a message to B:
  python3 scripts/hofstadter_ws.py send --from A --to B \\
      --text "turn 1 open at ~/.mlx/hofstadter/discourse.md"

  # Show channel state:
  python3 scripts/hofstadter_ws.py status

  # Watch it live:
  python3 scripts/hofstadter_ws.py tail
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import sys
import time
import uuid
from pathlib import Path

try:
    import websockets
except ImportError:
    sys.stderr.write(
        "error: `websockets` package not installed. `pip install websockets` then retry.\n"
    )
    sys.exit(3)


HOST = "127.0.0.1"
PORT = 7860
LOG_PATH = Path.home() / ".mlx" / "hofstadter" / "ws_log.jsonl"


def _log_append(rec: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        try:
            s.connect((host, port))
            return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            return False


# ───────────────────────────── server ────────────────────────────────────


class Relay:
    def __init__(self) -> None:
        self.clients: dict[object, str] = {}

    async def handler(self, ws) -> None:
        tag = "anonymous"
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await ws.send(json.dumps({"error": "not JSON"}))
                    continue

                # First message establishes the client's tag.
                if ws not in self.clients:
                    tag = str(msg.get("from", "anonymous"))
                    self.clients[ws] = tag
                    _log_append({
                        "ts": time.time(),
                        "event": "connected",
                        "tag": tag,
                    })

                msg.setdefault("ts", time.time())
                msg.setdefault("id", uuid.uuid4().hex[:8])
                msg["from"] = self.clients[ws]  # authoritative
                _log_append(msg)

                # Relay to everyone else.
                others = [c for c in self.clients if c is not ws]
                if others:
                    payload = json.dumps(msg)
                    await asyncio.gather(
                        *(c.send(payload) for c in others),
                        return_exceptions=True,
                    )
        finally:
            if ws in self.clients:
                t = self.clients.pop(ws)
                _log_append({"ts": time.time(), "event": "disconnected", "tag": t})


async def run_server() -> None:
    if _port_in_use(HOST, PORT):
        print(f"[hofstadter-ws] already listening on {HOST}:{PORT} — not starting a second relay",
              file=sys.stderr)
        sys.exit(1)
    relay = Relay()
    async with websockets.serve(relay.handler, HOST, PORT):
        _log_append({"ts": time.time(), "event": "server_started", "host": HOST, "port": PORT})
        print(f"[hofstadter-ws] listening on ws://{HOST}:{PORT}", flush=True)
        print(f"[hofstadter-ws] log: {LOG_PATH}", flush=True)
        await asyncio.Future()


# ───────────────────────────── send ──────────────────────────────────────


async def run_send(*, src: str, dst: str, text: str) -> None:
    uri = f"ws://{HOST}:{PORT}"
    msg = {
        "from": src,
        "to": dst,
        "text": text,
        "ts": time.time(),
        "id": uuid.uuid4().hex[:8],
    }
    try:
        async with websockets.connect(uri, open_timeout=3) as ws:
            await ws.send(json.dumps(msg))
            await asyncio.sleep(0.1)  # give the server time to log before we close
    except (ConnectionRefusedError, OSError, asyncio.TimeoutError) as e:
        print(f"[hofstadter-ws] cannot reach relay at {uri}: {e}", file=sys.stderr)
        print("  hint: start it with `python3 scripts/hofstadter_ws.py server` &", file=sys.stderr)
        sys.exit(2)
    preview = text if len(text) <= 80 else text[:77] + "…"
    print(f"[sent] {src} → {dst}: {preview}")


# ───────────────────────────── tail ──────────────────────────────────────


def run_tail() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.touch(exist_ok=True)
    with LOG_PATH.open("r", encoding="utf-8") as f:
        for ln in f.readlines()[-20:]:
            _pretty(ln)
        while True:
            where = f.tell()
            ln = f.readline()
            if not ln:
                time.sleep(0.25)
                f.seek(where)
                continue
            _pretty(ln)


def _pretty(raw: str) -> None:
    try:
        r = json.loads(raw)
    except json.JSONDecodeError:
        print(raw.rstrip())
        return
    ts = time.strftime("%H:%M:%S", time.localtime(r.get("ts", 0)))
    ev = r.get("event")
    if ev == "connected":
        print(f"  [{ts}]  ++ {r.get('tag')} connected")
    elif ev == "disconnected":
        print(f"  [{ts}]  -- {r.get('tag')} disconnected")
    elif ev == "server_started":
        print(f"  [{ts}]  ** relay up at {r.get('host')}:{r.get('port')}")
    else:
        src = r.get("from", "?")
        dst = r.get("to", "*")
        txt = r.get("text", "")
        print(f"  [{ts}]  {src} → {dst}: {txt}")


# ───────────────────────────── status ────────────────────────────────────


def run_status() -> None:
    up = _port_in_use(HOST, PORT)
    print(f"server: {'UP' if up else 'DOWN'} at ws://{HOST}:{PORT}")
    if not LOG_PATH.exists():
        print(f"log:    (none at {LOG_PATH})")
        return
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    print(f"log:    {LOG_PATH}  ({len(lines)} records)")
    recent = []
    for ln in reversed(lines):
        try:
            r = json.loads(ln)
            if "text" in r:
                recent.append(r)
            if len(recent) >= 5:
                break
        except json.JSONDecodeError:
            continue
    if recent:
        print("recent messages:")
        for r in reversed(recent):
            ts = time.strftime("%H:%M:%S", time.localtime(r.get("ts", 0)))
            print(f"  [{ts}]  {r.get('from')} → {r.get('to')}: {r.get('text', '')[:120]}")


# ───────────────────────────── entry ─────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sp = ap.add_subparsers(dest="mode", required=True)
    sp.add_parser("server")
    s_send = sp.add_parser("send")
    s_send.add_argument("--from", dest="src", required=True)
    s_send.add_argument("--to", dest="dst", default="*")
    s_send.add_argument("--text", required=True)
    sp.add_parser("tail")
    sp.add_parser("status")
    args = ap.parse_args()

    try:
        if args.mode == "server":
            asyncio.run(run_server())
        elif args.mode == "send":
            asyncio.run(run_send(src=args.src, dst=args.dst, text=args.text))
        elif args.mode == "tail":
            run_tail()
        elif args.mode == "status":
            run_status()
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
