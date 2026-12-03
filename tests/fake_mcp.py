"""A small MCP server for the tests: `python fake_mcp.py` speaks stdio; FakeHttpMcp serves the
same tools over streamable HTTP.

Tools: echo (read-only), add_part (changes things), slow, fail, picture, roots (asks the client
for its roots), grow (adds a tool and says the list changed).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Server:
    def __init__(self, send) -> None:
        self.send = send
        self.extra = False
        self.waiting: dict = {}
        self.cancelled: set = set()

    def tools(self) -> list[dict]:
        t = [
            {"name": "echo", "description": "Echo the text back.", "annotations": {"readOnlyHint": True},
             "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
            {"name": "add_part", "description": "Add a part to the schematic.",
             "inputSchema": {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                             "properties": {"lib_id": {"type": "string"}, "x": {"type": "number"}},
                             "required": ["lib_id"]}},
            {"name": "slow", "description": "Takes long.", "inputSchema": {"type": "object"}},
            {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "picture", "description": "Returns an image.", "inputSchema": {"type": "object"}},
            {"name": "roots", "description": "Asks for the client's roots.", "inputSchema": {"type": "object"}},
            {"name": "grow", "description": "Adds a tool.", "inputSchema": {"type": "object"}},
        ]
        if self.extra:
            t.append({"name": "new_tool", "description": "Appeared later.", "inputSchema": {"type": "object"}})
        return t

    def handle(self, msg: dict) -> dict | None:
        """Returns the reply to a request (None for notifications and replies)."""
        method, rid, p = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method is None:                     # a reply to our own request
            if rid in self.waiting:
                self.waiting[rid]["reply"] = msg
                self.waiting[rid]["event"].set()
            return None
        if method == "notifications/cancelled":
            self.cancelled.add(p.get("requestId"))
            return None
        if rid is None:
            return None
        if method == "initialize":
            return self._ok(rid, {"protocolVersion": p.get("protocolVersion"), "capabilities": {"tools": {"listChanged": True}},
                                  "serverInfo": {"name": "fake-kicad", "version": "1.0"},
                                  "instructions": "Place parts before wiring them."})
        if method == "tools/list":
            tools = self.tools()
            if p.get("cursor") == "page2":
                return self._ok(rid, {"tools": tools[3:]})
            return self._ok(rid, {"tools": tools[:3], "nextCursor": "page2"})
        if method == "tools/call":
            name, args = p.get("name"), p.get("arguments") or {}
            if name == "echo":
                return self._ok(rid, {"content": [{"type": "text", "text": f"echo: {args.get('text')}"}]})
            if name == "add_part":
                return self._ok(rid, {"content": [{"type": "text", "text": f"added {args['lib_id']} at {args.get('x')}"}]})
            if name == "slow":
                for _ in range(100):
                    if rid in self.cancelled:
                        return None
                    time.sleep(0.05)
                return self._ok(rid, {"content": [{"type": "text", "text": "slow done"}]})
            if name == "fail":
                return self._ok(rid, {"content": [{"type": "text", "text": "no such symbol"}], "isError": True})
            if name == "picture":
                return self._ok(rid, {"content": [{"type": "image", "mimeType": "image/png", "data": "AAAA" * 10},
                                                  {"type": "text", "text": "rendered"}]})
            if name == "roots":
                ask = {"jsonrpc": "2.0", "id": "r1", "method": "roots/list"}
                self.waiting["r1"] = {"event": threading.Event()}
                self.send(ask)
                self.waiting["r1"]["event"].wait(5)
                reply = self.waiting["r1"].get("reply") or {}
                return self._ok(rid, {"structuredContent": reply.get("result")})
            if name == "grow":
                self.extra = True
                self.send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
                return self._ok(rid, {"content": [{"type": "text", "text": "grown"}]})
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"unknown tool {name}"}}
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "no such method"}}

    @staticmethod
    def _ok(rid, result) -> dict:
        return {"jsonrpc": "2.0", "id": rid, "result": result}


def main() -> None:
    lock = threading.Lock()

    def send(obj):
        with lock:
            sys.stdout.write(json.dumps(obj) + "\n")
            sys.stdout.flush()

    srv = Server(send)
    print("fake mcp starting", file=sys.stderr, flush=True)
    if "--crash" in sys.argv:
        print("Error: KiCad not found", file=sys.stderr, flush=True)
        sys.exit(3)
    sys.stdout.write("this is not json, servers do that\n")
    sys.stdout.flush()
    for line in sys.stdin:
        msg = json.loads(line)

        def work(m=msg):
            reply = srv.handle(m)
            if reply is not None:
                send(reply)
        threading.Thread(target=work, daemon=True).start()


class FakeHttpMcp:
    def __init__(self, token: str | None = None, sse: bool = True) -> None:
        self.sessions: list[str] = []
        self.deleted = False
        outer = self
        srv = Server(lambda obj: None)          # server-to-client requests aren't used over HTTP here

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if token and self.headers.get("Authorization") != f"Bearer {token}":
                    self.send_response(401)
                    self.send_header("Content-Length", "12")
                    self.end_headers()
                    self.wfile.write(b"unauthorized")
                    return
                outer.sessions.append(self.headers.get("Mcp-Session-Id") or "")
                reply = srv.handle(body)
                if reply is None:
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if sse:
                    data = f"event: message\ndata: {json.dumps(reply)}\n\n".encode()
                    ctype = "text/event-stream"
                else:
                    data, ctype = json.dumps(reply).encode(), "application/json"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Mcp-Session-Id", "sess-42")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_DELETE(self):
                outer.deleted = True
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/mcp"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


if __name__ == "__main__":
    main()
