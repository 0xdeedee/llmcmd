"""A tiny stand-in for vLLM's OpenAI-compatible server: GET /v1/models and streaming
POST /v1/chat/completions (server-sent events, tool calls in pieces, usage at the end).

Used in-process by the tests, and run as a program (`python fake_vllm.py serve MODEL --port N
--max-model-len N …`) to test starting and restarting a vLLM server.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


class FakeVllm:
    """`script(request, n)` returns {"content": str, "tool_calls": [(name, args_dict)], "_error": (status, msg)}."""

    def __init__(self, script: Callable[[dict, int], dict] | None = None, models=("Qwen/Qwen3-32B",),
                 max_model_len: int = 32768, api_key: str | None = None, port: int = 0,
                 host: str = "127.0.0.1") -> None:
        self.script = script or (lambda req, n: {"content": "ok"})
        self.models = list(models)
        self.max_model_len = max_model_len
        self.api_key = api_key
        self.requests: list[dict] = []
        self.auth_headers: list[str | None] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, status: int, obj) -> None:
                body = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                got = self.headers.get("Authorization")
                outer.auth_headers.append(got)
                if outer.api_key and got != f"Bearer {outer.api_key}":
                    self._json(401, {"error": "Unauthorized"})
                    return False
                return True

            def do_GET(self):
                if not self._authorized():
                    return
                if self.path == "/v1/models":
                    self._json(200, {"object": "list", "data": [
                        {"id": m, "object": "model", "owned_by": "vllm", "max_model_len": outer.max_model_len}
                        for m in outer.models]})
                else:
                    self._json(404, {"detail": "Not Found"})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self._authorized():
                    return
                n = len(outer.requests)
                outer.requests.append(req)
                msg = outer.script(req, n)
                if "_error" in msg:
                    status, text = msg["_error"]
                    self._json(status, {"object": "error", "message": text, "type": "BadRequestError",
                                        "code": status})
                    return
                events = []
                text = msg.get("content", "")
                base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": req["model"]}
                events.append(dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": ""}}]))
                for t in msg.get("reasoning", "") and [msg["reasoning"]]:
                    events.append(dict(base, choices=[{"index": 0, "delta": {"reasoning_content": t}}]))
                for i in range(0, len(text), 5):
                    events.append(dict(base, choices=[{"index": 0, "delta": {"content": text[i:i + 5]}}]))
                for k, (name, args) in enumerate(msg.get("tool_calls", [])):
                    raw = args if isinstance(args, str) else json.dumps(args)
                    half = len(raw) // 2
                    events.append(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [
                        {"index": k, "id": f"call{k}abcd", "type": "function",
                         "function": {"name": name, "arguments": raw[:half]}}]}}]))
                    events.append(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [
                        {"index": k, "function": {"arguments": raw[half:]}}]}}]))
                events.append(dict(base, choices=[{"index": 0, "delta": {},
                                                   "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}]))
                events.append(dict(base, choices=[], usage={"prompt_tokens": 120, "completion_tokens": 12,
                                                            "total_tokens": 132}))
                body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
                body = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def main(argv: list[str]) -> None:
    """`fake_vllm.py serve MODEL --host H --port N [--max-model-len N] [--api-key K] …`"""
    import time
    assert argv[0] == "serve"
    model = argv[1]
    opts = {}
    i = 2
    while i < len(argv):
        if argv[i].startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            opts[argv[i]] = argv[i + 1]
            i += 2
        else:
            opts[argv[i]] = True
            i += 1
    print("fake vllm args:", json.dumps(argv), flush=True)
    if opts.get("--fail"):
        print("ValueError: not enough memory for the KV cache", flush=True)
        sys.exit(1)
    time.sleep(float(opts.get("--delay", 0.3)))
    FakeVllm(models=[model], max_model_len=int(opts.get("--max-model-len", 40960)),
             api_key=opts.get("--api-key"), port=int(opts["--port"]), host=opts.get("--host", "127.0.0.1"))
    print("INFO: Application startup complete.", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main(sys.argv[1:])
