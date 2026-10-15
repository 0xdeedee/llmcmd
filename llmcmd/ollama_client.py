"""Minimal Ollama HTTP client (stdlib only) with streaming chat + tool calling."""

from __future__ import annotations

import base64
import http.client
import json
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Iterator


CONNECT_TIMEOUT = 10  # seconds to reach the server; replies themselves may take as long as they need


class OllamaError(RuntimeError):
    pass


class Aborted(KeyboardInterrupt):
    """The request was cut off by abort() (user pressed Esc)."""


def error_text(body: str) -> str:
    """The message inside an error reply: Ollama's {"error": "..."}, OpenAI's/vLLM's
    {"error": {"message": "..."}} or {"object": "error", "message": "..."}; else the body itself."""
    try:
        data = json.loads(body)
    except ValueError:
        return body
    if not isinstance(data, dict):
        return body
    err = data.get("error")
    if isinstance(err, dict):
        return str(err.get("message") or err)
    if err:
        return str(err)
    return str(data.get("message") or data.get("detail") or body)


class OllamaClient:
    backend = "ollama"
    label = "Ollama"
    start_hint = "Is `ollama serve` running?"
    no_models_hint = "Ollama has no models. Pull one first, e.g. `ollama pull qwen3`."

    def __init__(self, host: str, timeout: float | None = None,
                 auth: tuple[str, str] | None = None) -> None:
        """`auth` = (username, password) for servers behind a reverse proxy that asks for
        HTTP Basic authentication (Ollama itself has no login)."""
        # no read timeout: loading a big model or evaluating a long prompt can take many minutes
        if not host.startswith(("http://", "https://")):
            host = "http://" + host
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._headers = {"Content-Type": "application/json"}
        if auth:
            token = base64.b64encode(f"{auth[0]}:{auth[1]}".encode("utf-8")).decode("ascii")
            self._headers["Authorization"] = "Basic " + token
        self._conn: http.client.HTTPConnection | None = None
        self._sock: socket.socket | None = None
        self._aborted = threading.Event()
        self._lock = threading.Lock()

    def _http_error(self, status: int, body: str) -> str:
        if status in (401, 403):
            had = "the username/password were rejected" if "Authorization" in self._headers \
                else "it asks for a username and password"
            return (f"The server at {self.host} refused the login (HTTP {status}): {had}. "
                    f"Check the [servers.…] entry in your hosts file.")
        return f"{self.label} returned HTTP {status}: {body}"

    def abort(self) -> None:
        """Cut the in-flight chat request from another thread (also stops generation in Ollama)."""
        self._aborted.set()
        with self._lock:
            sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _open_stream(self, path: str, payload: dict):
        """POST with http.client so the socket can be shut down by abort()."""
        u = urllib.parse.urlsplit(self.host)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        # short timeout for *connecting* (an unreachable server should fail fast) …
        conn = cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=CONNECT_TIMEOUT)
        with self._lock:
            self._conn = conn
        if self._aborted.is_set():
            raise Aborted()
        try:
            conn.connect()
            conn.sock.settimeout(self.timeout)   # … but no limit on waiting for the model's reply
            with self._lock:
                # keep our own handle: http.client drops conn.sock once the response starts
                self._sock = conn.sock
            if self._aborted.is_set():
                raise Aborted()
            conn.request("POST", (u.path or "") + path, body=json.dumps(payload).encode(),
                         headers=self._headers)
            resp = conn.getresponse()
        except OSError as e:
            if self._aborted.is_set():
                raise Aborted() from None
            raise OllamaError(f"Cannot reach {self.label} at {self.host} ({e}). {self.start_hint}") from None
        except http.client.HTTPException:
            if self._aborted.is_set():
                raise Aborted() from None
            raise
        if resp.status >= 400:
            body = error_text(resp.read().decode(errors="replace"))
            raise OllamaError(self._http_error(resp.status, body))
        return resp

    # ------------------------------------------------------------------ low level
    def _request(self, path: str, payload: dict | None = None, method: str = "POST",
                 timeout: float | None = -1):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.host + path,
            data=data,
            method=method,
            headers=self._headers,
        )
        try:
            if timeout == -1:
                timeout = self.timeout or CONNECT_TIMEOUT
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            body = error_text(e.read().decode(errors="replace"))
            raise OllamaError(self._http_error(e.code, body)) from None
        except urllib.error.URLError as e:
            raise OllamaError(f"Cannot reach {self.label} at {self.host} ({e.reason}). {self.start_hint}") from None

    # ------------------------------------------------------------------ API
    def model_details(self) -> list[dict]:
        """Installed models: [{"name", "size", "params", "quant", "family"}], sorted by name."""
        with self._request("/api/tags", method="GET") as r:
            data = json.load(r)
        out = []
        for m in data.get("models", []):
            d = m.get("details") or {}
            out.append({
                "name": m["name"],
                "size": m.get("size", 0),
                "params": d.get("parameter_size", ""),
                "quant": d.get("quantization_level", ""),
                "family": d.get("family", ""),
            })
        return sorted(out, key=lambda x: x["name"])

    def is_up(self, timeout: float = 2.0) -> bool:
        """True if an Ollama server answers at this address."""
        try:
            with self._request("/api/version", method="GET", timeout=timeout) as r:
                r.read()
            return True
        except OllamaError as e:
            # a server that answers with an HTTP error (e.g. a login proxy) is still up
            return "HTTP" in str(e) or "refused the login" in str(e)
        except (OSError, http.client.HTTPException):
            return False                      # e.g. connection reset by a server that's going down

    def loaded_models(self) -> list[str]:
        """Models currently loaded in memory (GET /api/ps)."""
        try:
            with self._request("/api/ps", method="GET") as r:
                data = json.load(r)
        except (OllamaError, ValueError):
            return []
        return [m.get("name") or m.get("model", "") for m in data.get("models", [])]

    def load_model(self, model: str, num_ctx: int | None = None) -> None:
        """Load a model into memory now, with the context size llmcmd will use, so the
        first real request doesn't wait for loading (or trigger a reload)."""
        payload: dict[str, Any] = {"model": model, "prompt": "", "stream": False}
        if num_ctx:
            payload["options"] = {"num_ctx": num_ctx}
        with self._request("/api/generate", payload, timeout=None) as r:
            r.read()

    def unload_model(self, model: str) -> None:
        """Take a model out of memory now. Also ends its runner process, so a crashed or stuck
        runner is replaced by a fresh one on the next request."""
        with self._request("/api/generate", {"model": model, "keep_alive": 0, "stream": False}, timeout=60) as r:
            r.read()

    def ctx_limit(self, model: str) -> int | None:
        """The largest context the server can give this model right now, if it has a fixed one.
        Ollama has none: it loads the model again with whatever num_ctx is asked for."""
        return None

    def model_ctx(self, model: str) -> int | None:
        """The model's own num_ctx (a `PARAMETER num_ctx` in its Modelfile), if it sets one."""
        with self._request("/api/show", {"model": model}) as r:
            data = json.load(r)
        for line in (data.get("parameters") or "").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "num_ctx" and parts[1].isdigit():
                return int(parts[1])
        return None

    def list_models(self) -> list[str]:
        return [m["name"] for m in self.model_details()]

    def _stream_lines(self, resp) -> Iterator[dict]:
        for raw in resp:
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "error" in obj:
                raise OllamaError(obj["error"])
            yield obj

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
        on_token: Callable[[str], None] | None = None,
        think: bool | str | None = None,
    ) -> dict:
        """Stream a chat turn. Calls on_token for each text chunk.

        Returns the assembled assistant message:
        {"role": "assistant", "content": str, "tool_calls": [...]}
        """
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
        if tools:
            payload["tools"] = tools
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think        # False, True, or a level such as "high"

        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict] = []
        stats: dict = {}
        self._aborted.clear()
        try:
            resp = self._open_stream("/api/chat", payload)
            for chunk in self._stream_lines(resp):
                msg = chunk.get("message") or {}
                text = msg.get("content") or ""
                if text:
                    content_parts.append(text)
                    if on_token:
                        on_token(text)
                if msg.get("thinking"):
                    thinking_parts.append(msg["thinking"])
                for tc in msg.get("tool_calls") or []:
                    tool_calls.append(tc)
                if chunk.get("done"):
                    stats = {
                        k: chunk.get(k)
                        for k in ("eval_count", "eval_duration", "prompt_eval_count",
                                  "prompt_eval_duration", "load_duration", "total_duration")
                        if k in chunk
                    }
                    break
        except (OSError, ValueError, http.client.HTTPException) as e:
            if self._aborted.is_set():
                raise Aborted() from None
            raise OllamaError(f"Connection to {self.label} failed: {e}") from None
        finally:
            with self._lock:
                conn, self._conn, self._sock = self._conn, None, None
            if conn is not None:
                conn.close()
        if self._aborted.is_set() and not tool_calls and not content_parts:
            raise Aborted()

        out: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
        if tool_calls:
            out["tool_calls"] = tool_calls
        out["_stats"] = stats
        return out
