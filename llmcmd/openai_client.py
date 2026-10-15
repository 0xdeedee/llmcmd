"""Client for OpenAI-compatible servers: vLLM first of all, and also SGLang, llama.cpp's
llama-server, LM Studio and the like (stdlib only, streaming chat + native tool calling).

It has the same methods as OllamaClient and returns replies in the same shape, so the agent
doesn't care which server runs the model:

- messages go out in OpenAI's format (tool calls with ids, arguments as a JSON string, tool
  results with a tool_call_id) and replies come back in Ollama's (arguments as a dict);
- the context size can't be chosen per request: the server fixes it at startup
  (vLLM's --max-model-len), so ctx_limit() reports it and llmcmd stays below it;
- loading and unloading are the server's business; when llmcmd started the vLLM server itself,
  load_model() restarts it for another model or a larger context (see vllm_server).
"""

from __future__ import annotations

import http.client
import json
import random
import string
import time
from typing import Any, Callable

from .ollama_client import Aborted, OllamaClient, OllamaError

DEFAULT_HOST = "http://localhost:8000"
_ID_CHARS = string.ascii_letters + string.digits


def new_call_id() -> str:
    # 9 letters/digits: the one form every chat template accepts (Mistral's insists on it)
    return "".join(random.choice(_ID_CHARS) for _ in range(9))


# Ollama-style options that have an OpenAI-style counterpart (num_ctx has none: see above)
_OPTION_NAMES = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "seed": "seed",
                 "num_predict": "max_tokens", "repeat_penalty": "repetition_penalty", "min_p": "min_p",
                 "stop": "stop", "presence_penalty": "presence_penalty",
                 "frequency_penalty": "frequency_penalty"}


def to_openai_messages(messages: list[dict]) -> list[dict]:
    """llmcmd's conversation (Ollama's format) -> OpenAI's chat format.

    Tool results are matched to the calls before them in order. A call left without a result
    (an interrupted round) gets a short one, and a result without a call is sent as user text,
    since many chat templates refuse either."""
    out: list[dict] = []
    pending: list[tuple[str, str]] = []          # (id, name) of calls still waiting for a result

    def close_pending() -> None:
        while pending:
            cid, _ = pending.pop(0)
            out.append({"role": "tool", "tool_call_id": cid, "content": "Skipped: no result."})

    for m in messages:
        role = m.get("role")
        content = m.get("content")
        content = "" if content is None else content
        if role == "tool":
            if pending:
                cid, _ = pending.pop(0)
                out.append({"role": "tool", "tool_call_id": cid, "content": content})
            else:
                out.append({"role": "user",
                            "content": f"Tool result ({m.get('tool_name', 'tool')}):\n{content}"})
            continue
        close_pending()
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                cid = tc.get("id") or new_call_id()
                tc.setdefault("id", cid)            # the same id every time the history is sent
                args = fn.get("arguments")
                calls.append({"id": cid, "type": "function",
                              "function": {"name": fn.get("name", ""),
                                           "arguments": args if isinstance(args, str)
                                           else json.dumps(args or {}, ensure_ascii=False)}})
                pending.append((cid, fn.get("name", "")))
            out.append({"role": "assistant", "content": content, "tool_calls": calls})
        else:
            out.append({"role": role or "user", "content": content})
    close_pending()
    return out


class OpenAIClient(OllamaClient):
    backend = "vllm"
    label = "vLLM"
    start_hint = "Is `vllm serve` running?"
    no_models_hint = "The vLLM server serves no models."

    def __init__(self, host: str = DEFAULT_HOST, timeout: float | None = None,
                 auth: tuple[str, str] | None = None, api_key: str | None = None) -> None:
        host = (host or DEFAULT_HOST).rstrip("/")
        if host.endswith("/v1"):
            host = host[:-3]                 # paths below carry the /v1 themselves
        super().__init__(host, timeout=timeout, auth=auth)
        if api_key:
            self._headers["Authorization"] = "Bearer " + api_key   # vllm serve --api-key
        self.server = None                   # a vllm_server.VllmServer when llmcmd runs it
        self._models_cache: tuple[float, list[dict]] | None = None

    def _http_error(self, status: int, body: str) -> str:
        if status == 401 and self._headers.get("Authorization", "").startswith("Bearer"):
            return (f"The server at {self.host} rejected the API key (HTTP 401). "
                    f"Check --api-key / VLLM_API_KEY.")
        if status == 401:
            return (f"The server at {self.host} asks for an API key (HTTP 401). "
                    f"Pass it with --api-key or VLLM_API_KEY.")
        return super()._http_error(status, body)

    # ------------------------------------------------------------------ models
    def _models(self, fresh: bool = False) -> list[dict]:
        now = time.monotonic()
        if not fresh and self._models_cache and now - self._models_cache[0] < 5:
            return self._models_cache[1]
        with self._request("/v1/models", method="GET") as r:
            data = json.load(r)
        models = [m for m in data.get("data") or [] if isinstance(m, dict) and m.get("id")]
        self._models_cache = (now, models)
        return models

    def model_details(self) -> list[dict]:
        out = []
        for m in self._models(fresh=True):
            n = m.get("max_model_len")
            out.append({"name": m["id"], "size": 0, "params": "",
                        "quant": f"{n // 1024}K ctx" if isinstance(n, int) and n >= 1024 else "",
                        "family": m.get("owned_by", "")})
        return sorted(out, key=lambda x: x["name"])

    def is_up(self, timeout: float = 2.0) -> bool:
        try:
            with self._request("/v1/models", method="GET", timeout=timeout) as r:
                r.read()
            return True
        except OllamaError as e:
            return "HTTP" in str(e) or "API key" in str(e)
        except (OSError, http.client.HTTPException):
            return False

    def loaded_models(self) -> list[str]:
        """A vLLM server keeps its model in memory all the time."""
        try:
            return [m["id"] for m in self._models()]
        except (OllamaError, ValueError, OSError):
            return []

    def model_ctx(self, model: str) -> int | None:
        """The context the server was started with (vLLM's max_model_len in /v1/models)."""
        for m in self._models():
            if m["id"] == model and isinstance(m.get("max_model_len"), int):
                return m["max_model_len"]
        return None

    def ctx_limit(self, model: str) -> int | None:
        # when llmcmd runs the server itself it can restart it with a larger context
        if self.server is not None and self.server.owns():
            return None
        try:
            return self.model_ctx(model)
        except (OllamaError, ValueError, OSError):
            return None

    def load_model(self, model: str, num_ctx: int | None = None) -> None:
        """Nothing to do, unless llmcmd runs the server and it serves another model or a smaller
        context: then the server is started again for this one."""
        if self.server is not None and self.server.owns():
            self.server.serve(model, num_ctx)
        self._models_cache = None

    def unload_model(self, model: str) -> None:
        pass

    # ------------------------------------------------------------------ chat
    def _sse(self, resp):
        for raw in resp:
            line = raw.strip()
            if not line or line.startswith(b":"):
                continue
            if line.startswith(b"data:"):
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                obj = json.loads(data)
                if isinstance(obj, dict) and (obj.get("error") or obj.get("object") == "error"):
                    err = obj.get("error")
                    raise OllamaError(str(err.get("message") if isinstance(err, dict) else err
                                          or obj.get("message")))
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
        payload: dict[str, Any] = {"model": model, "messages": to_openai_messages(messages),
                                   "stream": True, "stream_options": {"include_usage": True}}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        for k, v in (options or {}).items():
            if k in _OPTION_NAMES and v is not None:
                payload[_OPTION_NAMES[k]] = v
        if think is not None:
            # Qwen3, DeepSeek, GLM, Granite … read enable_thinking from their chat template;
            # gpt-oss reads reasoning_effort. Servers ignore what a model doesn't use.
            payload["chat_template_kwargs"] = {"enable_thinking": think is not False}
            if isinstance(think, str):
                payload["reasoning_effort"] = "high" if think == "max" else think

        content_parts: list[str] = []
        calls: dict[int, dict] = {}
        usage: dict = {}
        t0 = time.monotonic()
        first: float | None = None
        self._aborted.clear()
        try:
            resp = self._open_stream("/v1/chat/completions", payload)
            for chunk in self._sse(resp):
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if first is None and (delta.get("content") or delta.get("tool_calls")
                                          or delta.get("reasoning_content") or delta.get("reasoning")):
                        first = time.monotonic()
                    text = delta.get("content") or ""
                    if text:
                        content_parts.append(text)
                        if on_token:
                            on_token(text)
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", len(calls)), {"id": "", "name": "", "args": ""})
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["args"] += fn.get("arguments") or ""
        except (OSError, ValueError, http.client.HTTPException) as e:
            if self._aborted.is_set():
                raise Aborted() from None
            raise OllamaError(f"Connection to {self.label} failed: {e}") from None
        finally:
            with self._lock:
                conn, self._conn, self._sock = self._conn, None, None
            if conn is not None:
                conn.close()
        if self._aborted.is_set() and not calls and not content_parts:
            raise Aborted()

        end = time.monotonic()
        out: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
        tool_calls = []
        for _, slot in sorted(calls.items()):
            if not slot["name"]:
                continue
            try:
                args = json.loads(slot["args"]) if slot["args"].strip() else {}
            except ValueError:
                args = slot["args"]          # the agent reports the broken arguments to the model
            tool_calls.append({"id": slot["id"] or new_call_id(),
                               "function": {"name": slot["name"], "arguments": args}})
        if tool_calls:
            out["tool_calls"] = tool_calls
        first = first or end
        stats: dict[str, Any] = {"total_duration": int((end - t0) * 1e9)}
        if usage.get("prompt_tokens"):
            stats["prompt_eval_count"] = usage["prompt_tokens"]
            stats["prompt_eval_duration"] = max(1, int((first - t0) * 1e9))
        if usage.get("completion_tokens"):
            stats["eval_count"] = usage["completion_tokens"]
            stats["eval_duration"] = max(1, int((end - first) * 1e9))
        out["_stats"] = stats
        return out
