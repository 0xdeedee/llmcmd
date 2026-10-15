"""vLLM / OpenAI-compatible backend: the client, the agent on top of it, and running the server."""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

from fake_vllm import FakeVllm
from test_agent import RecordingSink

from llmcmd import config as hostcfg
from llmcmd import vllm_server
from llmcmd.agent import Agent
from llmcmd.ollama_client import OllamaError
from llmcmd.openai_client import OpenAIClient, to_openai_messages
from llmcmd.permissions import Permissions
from llmcmd.tools import Workspace

MODEL = "Qwen/Qwen3-32B"


@pytest.fixture
def fake_vllm():
    servers: list[FakeVllm] = []

    def start(script=None, **kw) -> FakeVllm:
        s = FakeVllm(script, **kw)
        servers.append(s)
        return s

    yield start
    for s in servers:
        s.close()


def make_agent(client, root, **kw):
    ws = Workspace(root)
    sink = RecordingSink()
    agent = Agent(client, MODEL, ws, Permissions(ws.state_dir(), auto_approve=True), sink=sink, **kw)
    return agent, sink


# ---------------------------------------------------------------------------- message format
def test_messages_get_ids_and_results_are_paired():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "read_file", "arguments": {"path": "a"}}},
            {"id": "keepme123", "function": {"name": "list_dir", "arguments": {}}}]},
        {"role": "tool", "tool_name": "read_file", "content": "A"},
        {"role": "tool", "tool_name": "list_dir", "content": "B", "_step": "x"},
    ]
    out = to_openai_messages(msgs)
    calls = out[2]["tool_calls"]
    assert calls[0]["function"] == {"name": "read_file", "arguments": '{"path": "a"}'}
    assert calls[0]["type"] == "function" and len(calls[0]["id"]) == 9
    assert calls[1]["id"] == "keepme123"
    assert out[3] == {"role": "tool", "tool_call_id": calls[0]["id"], "content": "A"}
    assert out[4] == {"role": "tool", "tool_call_id": "keepme123", "content": "B"}
    # the id is kept on the conversation, so the next request sends the same one
    assert to_openai_messages(msgs)[2]["tool_calls"][0]["id"] == calls[0]["id"]


def test_unanswered_calls_and_orphan_results_are_mended():
    out = to_openai_messages([
        {"role": "assistant", "content": "", "tool_calls": [{"id": "abc", "function": {"name": "x", "arguments": {}}}]},
        {"role": "user", "content": "stop that"},
        {"role": "tool", "tool_name": "y", "content": "late"},
    ])
    assert out[1] == {"role": "tool", "tool_call_id": "abc", "content": "Skipped: no result."}
    assert out[2]["role"] == "user"
    assert out[3] == {"role": "user", "content": "Tool result (y):\nlate"}


# ---------------------------------------------------------------------------- client
def test_client_models_ctx_and_host_with_v1(fake_vllm):
    srv = fake_vllm(max_model_len=65536)
    c = OpenAIClient(srv.url + "/v1/")
    assert c.host == srv.url
    assert c.is_up()
    assert c.list_models() == [MODEL]
    assert c.model_details()[0]["quant"] == "64K ctx"
    assert c.model_ctx(MODEL) == 65536 and c.ctx_limit(MODEL) == 65536
    assert c.loaded_models() == [MODEL]
    c.load_model(MODEL, 8192)          # nothing to do for a server llmcmd doesn't run
    c.unload_model(MODEL)


def test_client_is_down_and_api_key(fake_vllm):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert not OpenAIClient(f"http://127.0.0.1:{port}").is_up(timeout=0.5)
    srv = fake_vllm(api_key="sekret")
    assert OpenAIClient(srv.url).is_up()               # asks for a key, but it is there
    with pytest.raises(OllamaError, match="asks for an API key"):
        OpenAIClient(srv.url).list_models()
    with pytest.raises(OllamaError, match="rejected the API key"):
        OpenAIClient(srv.url, api_key="wrong").list_models()
    assert OpenAIClient(srv.url, api_key="sekret").list_models() == [MODEL]
    assert srv.auth_headers[-1] == "Bearer sekret"


def test_chat_streams_text_tools_and_stats(fake_vllm):
    srv = fake_vllm(lambda req, n: {"content": "Hello there!", "reasoning": "hmm",
                                     "tool_calls": [("read_file", {"path": "src/main.c"})]})
    c = OpenAIClient(srv.url)
    tokens = []
    reply = c.chat(MODEL, [{"role": "user", "content": "hi"}], tools=[{"type": "function"}],
                   options={"num_ctx": 4096, "temperature": 0.2, "num_predict": 100}, on_token=tokens.append,
                   think="max")
    assert "".join(tokens) == "Hello there!" == reply["content"]
    assert reply["tool_calls"] == [{"id": "call0abcd", "function": {"name": "read_file",
                                                                    "arguments": {"path": "src/main.c"}}}]
    st = reply["_stats"]
    assert st["prompt_eval_count"] == 120 and st["eval_count"] == 12 and st["eval_duration"] > 0
    req = srv.requests[0]
    assert req["stream"] and req["stream_options"] == {"include_usage": True}
    assert req["tool_choice"] == "auto"
    assert req["temperature"] == 0.2 and req["max_tokens"] == 100 and "num_ctx" not in req
    assert req["chat_template_kwargs"] == {"enable_thinking": True} and req["reasoning_effort"] == "high"
    c.chat(MODEL, [{"role": "user", "content": "hi"}], think=False)
    assert srv.requests[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in srv.requests[1] and "tools" not in srv.requests[1]


def test_http_error_message(fake_vllm):
    srv = fake_vllm(lambda req, n: {"_error": (400, "bad things")})
    with pytest.raises(OllamaError, match="vLLM returned HTTP 400: bad things"):
        OpenAIClient(srv.url).chat(MODEL, [{"role": "user", "content": "x"}])


# ---------------------------------------------------------------------------- agent on vLLM
def test_agent_tool_loop_on_vllm(fake_vllm, workspace):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [("write_file", {"path": "hello.txt", "content": "hi\n"})]}
        assistant, tool = req["messages"][-2], req["messages"][-1]
        assert tool["role"] == "tool" and tool["tool_call_id"] == assistant["tool_calls"][0]["id"]
        assert isinstance(assistant["tool_calls"][0]["function"]["arguments"], str)
        return {"content": "Wrote it."}

    srv = fake_vllm(script, max_model_len=24576)
    agent, sink = make_agent(OpenAIClient(srv.url), workspace)
    assert agent.num_ctx == 24576 and agent.ctx_source == "the server's max-model-len"
    assert agent.ask("make hello.txt") == "Wrote it."
    assert (workspace / "hello.txt").read_text() == "hi\n"
    assert agent.stats["tokens_in"] == 240 and agent.stats["tokens_out"] == 24
    assert all(not any(k.startswith("_") for k in m) for m in srv.requests[1]["messages"])


def test_ctx_is_capped_at_the_servers_limit(fake_vllm, workspace):
    srv = fake_vllm(max_model_len=16384)
    agent, _ = make_agent(OpenAIClient(srv.url), workspace, num_ctx=262144)
    assert agent.num_ctx == 16384 and "server's limit" in agent.ctx_source
    agent.set_ctx(8192)
    assert agent.num_ctx == 8192


def test_too_long_prompt_shrinks_and_retries(fake_vllm, workspace):
    def script(req, n):
        if n == 0:
            return {"_error": (400, "This model's maximum context length is 16384 tokens. However, "
                                    "you requested 17000 tokens in the messages.")}
        return {"content": "fits now"}

    srv = fake_vllm(script, max_model_len=16384)
    agent, sink = make_agent(OpenAIClient(srv.url), workspace)
    assert agent.ask("hi") == "fits now"
    assert agent.num_ctx == int(16384 * 0.9)
    assert any("didn't fit" in e[1] for e in sink.events if e[0] == "notice")


def test_server_without_tool_calling_switches_to_text_tools(fake_vllm, workspace):
    def script(req, n):
        if "tools" in req:
            return {"_error": (400, '"auto" tool choice requires --enable-auto-tool-choice and '
                                    '--tool-call-parser to be set')}
        return {"content": "plain answer"}

    srv = fake_vllm(script)
    agent, _ = make_agent(OpenAIClient(srv.url), workspace)
    assert agent.ask("hi") == "plain answer"
    assert MODEL in agent.text_tool_models


def test_crash_on_a_server_llmcmd_does_not_run_repeats_the_request(fake_vllm, workspace):
    def script(req, n):
        if n == 0:
            return {"_error": (500, "EngineCore encountered an issue. See stack trace for the root cause.")}
        return {"content": "back"}

    srv = fake_vllm(script)
    agent, sink = make_agent(OpenAIClient(srv.url), workspace)
    agent.recover_delay = 0
    assert agent.ask("hi") == "back"
    notes = " ".join(e[1] for e in sink.events if e[0] == "notice")
    assert "vLLM crashed" in notes and "still answers" in notes
    assert agent.num_ctx == 32768             # memory is reserved at startup: no context cut


# ---------------------------------------------------------------------------- running vLLM
def test_parser_guesses():
    assert vllm_server.guess_parsers("Qwen/Qwen3-Coder-30B-A3B-Instruct") == ("qwen3_coder", None)
    assert vllm_server.guess_parsers("Qwen/Qwen3-32B") == ("hermes", "qwen3")
    assert vllm_server.guess_parsers("openai/gpt-oss-120b") == ("openai", "openai_gptoss")
    assert vllm_server.guess_parsers("meta-llama/Llama-3.3-70B-Instruct") == ("llama3_json", None)
    assert vllm_server.guess_parsers("mistralai/Devstral-Small-2507") == ("mistral", None)
    assert vllm_server.guess_parsers("zai-org/GLM-4.6") == ("glm45", "glm45")
    assert vllm_server.guess_parsers("some/unknown") == ("hermes", None)


def test_command_line(monkeypatch):
    monkeypatch.setenv("LLMCMD_VLLM", "/opt/vllm/bin/vllm")
    srv = vllm_server.VllmServer(OpenAIClient("http://localhost:8123"), api_key="k",
                                 extra_args=["--tool-call-parser", "qwen3_xml", "--tensor-parallel-size", "2"])
    cmd = srv.command("Qwen/Qwen3-32B", 131072)
    assert cmd[:7] == ["/opt/vllm/bin/vllm", "serve", "Qwen/Qwen3-32B", "--host", "127.0.0.1", "--port", "8123"]
    joined = " ".join(cmd)
    assert "--max-model-len 131072" in joined and "--enable-auto-tool-choice" in joined
    assert "--reasoning-parser qwen3" in joined and "--api-key k" in joined
    assert joined.count("--tool-call-parser") == 1 and cmd[-4:] == ["--tool-call-parser", "qwen3_xml",
                                                                    "--tensor-parallel-size", "2"]


@pytest.fixture
def vllm_home(tmp_path, monkeypatch):
    monkeypatch.setattr(vllm_server, "STATE_FILE", tmp_path / "vllm.json")
    monkeypatch.setattr(vllm_server, "LOG_FILE", tmp_path / "vllm.log")
    fake = Path(__file__).with_name("fake_vllm.py")
    monkeypatch.setenv("LLMCMD_VLLM", f"{sys.executable} {fake}")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    servers = []
    yield tmp_path, f"http://127.0.0.1:{port}", servers
    for srv in servers:
        srv.stop()


def test_start_restart_and_stop_a_vllm_server(vllm_home):
    tmp, url, cleanup = vllm_home
    said = []
    client = OpenAIClient(url)
    srv = vllm_server.VllmServer(client, say=said.append, wait=30)
    cleanup.append(srv)
    with pytest.raises(OllamaError, match="needs the model"):
        srv.ensure(None, None)
    assert srv.ensure(MODEL, 20480) is True
    assert client.is_up() and client.model_ctx(MODEL) == 20480 and srv.owns()
    state = json.loads((tmp / "vllm.json").read_text())
    assert state["model"] == MODEL and state["url"] == url and state["max_len"] == 20480
    assert "--enable-auto-tool-choice" in (tmp / "vllm.log").read_text()

    # it llmcmd runs it, so it has no fixed limit: a larger context restarts it
    assert client.ctx_limit(MODEL) is None
    pid = srv.pid
    client.load_model(MODEL, 16384)          # smaller: fits, no restart
    assert srv.pid == pid
    client.load_model(MODEL, 40960)
    assert srv.pid != pid and client.model_ctx(MODEL) == 40960
    client.load_model("Qwen/Qwen3-8B", None)  # another model
    assert client.list_models() == ["Qwen/Qwen3-8B"]

    # the next llmcmd takes it over
    other = vllm_server.VllmServer(OpenAIClient(url), say=said.append)
    assert other.owns() and other.model == "Qwen/Qwen3-8B"

    # crash recovery restarts it
    pid = srv.pid
    vllm_server.restart(client, "Qwen/Qwen3-8B", None, say=said.append)
    assert srv.pid != pid and client.is_up()

    assert vllm_server.stop_saved(say=said.append) is True
    assert not client.is_up(timeout=0.5) and not (tmp / "vllm.json").exists()
    assert any("Starting vLLM" in s for s in said) and any("vLLM is ready" in s for s in said)


def test_start_failure_shows_the_log(vllm_home):
    tmp, url, cleanup = vllm_home
    srv = vllm_server.VllmServer(OpenAIClient(url), extra_args=["--fail"], say=lambda s: None, wait=20)
    cleanup.append(srv)
    with pytest.raises(OllamaError, match="(?s)it exited.*not enough memory"):
        srv.ensure(MODEL, None)


def test_remote_or_no_start_is_left_alone(vllm_home):
    _, url, _ = vllm_home
    assert vllm_server.VllmServer(OpenAIClient(url)).ensure(MODEL, None, allow_start=False) is False
    assert vllm_server.VllmServer(OpenAIClient("http://10.255.255.1:8000")).ensure(MODEL, None) is False


# ---------------------------------------------------------------------------- hosts file
def test_hosts_file_vllm_server(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_KEY", "from-env")
    p = tmp_path / "hosts.toml"
    p.write_text('[servers.gpu]\ntype = "vllm"\nip = "10.0.0.5"\napi_key_env = "MY_KEY"\nmodel = "Qwen/Qwen3-32B"\n'
                 '[servers.box]\nip = "10.0.0.6"\n')
    cfg = hostcfg.load(p)
    gpu, box = cfg.server("gpu"), cfg.server("box")
    assert (gpu.type, gpu.port, gpu.api_key, gpu.url) == ("vllm", 8000, "from-env", "http://10.0.0.5:8000")
    assert (box.type, box.port) == ("ollama", 11434)
    p.write_text('[servers.x]\ntype = "tgi"\nip = "1.2.3.4"\n')
    with pytest.raises(hostcfg.ConfigError, match="use \"ollama\" or \"vllm\""):
        hostcfg.load(p)
