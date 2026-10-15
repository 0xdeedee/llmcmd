"""The context size follows the model's own num_ctx unless the user sets one for llmcmd."""

import subprocess
import sys

import pytest

from llmcmd.agent import Agent
from llmcmd.ollama_client import OllamaClient
from llmcmd.permissions import Permissions
from llmcmd.tools import Workspace


def make_agent(url, root, model, num_ctx=None):
    ws = Workspace(root)
    return Agent(OllamaClient(url), model, ws, Permissions(ws.state_dir(), auto_approve=True), num_ctx=num_ctx)


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    monkeypatch.delenv("LLMCMD_CTX", raising=False)


def test_uses_modelfile_num_ctx_and_sends_it(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    server.modelfile_ctx = {"qwen3:32b": 40960}
    agent = make_agent(server.url, workspace, "qwen3:32b")
    assert (agent.num_ctx, agent.ctx_source) == (40960, "the model's num_ctx")
    agent.ask("hi")
    assert server.requests[0]["options"] == {"num_ctx": 40960}
    assert agent.stats["ctx_max"] == 40960


def test_switching_model_follows_the_new_model(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    server.modelfile_ctx = {"qwen3:32b": 40960}
    agent = make_agent(server.url, workspace, "qwen3:32b")
    agent.model = "gpt-oss:20b"                      # no num_ctx in its Modelfile
    assert (agent.num_ctx, agent.ctx_source) == (16384, "llmcmd's default")


def test_falls_back_to_ollama_context_length(fake_ollama, workspace, monkeypatch):
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "8192")
    server = fake_ollama(lambda req, n: {"content": "ok"})
    agent = make_agent(server.url, workspace, "gpt-oss:20b")
    assert (agent.num_ctx, agent.ctx_source) == (8192, "OLLAMA_CONTEXT_LENGTH")


def test_explicit_ctx_wins(fake_ollama, workspace):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    server.modelfile_ctx = {"qwen3:32b": 40960}
    agent = make_agent(server.url, workspace, "qwen3:32b", num_ctx=65536)
    agent.model = "gpt-oss:20b"
    assert agent.num_ctx == 65536
    agent.ask("hi")
    assert server.requests[0]["options"] == {"num_ctx": 65536}


@pytest.mark.parametrize("extra,env,want", [([], {}, 40960), (["--ctx", "20000"], {}, 20000),
                                            ([], {"LLMCMD_CTX": "12345"}, 12345)])
def test_cli_context_choice(fake_ollama, workspace, isolated_home, extra, env, want):
    server = fake_ollama(lambda req, n: {"content": "ok"})
    server.modelfile_ctx = {"qwen3:32b": 40960}
    import os
    e = dict(os.environ, HOME=str(isolated_home), **env)
    e.pop("OLLAMA_CONTEXT_LENGTH", None)
    if "LLMCMD_CTX" not in env:
        e.pop("LLMCMD_CTX", None)
    subprocess.run([sys.executable, "-m", "llmcmd", "--host", server.url, "-m", "qwen3:32b", "--once",
                    "--no-start", "-r", str(workspace), *extra, "hi"], env=e, check=True,
                   capture_output=True, timeout=60)
    assert server.requests[0]["options"] == {"num_ctx": want}


def test_ctx_remembered_with_the_command_is_used_at_startup(fake_ollama, workspace, isolated_home):
    import json
    import os
    server = fake_ollama(lambda req, n: {"content": "ok"})
    server.modelfile_ctx = {"qwen3:32b": 40960}
    (isolated_home / ".llmcmd").mkdir(exist_ok=True)
    (isolated_home / ".llmcmd" / "config.json").write_text(json.dumps({"ctx": 262144}))
    e = dict(os.environ, HOME=str(isolated_home))
    e.pop("LLMCMD_CTX", None)
    subprocess.run([sys.executable, "-m", "llmcmd", "--host", server.url, "-m", "qwen3:32b", "--once",
                    "--no-start", "-r", str(workspace), "hi"], env=e, check=True, capture_output=True, timeout=60)
    assert server.requests[0]["options"] == {"num_ctx": 262144}      # wins over the model's own 40960
