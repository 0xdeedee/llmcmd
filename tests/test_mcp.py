"""MCP: config, the stdio and HTTP transports, and MCP tools in the agent."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import call
from fake_mcp import FakeHttpMcp
from test_agent import RecordingSink

from llmcmd import cli, mcp
from llmcmd.agent import Agent
from llmcmd.ollama_client import OllamaClient
from llmcmd.permissions import Permissions
from llmcmd.tools import Workspace

FAKE = str(Path(__file__).with_name("fake_mcp.py"))


def stdio_cfg(**extra) -> dict:
    return dict({"command": sys.executable, "args": [FAKE]}, **extra)


@pytest.fixture(autouse=True)
def mcp_home(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp, "USER_CONFIG", tmp_path / "home-mcp.json")
    monkeypatch.setattr(mcp, "LOG_DIR", tmp_path / "mcp-logs")


@pytest.fixture
def managers():
    made = []

    def make(configs, root=None, start=True):
        m = mcp.McpManager(configs, root=root)
        made.append(m)
        if start:
            m.start()
        return m

    yield make
    for m in made:
        m.close()


# ---------------------------------------------------------------------------- config
def test_config_files_merge_expand_and_report(tmp_path, monkeypatch):
    monkeypatch.setenv("KICAD_TOKEN", "t0k")
    mcp.USER_CONFIG.write_text(json.dumps({"mcpServers": {
        "kicad": {"command": "kicad-mcp", "env": {"TOKEN": "${KICAD_TOKEN}", "X": "${NOPE:-dflt}"}},
        "web": {"url": "https://x/mcp"}}}))
    extra = tmp_path / "claude.json"
    extra.write_text(json.dumps({"servers": {"web": {"url": "https://y/mcp"}, "bad": {"args": []}}}))
    broken = tmp_path / "broken.json"
    broken.write_text("{nope")
    servers, problems = mcp.load_config([str(extra), str(broken), str(tmp_path / "missing.json")])
    assert servers["kicad"]["env"] == {"TOKEN": "t0k", "X": "dflt"}
    assert servers["web"]["url"] == "https://y/mcp"            # later files win
    assert "bad" not in servers
    assert any("neither" in p for p in problems) and any("not valid JSON" in p for p in problems)
    assert any("missing.json" in p for p in problems)


def test_known_config_names(tmp_path, monkeypatch):
    f = tmp_path / "claude_desktop_config.json"
    f.write_text(json.dumps({"mcpServers": {"kicad": stdio_cfg()}}))
    monkeypatch.setitem(mcp.KNOWN_CONFIGS, "claude-desktop", [tmp_path / "nothere.json", f])
    servers, problems = mcp.load_config(["claude-desktop"])
    assert list(servers) == ["kicad"] and not problems


# ---------------------------------------------------------------------------- stdio server
def test_stdio_server_tools_and_calls(managers, tmp_path):
    m = managers({"kicad": stdio_cfg()}, root=str(tmp_path))
    s = m.servers["kicad"]
    assert s.state == "ready", s.error
    assert [t["name"] for t in s.tools] == ["echo", "add_part", "slow", "fail", "picture", "roots", "grow"]
    assert s.info["name"] == "fake-kicad" and "Place parts" in s.instructions
    assert s.call("echo", {"text": "hi"}) == "echo: hi"
    assert s.call("add_part", {"lib_id": "Device:R", "x": 10}) == "added Device:R at 10"
    assert s.call("fail", {}) == "Error: no such symbol"
    assert s.call("picture", {}) == "[image image/png, 30 bytes, not shown]\nrendered"
    roots = json.loads(s.call("roots", {}))
    assert roots["roots"][0]["uri"] == tmp_path.as_uri()
    with pytest.raises(mcp.McpError, match="unknown tool"):
        s.call("nope", {})


def test_tools_become_llmcmd_tools(managers):
    m = managers({"kicad": stdio_cfg(autoApprove=["fail"], excludeTools=["slow"])})
    tools = {t.name: t for t in m.tools()}
    assert "kicad__slow" not in tools
    assert tools["kicad__echo"].kind == "read"            # readOnlyHint
    assert tools["kicad__fail"].kind == "read"            # autoApprove
    assert tools["kicad__add_part"].kind == "mcp"
    assert tools["kicad__add_part"].mcp == ("kicad", "add_part")
    params = tools["kicad__add_part"].parameters
    assert "$schema" not in params and params["required"] == ["lib_id"]
    assert tools["kicad__grow"].parameters == {"type": "object", "properties": {}}
    assert tools["kicad__echo"].description.startswith("[MCP kicad] Echo")
    trusted = managers({"k2": stdio_cfg(trust=True, tools=["add_part"])})
    assert [(t.name, t.kind) for t in trusted.tools()] == [("k2__add_part", "read")]


def test_interrupt_and_timeout(managers):
    m = managers({"kicad": stdio_cfg(), "quick": stdio_cfg(timeout=0.3)})
    cancel = threading.Event()
    m.cancel = cancel
    threading.Timer(0.3, cancel.set).start()
    t0 = time.monotonic()
    tool = {t.name: t for t in m.tools()}["kicad__slow"]
    with pytest.raises(mcp.McpError, match="Interrupted"):
        tool.func({})
    assert time.monotonic() - t0 < 2
    with pytest.raises(mcp.McpError, match="didn't answer tools/call within"):
        m.servers["quick"].call("slow", {})
    assert m.servers["kicad"].call("echo", {"text": "still fine"}) == "echo: still fine"


def test_failed_start_shows_the_log(managers):
    m = managers({"broken": {"command": sys.executable, "args": [FAKE, "--crash"], "startupTimeout": 5},
                  "missing": {"command": "/no/such/program"}})
    assert m.servers["broken"].state == "failed"
    assert "KiCad not found" in m.servers["broken"].error
    assert m.servers["missing"].state == "failed" and "can't start" in m.servers["missing"].error
    lines = "\n".join(m.status_lines())
    assert "broken: failed" in lines and m.tools() == []


def test_disabled_and_manual_servers(managers):
    m = managers({"off": stdio_cfg(disabled=True), "later": stdio_cfg(autostart=False)})
    assert m.servers["off"].state == "off" and m.servers["later"].state == "off"
    text = "\n".join(m.status_lines())
    assert "disabled in the config" in text and "/mcp on later" in text
    changed = []
    out = mcp.command(m, "on later", lambda: changed.append(1))
    assert "later: ready, 7 tools (1 without approval)" in out and changed
    assert "off. Its tools are gone" in mcp.command(m, "off later", lambda: None)
    assert "No MCP server" in mcp.command(m, "on nope", lambda: None)
    assert "Use:" in mcp.command(m, "start later", lambda: None)
    assert "switched off" in mcp.command(None, "", lambda: None)


def test_tool_list_changes(managers):
    m = managers({"kicad": stdio_cfg()})
    m.servers["kicad"].call("grow", {})
    for _ in range(50):
        if m.changed:
            break
        time.sleep(0.05)
    assert m.changed
    m.refresh()
    assert not m.changed and "kicad__new_tool" in {t.name for t in m.tools()}


def test_server_exit_fails_pending_calls(managers):
    m = managers({"kicad": stdio_cfg()})
    s = m.servers["kicad"]
    threading.Timer(0.3, s.transport.proc.kill).start()
    with pytest.raises(mcp.McpError, match="exited"):
        s.call("slow", {})
    time.sleep(0.2)
    assert s.state == "failed"


# ---------------------------------------------------------------------------- HTTP
@pytest.mark.parametrize("sse", [True, False])
def test_http_server(managers, sse):
    srv = FakeHttpMcp(token="sekret", sse=sse)
    try:
        m = managers({"web": {"url": srv.url, "headers": {"Authorization": "Bearer sekret"}}})
        s = m.servers["web"]
        assert s.state == "ready", s.error
        assert len(s.tools) == 7 and s.call("echo", {"text": "over http"}) == "echo: over http"
        assert srv.sessions[0] == "" and srv.sessions[-1] == "sess-42"   # the session id is sent back
        m.close()
        assert srv.deleted
        bad = managers({"web": {"url": srv.url, "startupTimeout": 5}})
        assert bad.servers["web"].state == "failed" and "HTTP 401" in bad.servers["web"].error
    finally:
        srv.close()


# ---------------------------------------------------------------------------- in the agent
def make_agent(server, root, asker):
    ws = Workspace(root)
    agent = Agent(OllamaClient(server.url), "qwen3:32b", ws, Permissions(ws.state_dir(), asker=asker),
                  sink=RecordingSink())
    return agent


def test_agent_uses_mcp_tools(fake_ollama, workspace, managers):
    asked = []

    def asker(key, summary):
        asked.append((key, summary))
        return ("n", "not now") if len(asked) > 1 else ("o", "")

    def script(req, n):
        names = [t["function"]["name"] for t in req["tools"]]
        assert "kicad__echo" in names and "read_file" in names
        assert "MCP servers:" in req["messages"][0]["content"]
        assert "Place parts before wiring" in req["messages"][0]["content"]
        if n == 0:
            return {"tool_calls": [call("kicad__echo", text="R1"),
                                   call("kicad__add_part", lib_id="Device:R", x=5),
                                   call("kicad__add_part", lib_id="Device:C")]}
        results = [m["content"] for m in req["messages"] if m["role"] == "tool"]
        return {"content": " | ".join(results)}

    agent = make_agent(fake_ollama(script), workspace, asker)
    agent.attach_mcp(managers({"kicad": stdio_cfg()}, root=str(workspace)))
    assert agent._mcp_tokens > 100
    reply = agent.ask("place a resistor")
    assert reply.startswith("echo: R1 | added Device:R at 5 | User denied permission.")
    assert [k for k, _ in asked] == ["mcp:kicad:add_part", "mcp:kicad:add_part"]
    assert "MCP kicad: add_part" in asked[0][1] and '"lib_id": "Device:R"' in asked[0][1]


def test_switching_a_server_off_removes_its_tools(fake_ollama, workspace, managers):
    agent = make_agent(fake_ollama(lambda req, n: {"content": "ok"}), workspace, lambda k, s: ("n", ""))
    m = managers({"kicad": stdio_cfg(), "other": stdio_cfg(tools=["echo"])})
    agent.attach_mcp(m)
    assert {"kicad__echo", "other__echo"} <= set(agent.tools)
    mcp.command(m, "off kicad", agent.sync_mcp)
    assert "kicad__echo" not in agent.tools and "other__echo" in agent.tools
    assert agent.messages[0]["content"].count("MCP servers:") == 1
    mcp.command(m, "off other", agent.sync_mcp)
    assert "MCP servers:" not in agent.messages[0]["content"] and agent._mcp_tokens == 0
    agent.reset()                                      # /clear keeps whatever is on
    mcp.command(m, "on kicad", agent.sync_mcp)
    agent.reset()
    assert "MCP servers:" in agent.messages[0]["content"]


def test_cli_starts_servers_from_config(fake_ollama, workspace, tmp_path, capsys):
    cfg = tmp_path / "servers.json"
    cfg.write_text(json.dumps({"mcpServers": {"kicad": stdio_cfg(trust=True)}}))

    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("kicad__add_part", lib_id="Device:LED")]}
        return {"content": "done: " + req["messages"][-1]["content"]}

    server = fake_ollama(script)
    base = ["--host", server.url, "--no-start", "-m", "qwen3:32b", "-r", str(workspace), "--once"]
    cli.main(base + ["--mcp-config", str(cfg), "add an LED"])
    out = capsys.readouterr().out
    assert "kicad: ready, 7 tools" in out and "done: added Device:LED at None" in out

    seen = []
    server2 = fake_ollama(lambda req, n: seen.append([t["function"]["name"] for t in req["tools"]]) or {"content": "x"})
    cli.main(["--host", server2.url, "--no-start", "-m", "qwen3:32b", "-r", str(workspace), "--once",
              "--mcp-config", str(cfg), "--no-mcp", "hi"])
    assert not any(n.startswith("kicad__") for n in seen[0])
