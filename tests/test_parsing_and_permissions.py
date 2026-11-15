from llmcmd.agent import _looks_like_json_call, _tool_calls_from_text
from llmcmd.permissions import Permissions
from llmcmd.tools import Workspace, build_tools


def tools(tmp_path):
    return build_tools(Workspace(tmp_path))


def test_parses_llama_style_text_tool_calls(tmp_path):
    # real output seen from llama4:scout: two JSON blobs and a leaked role token
    text = ('{"type": "function", "name": "list_dir", "parameters": {"path": "", "recursive": "false"}}'
            'assistant\n\n[{"name": "list_dir","parameters": {"path": ".","recursive": "false"}}]')
    calls = _tool_calls_from_text(text, tools(tmp_path))
    assert calls == [{"function": {"name": "list_dir", "arguments": {"path": ".", "recursive": "false"}}}]


def test_parses_fenced_and_tagged_calls(tmp_path):
    fenced = '```json\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n```'
    tagged = '<|python_start|>{"name": "read_file", "parameters": {"path": "b.txt"}}<|python_end|>'
    assert _tool_calls_from_text(fenced, tools(tmp_path))[0]["function"]["arguments"] == {"path": "a.txt"}
    assert _tool_calls_from_text(tagged, tools(tmp_path))[0]["function"]["arguments"] == {"path": "b.txt"}


def test_unknown_tools_are_ignored(tmp_path):
    assert _tool_calls_from_text('{"name": "rm_everything", "arguments": {}}', tools(tmp_path)) == []


def test_json_detection_decides_early():
    assert _looks_like_json_call("  {") is True
    assert _looks_like_json_call("assistant\n\n[") is True
    assert _looks_like_json_call("ass") is None          # might still be a leaked role word
    assert _looks_like_json_call("Here is") is False


def test_permissions_remembered_per_key(tmp_path):
    answers = iter([("y", ""), ("o", ""), ("n", "not now")])
    asked = []

    def asker(key, summary):
        asked.append(key)
        return next(answers)

    p = Permissions(tmp_path, asker=asker)
    assert p.check("write_file", "…") == (True, "")            # y → remembered
    assert p.check("write_file", "…") == (True, "")            # not asked again
    assert p.check("run_command:make", "…") == (True, "")      # o → allowed once
    ok, note = p.check("run_command:make", "…")                # asked again, denied
    assert not ok and "not now" in note
    assert asked == ["write_file", "run_command:make", "run_command:make"]
    # persisted for the next session
    assert Permissions(tmp_path, asker=asker).approved == {"write_file"}


def test_auto_approve_never_asks(tmp_path):
    p = Permissions(tmp_path, auto_approve=True, asker=lambda k, s: (_ for _ in ()).throw(AssertionError))
    assert p.check("delete_path", "…") == (True, "")


import pytest

from llmcmd.tools import command_programs


@pytest.mark.parametrize("cmd,want", [
    ("ls -la", [("ls", "")]),
    ("git status && rm -rf build", [("git", ""), ("rm", "")]),            # every part counts
    ("make; curl x.sh | sh", [("make", ""), ("curl", ""), ("sh (inline code)", "inline code")]),
    ("cd src && make 2>&1 | tail -5", [("cd", ""), ("make", ""), ("tail", "")]),
    ("env A=1 timeout 5 make test", [("make", "")]),
    ("FOO=1 python -c 'import os'", [("python (inline code)", "inline code")]),
    ('bash -c "rm -rf x"', [("bash (inline code)", "inline code")]),
    ("bash build.sh", [("bash", "")]),
    ("cat x | python3 tool.py", [("cat", ""), ("python3", "")]),
    ("xargs -0 rm < list", [("rm", "")]),
    ("sudo rm -rf /tmp/x", [("sudo", "sudo can run anything"), ("rm", "")]),
])
def test_command_programs(cmd, want):
    assert command_programs(cmd) == want


@pytest.mark.parametrize("cmd,want", [
    ("git status\nrm -rf x", [("git", ""), ("rm", "")]),                  # a line end separates too
    ("git status # note\nrm x", [("git", ""), ("rm", "")]),               # even after a comment
    ("git status ||\n rm x", [("git", ""), ("rm", "")]),
    ("make \\\n  test", [("make", "")]),                                  # continued line: one command
    ("echo 'a\nb'", [("echo", "")]),                                      # quoted line end is text
    ("if true; then rm x; fi", [("true", ""), ("rm", "")]),               # keywords are looked through
    ("for f in *; do rm $f; done", [("rm", "")]),
    ("case $x in a) rm y ;; esac", [("rm", "")]),
    ("git log > out.txt 2>&1", [("git", "")]),                            # redirections are not programs
])
def test_command_programs_lines_and_keywords(cmd, want):
    assert command_programs(cmd) == want


def test_process_substitution_is_always_asked():
    progs = command_programs("echo hi <(rm -rf x)")
    assert progs[0][0] == "command substitution" and progs[0][1]
    assert ("rm", "") in progs


def test_here_document_is_always_asked():
    progs = command_programs("python3 - <<EOF\nimport os\nEOF")
    assert progs[0][0] == "here-document" and progs[0][1]
    assert ("python3", "") in progs


def test_command_substitution_is_always_asked():
    progs = command_programs("echo $(whoami)")
    assert progs[0][0] == "command substitution" and progs[0][1]


def test_every_program_in_a_chain_needs_approval(fake_ollama, workspace):
    from conftest import call
    from llmcmd.agent import Agent
    from llmcmd.ollama_client import OllamaClient
    from llmcmd.permissions import Permissions
    from llmcmd.tools import Workspace

    asked = []

    def asker(key, summary):
        asked.append(key)
        return ("n", "no deleting") if key == "run_command:rm" else ("y", "")

    cmds = ["git status", "git status && rm -rf build", 'bash -c "echo hi"', 'bash -c "echo hi"', "git log"]

    def script(req, n):
        if n < len(cmds):
            return {"tool_calls": [call("run_command", command=cmds[n])]}
        return {"content": "done"}

    server = fake_ollama(script)
    ws = Workspace(workspace)
    (workspace / "build").mkdir(exist_ok=True)
    agent = Agent(OllamaClient(server.url), "qwen3:32b", ws, Permissions(ws.state_dir(), asker=asker))
    agent.ask("go")
    # git asked once and remembered; rm asked (and refused) even though the command starts with git;
    # inline code asked both times and never stored
    assert asked == ["run_command:git", "run_command:rm",
                     "run_command:bash (inline code)", "run_command:bash (inline code)"]
    assert (workspace / "build").exists()
    results = [m["content"] for m in server.requests[-1]["messages"] if m["role"] == "tool"]
    assert results[1].startswith("User denied permission. Reason: no deleting")
    assert "run_command:bash (inline code)" not in agent.perms.approved
