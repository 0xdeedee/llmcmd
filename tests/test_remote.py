"""Remote workspace over SSH, tested against an in-process SSH server (tests/sshserver.py)."""

import base64
import os
import threading
import time

import pytest

paramiko = pytest.importorskip("paramiko")

from conftest import call  # noqa: E402
from sshserver import SSHTestServer  # noqa: E402

from llmcmd import cli, remote  # noqa: E402
from llmcmd.agent import Agent  # noqa: E402
from llmcmd.config import SSHHost  # noqa: E402
from llmcmd.ollama_client import OllamaClient, OllamaError  # noqa: E402
from llmcmd.permissions import Permissions  # noqa: E402
from llmcmd.remote import RemoteError, connect  # noqa: E402
from llmcmd.tools import ToolError, Workspace  # noqa: E402

yes = lambda cfg, key_type, fp: True  # noqa: E731  (trust the test server's host key)


@pytest.fixture
def server(workspace):
    """An SSH server whose 'remote' project folder is the usual test workspace."""
    with SSHTestServer(workspace.parent) as srv:
        srv.project = workspace
        yield srv


def host(srv, **kw):
    base = dict(name="box", host="127.0.0.1", port=srv.port, username="tester", password="s3cret",
                root=str(srv.project))
    base.update(kw)
    return SSHHost(**base)


@pytest.fixture
def rws(server):
    fs = connect(host(server), confirm_host=yes)
    ws = Workspace(str(server.project), fs=fs)
    yield ws
    fs.close()


# ---------------------------------------------------------------------------- tools
def test_all_tools_work_on_the_remote_host(rws, server):
    proj = server.project
    assert rws.is_remote and rws.fs.label == f"tester@127.0.0.1:{server.port}"
    assert rws.list_dir(".").splitlines() == [".git/  (ignored)", "build/  (ignored)", "src/", "README.md  (7 B)"]
    assert rws.list_dir(".", recursive=True).splitlines() == ["README.md", "src/", "  main.c"]
    assert "2|     // TODO: blink" in rws.read_file("src/main.c")
    assert rws.find_files("*.c") == "src/main.c"
    assert rws.file_info("src/main.c").startswith("src/main.c: file, ")

    assert rws.write_file("docs/notes.md", "héllo ▸ wörld\n") == "Created docs/notes.md (18 bytes)"
    rws.write_file("docs/notes.md", "more\n", append=True)
    assert (proj / "docs/notes.md").read_text(encoding="utf-8") == "héllo ▸ wörld\nmore\n"
    rws.edit_file("docs/notes.md", "more", "less")
    assert (proj / "docs/notes.md").read_text(encoding="utf-8") == "héllo ▸ wörld\nless\n"
    rws.make_dir("a/b/c")
    rws.move_path("docs/notes.md", "a/b/renamed.md")
    assert (proj / "a/b/renamed.md").exists() and not (proj / "docs/notes.md").exists()
    rws.delete_path("a", recursive=True)
    assert not (proj / "a").exists()

    out = rws.run_command("echo hi; echo oops >&2; pwd; exit 3")
    assert out.startswith("[exit code 3]") and "hi" in out and "[stderr]\noops" in out
    assert str(proj) in out                       # ran in the remote project folder
    assert "src" in rws.run_command("ls", cwd=".") and "main.c" in rws.run_command("ls", cwd="src")


def test_sandbox_holds_on_the_remote_host(rws, server):
    outside = server.project.parent / "secret.txt"
    outside.write_text("top secret")
    os.symlink(outside, server.project / "link.txt")
    os.symlink(server.project.parent, server.project / "up")
    for bad in ["../secret.txt", str(outside), "~/x", "src/../../secret.txt", "link.txt", "up/secret.txt"]:
        with pytest.raises(ToolError, match="outside the workspace"):
            rws.resolve(bad)
    with pytest.raises(ToolError):
        rws.delete_path(".", recursive=True)
    # a file that doesn't exist yet still resolves inside the root
    assert str(rws.resolve("new/dir/file.txt")).endswith("/new/dir/file.txt")


def test_search_uses_grep_on_the_host_and_skips_ignored_folders(rws, server):
    server.commands.clear()
    assert rws.search_text("todo") == "src/main.c:2: // TODO: blink"      # case-insensitive by default
    assert any("grep" in c for c in server.commands)
    assert rws.search_text("todo", ignore_case=False) == "No matches."
    assert rws.search_text("TODO", glob="*.md") == "No matches."
    assert rws.search_text("blink", path="src/main.c") == "src/main.c:2: // TODO: blink"
    # regex searches use Python's regex engine (same results as locally), not grep
    server.commands.clear()
    assert rws.search_text(r"TODO:\s+\w+", regex=True) == "src/main.c:2: // TODO: blink"
    assert not any("grep" in c for c in server.commands)


def test_remote_results_match_local_results(rws, server):
    local = Workspace(server.project)
    for fn, args in [("list_dir", {}), ("list_dir", {"recursive": True}), ("find_files", {"pattern": "*"}),
                     ("read_file", {"path": "src/main.c"}), ("search_text", {"query": "TODO"}),
                     ("search_text", {"query": "int", "glob": "*.c"})]:
        assert getattr(rws, fn)(**args) == getattr(local, fn)(**args), (fn, args)


def test_cancel_kills_the_command_on_the_host(rws, server):
    rws.cancel = threading.Event()
    threading.Timer(0.5, rws.cancel.set).start()
    t0 = time.monotonic()
    out = rws.run_command("sleep 30 & echo $! > child.pid; echo started; wait; echo never")
    assert time.monotonic() - t0 < 6
    assert "interrupted by user" in out and "started" in out and "never" not in out
    child = int((server.project / "child.pid").read_text())
    for _ in range(40):                            # the remote child must be gone too
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("remote child process survived the interrupt")


def test_reconnects_after_the_connection_drops(rws, server):
    assert "main.c" in rws.list_dir("src")
    server.drop_connections()
    time.sleep(0.2)
    assert "main.c" in rws.list_dir("src")          # transparently logged in again
    assert rws.run_command("echo back").endswith("back")


# ---------------------------------------------------------------------------- connecting
def test_wrong_password_and_unreachable_host(server):
    with pytest.raises(RemoteError, match="wrong username or password"):
        connect(host(server, password="nope"), confirm_host=yes)
    with pytest.raises(RemoteError, match="Cannot reach"):
        connect(host(server, port=1), confirm_host=yes)


def test_unknown_host_key_must_be_confirmed_and_is_remembered(server):
    asked = []
    with pytest.raises(RemoteError, match="not trusted"):
        connect(host(server), confirm_host=lambda c, t, fp: asked.append(fp) or False)
    assert asked and asked[0].startswith("SHA256:")
    with pytest.raises(RemoteError, match="not trusted"):
        connect(host(server), confirm_host=None)                 # nobody to ask (e.g. a script)

    connect(host(server), confirm_host=yes).close()              # accepted once …
    assert remote.KNOWN_HOSTS.exists()
    never = lambda *a: (_ for _ in ()).throw(AssertionError("asked again"))  # noqa: E731
    connect(host(server), confirm_host=never).close()            # … and not asked again

    connect(host(server, name="other"), confirm_host=None).close()


def test_trust_new_host_setting_skips_the_question(server):
    connect(host(server, trust_new_host=True), confirm_host=None).close()


def test_changed_host_key_is_refused(server, workspace):
    connect(host(server), confirm_host=yes).close()
    port = server.port
    server.close()
    time.sleep(0.1)
    # a different machine answering on the same address and port
    with SSHTestServer(workspace.parent, port=port) as impostor:
        impostor.project = workspace
        with pytest.raises(RemoteError, match="CHANGED"):
            connect(host(impostor), confirm_host=yes)
        assert impostor.login_attempts == []      # the password was never sent to it


def test_asks_for_password_when_none_is_configured(server):
    prompts = []

    def ask(cfg):
        prompts.append(cfg.label)
        return "s3cret"

    fs = connect(host(server, password=None), confirm_host=yes, ask_password=ask)
    assert prompts == [f"tester@127.0.0.1:{server.port}"] and fs.is_dir(fs.path(str(server.project)))
    fs.close()
    with pytest.raises(RemoteError, match="cancelled"):
        connect(host(server, password=None), confirm_host=yes, ask_password=lambda cfg: None)


# ---------------------------------------------------------------------------- agent + CLI
def test_agent_works_on_the_remote_host(fake_ollama, rws, server, isolated_home):
    def script(req, n):
        if n == 0:
            assert "on remote host tester@127.0.0.1" in req["messages"][0]["content"]
            return {"tool_calls": [call("search_text", query="TODO")]}
        if n == 1:
            assert "src/main.c:2" in req["messages"][-1]["content"]
            return {"tool_calls": [call("write_file", path="TODO.md", content="- blink\n"),
                                   call("run_command", command="wc -l TODO.md")]}
        return {"content": "done"}

    ollama = fake_ollama(script)
    perms = Permissions(rws.state_dir(), auto_approve=True)
    agent = Agent(OllamaClient(ollama.url), "qwen3:32b", rws, perms)
    assert agent.ask("collect the TODOs") == "done"
    assert (server.project / "TODO.md").read_text() == "- blink\n"
    # approvals for a remote workspace are kept on this machine, not on the host
    assert str(rws.state_dir()).startswith(str(isolated_home / ".llmcmd" / "remotes"))
    assert not (server.project / ".llmcmd").exists()


def test_cli_with_remote_host_and_password_protected_server(fake_ollama, server, tmp_path, capsys):
    def script(req, n):
        if n == 0:
            return {"tool_calls": [call("write_file", path="hello.txt", content="from the model\n")]}
        return {"content": "Wrote hello.txt."}

    ollama = fake_ollama(script)
    ollama.require_auth = "Basic " + base64.b64encode(b"dee:pw2").decode()
    port = ollama.url.rsplit(":", 1)[1]
    cfg = tmp_path / "hosts.toml"
    cfg.write_text(f'''
[hosts.box]
ip = "127.0.0.1"
port = {server.port}
username = "tester"
password = "s3cret"
root = "{server.project}"
trust_new_host = true

[servers.gpu]
ip = "127.0.0.1"
port = {port}
username = "dee"
password = "pw2"
model = "qwen3:32b"
ctx = 4096
''')
    cfg.chmod(0o600)
    cli.main(["--config", str(cfg), "--remote", "box", "--server", "gpu", "--once", "-y", "say hello"])
    assert (server.project / "hello.txt").read_text() == "from the model\n"     # written on the "remote" host
    assert all(h == ollama.require_auth for h in ollama.auth_headers)            # every request logged in
    assert ollama.requests[0]["model"] == "qwen3:32b" and ollama.requests[0]["options"] == {"num_ctx": 4096}
    assert "Wrote hello.txt." in capsys.readouterr().out


def test_server_login_errors_are_explained(fake_ollama):
    ollama = fake_ollama(lambda req, n: {"content": "hi"})
    ollama.require_auth = "Basic " + base64.b64encode(b"dee:right").decode()
    with pytest.raises(OllamaError, match="asks for a username and password"):
        OllamaClient(ollama.url).list_models()
    with pytest.raises(OllamaError, match="username/password were rejected"):
        OllamaClient(ollama.url, auth=("dee", "wrong")).chat("m", [{"role": "user", "content": "x"}])
    assert OllamaClient(ollama.url, auth=("dee", "right")).list_models() == ["gpt-oss:20b", "qwen3:32b"]


def test_cli_lists_hosts_without_showing_passwords(tmp_path, capsys):
    cfg = tmp_path / "hosts.toml"
    cfg.write_text('[hosts.box]\nip = "10.0.0.9"\nusername = "u"\npassword = "hunter2"\n'
                   '[servers.gpu]\nip = "10.0.0.8"\nusername = "u"\npassword = "hunter3"\nhttps = true\n')
    cfg.chmod(0o600)
    cli.main(["--config", str(cfg), "--list-hosts"])
    out = capsys.readouterr().out
    assert "box" in out and "u@10.0.0.9" in out and "https://10.0.0.8:11434" in out
    assert "hunter2" not in out and "hunter3" not in out
