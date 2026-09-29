import threading
import time

import pytest

from llmcmd.tools import ToolError, Workspace, build_tools, call_tool, command_program


def test_paths_cannot_escape_the_workspace(workspace):
    ws = Workspace(workspace)
    for bad in ["../outside.txt", "/etc/passwd", "src/../../x", "~/.ssh/id_rsa"]:
        with pytest.raises(ToolError):
            ws.resolve(bad)
    assert ws.resolve("src/main.c") == workspace / "src" / "main.c"
    assert ws.resolve("") == workspace


def test_write_read_edit_roundtrip(workspace):
    ws = Workspace(workspace)
    assert "Created" in ws.write_file("pkg/new/hello.py", "print('hi')\nprint('hi')\n")
    out = ws.read_file("pkg/new/hello.py")
    assert "1| print('hi')" in out and "lines 1-2 of 2" in out
    with pytest.raises(ToolError, match="occurs 2 times"):
        ws.edit_file("pkg/new/hello.py", "print('hi')", "print('bye')")
    ws.edit_file("pkg/new/hello.py", "print('hi')", "print('bye')", replace_all=True)
    assert (workspace / "pkg/new/hello.py").read_text() == "print('bye')\nprint('bye')\n"


def test_read_file_has_no_size_cap(workspace):
    ws = Workspace(workspace)
    (workspace / "big.txt").write_text("".join(f"row {i}\n" for i in range(50_000)))
    out = ws.read_file("big.txt")
    assert "row 49999" in out and "truncated" not in out


def test_search_and_find_skip_git_and_build(workspace):
    ws = Workspace(workspace)
    hits = ws.search_text("TODO")
    assert "src/main.c:2:" in hits
    assert ".git" not in hits and "build" not in hits
    assert ws.find_files("*.c") == "src/main.c"


def test_search_has_no_result_cap(workspace):
    ws = Workspace(workspace)
    (workspace / "many.txt").write_text("needle\n" * 2000)
    assert ws.search_text("needle", path="many.txt").count("\n") == 1999


def test_delete_refuses_root(workspace):
    ws = Workspace(workspace)
    with pytest.raises(ToolError):
        ws.delete_path(".", recursive=True)


def test_run_command_captures_output_and_exit_code(workspace):
    ws = Workspace(workspace)
    out = ws.run_command("echo hello; echo oops >&2; exit 3")
    assert out.startswith("[exit code 3]")
    assert "hello" in out and "[stderr]" in out and "oops" in out


def test_run_command_is_cancellable(workspace):
    ws = Workspace(workspace)
    ws.cancel = threading.Event()
    threading.Timer(0.3, ws.cancel.set).start()
    t0 = time.monotonic()
    out = ws.run_command("echo started; sleep 30; echo never")
    assert time.monotonic() - t0 < 5
    assert "interrupted by user" in out and "never" not in out


def test_command_program_key():
    assert command_program("git status && rm -rf x") == "git"
    assert command_program("FOO=1 BAR=2 make -j8") == "make"
    assert command_program("/usr/bin/python3 -m pytest") == "python3"


def test_call_tool_coerces_small_model_mistakes(workspace):
    tools = build_tools(Workspace(workspace))
    # string booleans/integers, as some models send them
    out = call_tool(tools["list_dir"], {"path": "", "recursive": "false"})
    assert "src/" in out
    out = call_tool(tools["read_file"], {"path": "src/main.c", "start_line": "2", "end_line": "2"})
    assert "TODO" in out and "return" not in out
    with pytest.raises(ToolError, match="Missing required"):
        call_tool(tools["read_file"], {})
