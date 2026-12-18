# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""evals.pipeline against a stand-in git-agent: a Python script started as the "java" command that
answers health and MCP like git-agent and pushes a proposal branch to the scratch repo."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from conftest import BUGGY, sh, task_toml

from evals import pipeline, runner, tasks

FAKE_GIT_AGENT = r'''
import json, os, subprocess, sys, tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
args = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
port = int(args["server.port"])
mode = os.environ.get("FAKE_MODE", "fix")
repo = next(v for k, v in args.items() if k.startswith("git-agent.repos.") and "build-logic" not in k)
records = args["git-agent.records.dir"]
if mode == "exit":
    sys.exit(3)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "id" not in body:
            self.send_response(202); self.end_headers(); return
        if body["method"] == "initialize":
            self.reply({"jsonrpc": "2.0", "id": body["id"], "result": {}}, sse=True)
            return
        if mode == "rpc-error":
            self.reply({"jsonrpc": "2.0", "id": body["id"], "error": {"message": "bad tool"}})
            return
        ref = body["params"]["arguments"]["ref"]
        branch = ref.split(":")[1]
        if mode == "fix":
            work = tempfile.mkdtemp()
            run = lambda *c: subprocess.run(c, cwd=work, check=True, capture_output=True)
            run("git", "clone", "-q", "-b", branch, repo[len("file://"):], "w")
            work = os.path.join(work, "w")
            open(os.path.join(work, "calc.py"), "w").write("def add(a, b):\n    return a + b\n")
            run("git", "-c", "user.email=g@a", "-c", "user.name=g", "commit", "-qam", "fix")
            run("git", "push", "-q", "origin", "HEAD:refs/heads/git-agent/fix-issue/" + branch + "/1")
            os.makedirs(os.path.join(records, "1-fix_issue-a"))
            json.dump({"totals": {"prompt_tokens": 900, "answer_tokens": 80}},
                      open(os.path.join(records, "1-fix_issue-a", "run.json"), "w"))
        text = "**Build check:** PASSED" if mode == "fix" else "nothing to change"
        self.reply({"jsonrpc": "2.0", "id": body["id"],
                    "result": {"content": [{"type": "text", "text": text}],
                               "isError": mode == "tool-error"}})
    def reply(self, msg, sse=False):
        data = json.dumps(msg).encode()
        if sse:
            data = b": keep-alive\n\nevent: message\ndata: " + data + b"\n\n"
        self.send_response(200)
        if sse:
            self.send_header("Content-Type", "text/event-stream")
        self.send_header("Mcp-Session-Id", "s1")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.fixture
def java(tmp_path):
    """A "java" that runs the stand-in, whatever jar it is given."""
    script = tmp_path / "fake_git_agent.py"
    script.write_text(FAKE_GIT_AGENT)
    launcher = tmp_path / "java"
    launcher.write_text(f"#!/bin/sh\nshift 2\nexec {sys.executable} {script} \"$@\"\n")
    launcher.chmod(0o755)
    jar = tmp_path / "git-agent.jar"
    jar.write_text("")
    return pipeline.Runner(jar, launcher)


def result_for(task):
    return runner.Result("r", task.id, task.kind, "pipeline", "m", 0.0, False, 0.0)


def planted(cache, **more):
    return tasks.parse(
        task_toml(cache, kind="pipeline", timeout=60, fix="", hidden_tests=[], **more)
        + '[[plant]]\nfile = "calc.py"\nfind = "a + b"\nreplace = "a - b"\n'
    )


def test_a_pipeline_run_grades_the_proposal_branch(cache, java, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "fix")
    task = tasks.parse(task_toml(cache, kind="pipeline", timeout=60))
    result = result_for(task)
    out = tmp_path / "out"

    java(task, cache["dir"], tmp_path / "root", out, result)

    assert result.passed and result.score == 1.0, result.grader
    assert result.grader.startswith("proposal git-agent/fix-issue/eval/calc-add/1; build check: PASSED")
    assert (result.prompt_tokens, result.output_tokens, result.files_changed) == (900, 80, 1)
    kept = out / "pipeline" / "calc-add.1"
    assert (kept / "report.md").read_text() == "**Build check:** PASSED"
    assert json.loads((kept / "run.json").read_text())["totals"]["prompt_tokens"] == 900


def test_a_planted_bug_is_committed_on_the_task_branch(cache, java, tmp_path, monkeypatch):
    # The fixture's base is the buggy commit; plant on the fix commit instead, which has a + b.
    monkeypatch.setenv("FAKE_MODE", "fix")
    task = planted(cache, base=cache["fix"], grade="python3 test_calc.py")
    root = tmp_path / "root"
    server, branch = pipeline.scratch_server(task, cache["dir"], root)
    shown = sh(server / "calc.git", "git", "show", f"{branch}:calc.py")
    assert shown == BUGGY and branch == "eval/calc-add"
    result = result_for(task)
    java(task, cache["dir"], tmp_path / "root2", tmp_path / "out", result)
    assert result.passed, result.grader


def test_nothing_pushed_or_failures_are_reported(cache, java, tmp_path, monkeypatch):
    task = tasks.parse(task_toml(cache, kind="pipeline", timeout=60))
    monkeypatch.setenv("FAKE_MODE", "nothing")
    result = result_for(task)
    java(task, cache["dir"], tmp_path / "a", tmp_path / "out", result)
    assert not result.passed and result.grader.startswith("git-agent pushed no proposal branch")
    assert result.prompt_tokens == 0
    for mode, message in (("tool-error", "fix_issue failed"), ("rpc-error", "bad tool"),
                          ("exit", "git-agent exited with 3")):
        monkeypatch.setenv("FAKE_MODE", mode)
        with pytest.raises(RuntimeError, match=message):
            java(task, cache["dir"], tmp_path / mode, tmp_path / "out", result_for(task))
    with pytest.raises(RuntimeError, match="no git-agent jar"):
        pipeline.Runner(tmp_path / "missing.jar")(task, cache["dir"], tmp_path / "x", tmp_path, result)


def test_waiting_for_start_gives_up(tmp_path):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with pytest.raises(RuntimeError, match="didn't start within 0.1s"):
            pipeline.wait_healthy(f"http://127.0.0.1:{pipeline.free_port()}", sleeper, 0.1)
    finally:
        sleeper.kill()


def test_settings_and_helpers(cache, tmp_path):
    task = tasks.parse(task_toml(cache, kind="pipeline"))
    server = tmp_path / "server"
    (server / "build-logic.git").mkdir(parents=True)
    args = pipeline.git_agent_args(task, server, tmp_path, 9999)
    assert "--server.port=9999" in args and "--git-agent.pulls.enabled=false" in args
    assert f"--git-agent.repos.calc=file://{server / 'calc.git'}" in args
    assert any(a.startswith("--git-agent.repos.build-logic=") for a in args)
    (server / "build-logic.git").rmdir()
    assert not any("build-logic" in a for a in pipeline.git_agent_args(task, server, tmp_path, 1))
    assert pipeline.record(tmp_path) == {}
    assert pipeline._build_line("x\n**Build check:** FAILED\n") == "FAILED"
    assert pipeline._build_line("none") == "not reported"
    assert pipeline.Runner().jar == pipeline.DEPLOYED_JAR


class _Blank(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()


def test_an_empty_mcp_answer_is_no_result():
    server = HTTPServer(("127.0.0.1", 0), _Blank)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert pipeline.Mcp(f"http://127.0.0.1:{server.server_port}/mcp").call("x", {}) == {}
    finally:
        server.shutdown()
