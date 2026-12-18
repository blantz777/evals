# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Pipeline tasks (evals#1): a task run through git-agent's own pipeline (a tool such as fix_issue:
its prompts, build check, retry and edit blocks), not one model call, so a git-agent change shows.

Each run starts a private git-agent from its jar (the deployed one by default) on a free port,
pointed only at scratch copies: the task's repo is a bare clone of git-agent's cache with the
task's branch (eval/<id>: the base commit, plus the planted bug as a commit), the pull-request
flow, app requests and pruning are off, and its workspace, run records and log are under the
task's scratch folder. Nothing it does reaches Forgejo or the real git-agent. The tool is called
over MCP like the router calls it; the proposal branch it pushes to the scratch repo is checked
out, the hidden tests added (mined tasks), and the task's grade run. The tokens and model time
come from git-agent's run record (git-agent#18), copied to the results folder with its report.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .runner import Result, git, grade, plant, workspace
from .tasks import Task

DEPLOYED_JAR = Path.home() / "ai-env" / "git-agent" / "git-agent-0.0.1-SNAPSHOT.jar"
JAVA = Path.home() / ".sdkman" / "candidates" / "java" / "current" / "bin" / "java"
START_TIMEOUT = 240


def free_port() -> int:
    """A port nothing listens on now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def scratch_server(task: Task, cache: Path, root: Path) -> tuple[Path, str]:
    """A bare copy of the task's repo (and of build-logic) with branch eval/<id> at the code the
    tool starts from; returns the server folder and the branch."""
    server = root / "server"
    server.mkdir(parents=True, exist_ok=True)
    bare = server / f"{task.repo}.git"
    git(server, "clone", "-q", "--bare", str(cache / f"{task.repo}.git"), bare.name)
    if (cache / "build-logic.git").exists() and task.repo != "build-logic":
        git(server, "clone", "-q", "--bare", str(cache / "build-logic.git"), "build-logic.git")
    branch = f"eval/{task.id}"
    if task.plant:
        tree = root / "plant"
        git(root, "clone", "-q", str(bare), tree.name)
        git(tree, "checkout", "-q", "-b", branch, task.base)
        plant(task, tree)
        git(tree, "-c", "user.email=evals@localhost", "-c", "user.name=evals", "commit", "-qam",
            "eval: the code to fix")
        git(tree, "push", "-q", "origin", branch)
    else:
        git(bare, "branch", branch, task.base)
    return server, branch


def git_agent_args(task: Task, server: Path, root: Path, port: int) -> list[str]:
    """git-agent's settings for a private run: only scratch repos, no PRs, no Forgejo."""
    args = [
        f"--server.port={port}",
        f"--git-agent.workspace={root / 'workspace'}",
        f"--git-agent.repos.{task.repo}=file://{server / (task.repo + '.git')}",
        "--git-agent.pulls.enabled=false",
        "--git-agent.pulls.review-issues=false",
        "--git-agent.apps.enabled=false",
        "--git-agent.prune.enabled=false",
        f"--git-agent.records.dir={root / 'records'}",
        f"--git-agent.log-file={root / 'git-agent.log'}",
        f"--git-agent.forgejo.token-file={root / 'no-token'}",
        f"--git-agent.ssh-key={root / 'no-key'}",
    ]
    if (server / "build-logic.git").exists():
        args.append(f"--git-agent.repos.build-logic=file://{server / 'build-logic.git'}")
    return args


class Mcp:
    """A minimal MCP client over Streamable HTTP: initialize, then tools/call."""

    def __init__(self, url: str):
        self.url = url
        self.session = ""
        self.next_id = 1

    def _post(self, body: dict, timeout: float) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            self.session = response.headers.get("Mcp-Session-Id") or self.session
            stream = "event-stream" in (response.headers.get("Content-Type") or "")
            text = response.read().decode()
        if not text.strip():
            return {}
        # An SSE answer (a long tool call, with ": keep-alive" comments while it runs) carries the
        # JSON-RPC message on its data: lines.
        if stream or not text.lstrip().startswith("{"):
            data = [l[5:].strip() for l in text.splitlines() if l.startswith("data:")]
            text = data[-1] if data else "{}"
        return json.loads(text)

    def call(self, method: str, params: dict, timeout: float = 60) -> dict:
        body = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}
        self.next_id += 1
        answer = self._post(body, timeout)
        if "error" in answer:
            raise RuntimeError(f"MCP {method}: {answer['error'].get('message', answer['error'])}")
        return answer.get("result", {})

    def start(self) -> None:
        self.call(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "evals", "version": "1"},
            },
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, 30)

    def tool(self, name: str, arguments: dict, timeout: float) -> str:
        result = self.call("tools/call", {"name": name, "arguments": arguments}, timeout)
        text = "\n".join(c.get("text", "") for c in result.get("content", []))
        if result.get("isError"):
            raise RuntimeError(f"{name} failed: {text[:500]}")
        return text


def wait_healthy(url: str, process: subprocess.Popen, timeout: float = START_TIMEOUT) -> None:
    """Waits for git-agent's /actuator/health to answer; raises when it exits or times out."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"git-agent exited with {process.returncode} while starting")
        try:
            with urllib.request.urlopen(url + "/actuator/health", timeout=5):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(2)
    raise RuntimeError(f"git-agent didn't start within {timeout}s")


def record(root: Path) -> dict:
    """The newest run record's run.json, or {} when git-agent wrote none."""
    folders = sorted(p for p in (root / "records").glob("*") if (p / "run.json").exists())
    return json.loads((folders[-1] / "run.json").read_text()) if folders else {}


class Runner:
    """Runs pipeline tasks against a git-agent jar; called by the runner as
    pipeline(task, cache, root, out, result)."""

    def __init__(self, jar: Path | None = None, java: Path | None = None):
        self.jar = jar or DEPLOYED_JAR
        self.java = java or JAVA

    def __call__(self, task: Task, cache: Path, root: Path, out: Path, result: Result) -> None:
        if not self.jar.exists():
            raise RuntimeError(f"no git-agent jar at {self.jar}")
        server, branch = scratch_server(task, cache, root)
        port = free_port()
        log = (root / "git-agent.out").open("w")
        process = subprocess.Popen(
            [str(self.java), "-jar", str(self.jar), *git_agent_args(task, server, root, port)],
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
        try:
            base = f"http://127.0.0.1:{port}"
            wait_healthy(base, process)
            mcp = Mcp(base + "/mcp")
            mcp.start()
            started = time.monotonic()
            report = mcp.tool(
                task.tool,
                {"ref": f"{task.repo}:{branch}:{task.files[0]}", "description": task.instruction},
                timeout=task.timeout,
            )
            result.model_seconds = round(time.monotonic() - started, 1)
        finally:
            process.terminate()
            try:
                process.wait(30)
            except subprocess.TimeoutExpired:
                process.kill()
            log.close()
        self._grade(task, server, branch, root, out, result, report)

    @staticmethod
    def _grade(
        task: Task, server: Path, branch: str, root: Path, out: Path, result: Result, report: str
    ) -> None:
        kept = out / "pipeline" / f"{task.id}.{result.attempt}"
        kept.mkdir(parents=True, exist_ok=True)
        (kept / "report.md").write_text(report)
        run = record(root)
        if run:
            (kept / "run.json").write_text(json.dumps(run, indent=2) + "\n")
            totals = run.get("totals", {})
            result.prompt_tokens = int(totals.get("prompt_tokens", 0))
            result.output_tokens = int(totals.get("answer_tokens", 0))
        bare = server / f"{task.repo}.git"
        proposals = git(
            bare, "for-each-ref", "--format=%(refname:short)", "refs/heads/git-agent/"
        ).split()
        if not proposals:
            result.grader = "git-agent pushed no proposal branch:\n" + report[:1500]
            return
        tree = workspace(dataclasses.replace(task, base="origin/" + proposals[-1]), server, root / "grade")
        result.files_changed = len(
            git(tree, "diff", "--name-only", f"origin/{branch}", "HEAD").split()
        )
        if task.fix and task.hidden_tests:
            git(tree, "checkout", "-q", task.fix, "--", *task.hidden_tests)
        passed, result.grader = grade(task, tree)
        result.passed, result.score = passed, 1.0 if passed else 0.0
        result.grader = f"proposal {proposals[-1]}; build check: {_build_line(report)}\n" + result.grader
        shutil.rmtree(root / "grade", ignore_errors=True)


def _build_line(report: str) -> str:
    """The report's **Build check:** verdict, or "not reported"."""
    for line in report.splitlines():
        if "Build check:" in line:
            return line.split("Build check:", 1)[1].strip(" *")
    return "not reported"
