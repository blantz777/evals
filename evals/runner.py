"""Runs tasks: a scratch clone at the task's base commit, the model's answer applied, the hidden
tests added, the grade command run, one result recorded per task."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from . import answer
from .config import Role
from .model import Reply
from .tasks import Task

# git-agent's bare caches: one fetch per repo already happens there, so a run needs no network.
DEFAULT_CACHE = Path.home() / "ai-env" / "git-agent-workspace" / "repos"
DEFAULT_WORK = Path.home() / "ai-env" / "evals" / "work"
GRADER_TAIL = 25
_INCLUDED = re.compile(r"includeBuild\s*\(?\s*['\"]\.\./([\w.-]+)['\"]")

Ask = Callable[[Role, str, str | None], Reply]


@dataclass
class Result:
    """One task's outcome, one JSON line in results.jsonl."""

    run: str
    task: str
    kind: str
    role: str
    model: str
    score: float
    passed: bool
    seconds: float
    model_seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    files_changed: int = 0
    grader: str = ""
    error: str = ""
    prompt_version: int = answer.PROMPT_VERSION


def git(cwd: Path, *args: str) -> str:
    """Runs git; raises with its message on failure."""
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout


def workspace(task: Task, cache: Path, root: Path) -> Path:
    """A clone of the task's repo at its base commit, with any build it includes from a sibling
    folder (includeBuild '../build-logic') cloned beside it at master."""
    root.mkdir(parents=True, exist_ok=True)
    tree = root / task.repo
    git(root, "clone", "-q", "--no-checkout", str(cache / f"{task.repo}.git"), task.repo)
    git(tree, "checkout", "-q", "--detach", task.base)
    for settings in list(tree.glob("settings.gradle*")):
        for name in _INCLUDED.findall(settings.read_text()):
            if not (root / name).exists() and (cache / f"{name}.git").exists():
                git(root, "clone", "-q", str(cache / f"{name}.git"), name)
    return tree


JDKS = Path.home() / ".sdkman" / "candidates" / "java"


def java_home(version: str, jdks: Path | None = None) -> Path:
    """The installed JDK for a version ("21" → 21.0.8-amzn); raises if none is installed."""
    jdks = jdks or JDKS
    found = sorted(p for p in jdks.glob(f"{version}*") if (p / "bin" / "java").exists())
    if not found:
        raise RuntimeError(f"no JDK {version} in {jdks}")
    return found[-1]


def plant(task: Task, tree: Path) -> None:
    """Makes the task's planted edits; each find must occur exactly once in its file."""
    for edit in task.plant:
        path = tree / edit["file"]
        text = path.read_text()
        if text.count(edit["find"]) != 1:
            raise RuntimeError(
                f"plant: {edit['find']!r} occurs {text.count(edit['find'])} times in {edit['file']}"
            )
        path.write_text(text.replace(edit["find"], edit.get("replace", "")))


def grade(task: Task, tree: Path) -> tuple[bool, str]:
    """Runs the task's grade command, on its JDK when it names one; passes on exit 0. Returns the
    end of its output."""
    env = None
    if task.java:
        home = java_home(task.java)
        env = {**os.environ, "JAVA_HOME": str(home), "PATH": f"{home}/bin:{os.environ['PATH']}"}
    try:
        done = subprocess.run(
            task.grade, shell=True, cwd=tree, capture_output=True, text=True, timeout=task.timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {task.timeout}s"
    lines = (done.stdout + done.stderr).strip().splitlines()
    return done.returncode == 0, "\n".join(lines[-GRADER_TAIL:])


def run_task(
    task: Task,
    role: Role,
    ask: Ask,
    run_id: str,
    out: Path,
    cache: Path = DEFAULT_CACHE,
    work: Path = DEFAULT_WORK,
    model: str | None = None,
    keep: bool = False,
) -> Result:
    """One task end to end. A failure anywhere is recorded as the result's error, scored 0."""
    start = time.monotonic()
    result = Result(run_id, task.id, task.kind, role.name, model or role.model, 0.0, False, 0.0)
    root = work / run_id / task.id
    try:
        if task.kind not in ("fix", "feature"):
            raise NotImplementedError(f"{task.kind} tasks are graded from step 3 of the plan")
        tree = workspace(task, cache, root)
        plant(task, tree)
        current = {p: (tree / p).read_text() if (tree / p).exists() else "" for p in task.files}
        reply = ask(role, answer.coding_prompt(task.instruction, current, task.notes), model)
        result.model_seconds = reply.seconds
        result.prompt_tokens = reply.prompt_tokens
        result.output_tokens = reply.output_tokens
        (out / "answers").mkdir(parents=True, exist_ok=True)
        (out / "answers" / f"{task.id}.txt").write_text(reply.text)
        changed = answer.files_from(reply.text, task.files)
        for path, text in changed.items():
            (tree / path).parent.mkdir(parents=True, exist_ok=True)
            (tree / path).write_text(text)
        result.files_changed = len(changed)
        if task.fix and task.hidden_tests:
            # The fix commit's tests, after the model's change: it never sees them.
            git(tree, "checkout", "-q", task.fix, "--", *task.hidden_tests)
        result.passed, result.grader = grade(task, tree)
        result.score = 1.0 if result.passed else 0.0
    except Exception as e:  # noqa: BLE001 - every failure is the task's result, never the run's
        result.error = f"{type(e).__name__}: {e}"
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
    result.seconds = round(time.monotonic() - start, 1)
    return result


def verify(task: Task, cache: Path = DEFAULT_CACHE, work: Path = DEFAULT_WORK) -> tuple[bool, str]:
    """Whether a fix or feature task is sound: its grade fails on the code the model gets and
    passes on the right code. Mined: with the hidden tests added, at the base commit, then with the
    fix commit's files. Planted: with the bug, then at base. Returns the verdict and why."""
    root = work / "verify" / task.id
    try:
        tree = workspace(task, cache, root)
        if task.plant:
            plant(task, tree)
        else:
            git(tree, "checkout", "-q", task.fix, "--", *task.hidden_tests)
        before, before_out = grade(task, tree)
        if task.plant:
            git(tree, "checkout", "-q", "--", *{e["file"] for e in task.plant})
        else:
            git(tree, "checkout", "-q", task.fix, "--", *task.files)
        after, after_out = grade(task, tree)
    except RuntimeError as e:
        return False, str(e)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    if before:
        return False, "the grade passes without the fix"
    if not after:
        return False, "the grade fails with the fix:\n" + after_out
    return True, "fails without the fix, passes with it"


def run(
    tasks: list[Task],
    roles: dict[str, Role],
    ask: Ask,
    run_id: str,
    out: Path,
    **options,
) -> list[Result]:
    """Every task in order; results.jsonl grows as each finishes, summary.json at the end."""
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for task in tasks:
        result = run_task(task, roles[task.model_role], ask, run_id, out, **options)
        results.append(result)
        with (out / "results.jsonl").open("a") as f:
            f.write(json.dumps(asdict(result)) + "\n")
    (out / "summary.json").write_text(json.dumps(summary(results), indent=2) + "\n")
    return results


def summary(results: list[Result]) -> dict:
    """Per role: tasks, passed, mean score; plus the run's errors."""
    by_role: dict[str, dict] = {}
    for r in results:
        s = by_role.setdefault(r.role, {"model": r.model, "tasks": 0, "passed": 0, "score": 0.0})
        s["tasks"] += 1
        s["passed"] += int(r.passed)
        s["score"] += r.score
    for s in by_role.values():
        s["score"] = round(s["score"] / s["tasks"], 3)
    return {
        "run": results[0].run if results else "",
        "roles": by_role,
        "errors": {r.task: r.error for r in results if r.error},
    }
