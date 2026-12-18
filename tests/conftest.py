# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Fixtures: a tiny repo with a real bug and its fix commit, its bare cache, and a stub model."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from evals.config import Role
from evals.model import Reply

BUGGY = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
TEST = "from calc import add\nassert add(2, 3) == 5, 'add is wrong'\nprint('ok')\n"


def sh(cwd: Path, *args: str) -> str:
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def cache(tmp_path: Path) -> dict:
    """Bare caches of 'calc' (base: the bug; fix: the fix plus test_calc.py) and 'build-logic'."""
    src = tmp_path / "src" / "calc"
    src.mkdir(parents=True)
    sh(src, "git", "init", "-q", "-b", "master")
    sh(src, "git", "config", "user.email", "t@t")
    sh(src, "git", "config", "user.name", "t")
    (src / "calc.py").write_text(BUGGY)
    (src / "settings.gradle").write_text("includeBuild('../build-logic')\n")
    sh(src, "git", "add", ".")
    sh(src, "git", "commit", "-q", "-m", "base")
    base = sh(src, "git", "rev-parse", "HEAD").strip()
    (src / "calc.py").write_text(FIXED)
    (src / "test_calc.py").write_text(TEST)
    sh(src, "git", "add", ".")
    sh(src, "git", "commit", "-q", "-m", "fix add")
    fix = sh(src, "git", "rev-parse", "HEAD").strip()
    logic = tmp_path / "src" / "build-logic"
    logic.mkdir()
    sh(logic, "git", "init", "-q", "-b", "master")
    (logic / "README").write_text("conventions\n")
    sh(logic, "git", "add", ".")
    sh(logic, "git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x")
    repos = tmp_path / "repos"
    repos.mkdir()
    sh(repos, "git", "clone", "-q", "--bare", str(src), "calc.git")
    sh(repos, "git", "clone", "-q", "--bare", str(logic), "build-logic.git")
    return {"dir": repos, "base": base, "fix": fix}


@pytest.fixture
def role() -> Role:
    return Role("coder", "coder:27b", 32768, "http://router/ollama/ultra64/api/chat", False, 12000)


def stub(text: str, seen: list | None = None):
    """A model that always answers text, recording each prompt."""

    def ask(role: Role, prompt: str, model: str | None) -> Reply:
        if seen is not None:
            seen.append((role.name, model, prompt))
        return Reply(text, 120, 40, 1.5)

    return ask


def task_toml(cache: dict, **override) -> str:
    fields = {
        "id": "calc-add",
        "kind": "fix",
        "repo": "calc",
        "base": cache["base"],
        "fix": cache["fix"],
        "instruction": "add() subtracts; make it add.",
        "files": ["calc.py"],
        "hidden_tests": ["test_calc.py"],
        "grade": "python3 test_calc.py",
    }
    fields.update(override)
    lines = []
    for key, value in fields.items():
        if isinstance(value, list):
            lines.append(f"{key} = [{', '.join(repr(v).replace(chr(39), chr(34)) for v in value)}]")
        elif isinstance(value, int):
            lines.append(f"{key} = {value}")
        else:
            lines.append(f'{key} = "{value}"')
    return "\n".join(lines) + "\n"
