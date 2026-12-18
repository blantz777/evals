# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Eval tasks: one TOML file each under tasks/<kind>/<id>.toml, fixed so a task reruns the same way
forever: the repo and commits, the instruction, the files the model may change, how it's graded."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

KINDS = ("fix", "feature", "tests", "review", "plan", "pipeline")
ROLE_OF = {
    "fix": "coder",
    "feature": "coder",
    "tests": "coder",
    "review": "critic",
    "plan": "planner",
    "pipeline": "coder",
}
TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"


@dataclass(frozen=True)
class Task:
    """One task.

    base: the commit the model starts from. fix: the commit whose hidden_tests grade it (fix and
    feature tasks). files: what the model sees and may rewrite. grade: the shell command run in the
    workspace after its answer (and the hidden tests) are in place; exit 0 passes.
    """

    id: str
    kind: str
    repo: str
    base: str
    instruction: str
    files: tuple[str, ...]
    grade: str
    fix: str = ""
    hidden_tests: tuple[str, ...] = ()
    timeout: int = 900
    java: str = ""  # the JDK the grade runs on ("21", "25"), for commits older than today's JDK
    # A planted bug: edits made on top of base before the model sees the code, each {file, find,
    # replace} with find occurring once. The repo's own tests at base then grade the task.
    plant: tuple[dict, ...] = ()
    role: str = ""
    notes: str = ""  # for people reading the task; never shown to the model (it can name the bug)
    repeats: int = 0  # runs of this task per eval run; 0: the run's --repeat
    tool: str = "fix_issue"  # a pipeline task's git-agent tool
    extra: dict = field(default_factory=dict, compare=False)

    @property
    def model_role(self) -> str:
        return self.role or ROLE_OF[self.kind]


def parse(text: str, source: str = "<task>") -> Task:
    """A task from its TOML, checked; raises ValueError naming what's wrong."""
    data = tomllib.loads(text)
    missing = [k for k in ("id", "kind", "repo", "base", "instruction", "files", "grade") if not data.get(k)]
    if missing:
        raise ValueError(f"{source}: missing {', '.join(missing)}")
    if data["kind"] not in KINDS:
        raise ValueError(f"{source}: kind must be one of {', '.join(KINDS)}")
    if data["kind"] in ("fix", "feature", "pipeline") and not (
        (data.get("fix") and data.get("hidden_tests")) or data.get("plant")
    ):
        raise ValueError(f"{source}: a {data['kind']} task needs fix and hidden_tests, or plant")
    for edit in data.get("plant", []):
        if not (isinstance(edit, dict) and edit.get("file") and edit.get("find")):
            raise ValueError(f"{source}: each plant needs file and find (and replace)")
    known = {f for f in Task.__dataclass_fields__ if f != "extra"}
    return Task(
        **{k: (tuple(v) if isinstance(v, list) else v) for k, v in data.items() if k in known},
        extra={k: v for k, v in data.items() if k not in known},
    )


def load(directory: Path = TASKS_DIR, kinds: tuple[str, ...] = KINDS) -> list[Task]:
    """Every task of the kinds, by id; ids must be unique."""
    tasks = []
    for kind in kinds:
        for path in sorted((directory / kind).glob("*.toml")):
            tasks.append(parse(path.read_text(), str(path)))
    ids = [t.id for t in tasks]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate task ids: {', '.join(dupes)}")
    return sorted(tasks, key=lambda t: t.id)
