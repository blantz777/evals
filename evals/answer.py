# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""The prompt a coding task's model gets, and its answer turned back into files, cleaned the way
git-agent cleans a coder's answer (fences, stray tags, tool-call lines), so formatting debris
doesn't count against a model. PROMPT_VERSION changes whenever the prompt does: scores from two
versions aren't compared."""

from __future__ import annotations

import re

PROMPT_VERSION = 2  # 2 (evals#1): a task's notes are no longer in the prompt

_FILE = re.compile(r"^=== FILE: (.+?) ===\s*$", re.M)
_END = re.compile(r"^=== END ===\s*$", re.M)
_FENCE = re.compile(r"^```[\w+-]*\s*\n(.*?)\n```\s*$", re.S)
_TAG_LINE = re.compile(r"^\s*</?[a-zA-Z_][\w:-]*>\s*$")


def coding_prompt(instruction: str, files: dict[str, str], notes: str = "") -> str:
    """Asks for each file whole, between markers, like git-agent's per-file coder prompt."""
    parts = [
        "You are changing code in an existing repository.",
        "",
        "Task: " + instruction.strip(),
    ]
    if notes.strip():
        parts += ["", "Notes about this repository: " + notes.strip()]
    parts += [
        "",
        "The files you may change, as they are now:",
    ]
    for path, text in files.items():
        parts += ["", f"=== FILE: {path} ===", text.rstrip("\n"), "=== END ==="]
    parts += [
        "",
        "Answer with every file you change, whole, in the same form: a line '=== FILE: <path> ===',"
        " the complete new file, then '=== END ==='. Change only what the task needs. No other text.",
    ]
    return "\n".join(parts) + "\n"


def files_from(answer: str, allowed: tuple[str, ...]) -> dict[str, str]:
    """The files an answer gives, cleaned; only paths the task allows. An answer with no markers
    counts as the one allowed file when there is exactly one."""
    found: dict[str, str] = {}
    marks = list(_FILE.finditer(answer))
    if not marks and len(allowed) == 1:
        found[allowed[0]] = clean(answer)
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(answer)
        body = answer[mark.end() : end]
        stop = _END.search(body)
        if stop:
            body = body[: stop.start()]
        path = mark.group(1).strip().strip("`")
        if path in allowed:
            found[path] = clean(body)
    return {path: text for path, text in found.items() if text.strip()}


def clean(text: str) -> str:
    """A file's text without a surrounding markdown fence or tag-only lines at either end."""
    text = text.strip("\n")
    fenced = _FENCE.match(text.strip())
    if fenced:
        text = fenced.group(1)
    lines = text.split("\n")
    while lines and (not lines[0].strip() or _TAG_LINE.match(lines[0])):
        lines.pop(0)
    while lines and (not lines[-1].strip() or _TAG_LINE.match(lines[-1])):
        lines.pop()
    return "\n".join(lines) + "\n" if lines else ""
