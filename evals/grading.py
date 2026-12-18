# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Grading for the kinds that aren't pass/fail on hidden tests (step 3 of the plan): a tests task by
the line coverage its tests reach, a review task by whether the critic named the planted bug (and
how many clearly false claims it made), a plan task by the judge against its rubric. The judge is
the judge role's model (gpt-oss), asked for JSON; its answers are parsed leniently."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

REPORT = Path("build/reports/jacoco/test/jacocoTestReport.xml")
FALSE_CLAIM_PENALTY = 0.25
CONTEXT_LIMIT = 40_000  # characters of a repo's CLAUDE.md a plan prompt carries
_LINE = re.compile(r"(?i)\b(?:lines?|L)\s*(\d+)(?:\s*[-–]\s*(\d+))?")
_JSON = re.compile(r"\{.*\}", re.S)


# ── tests ────────────────────────────────────────────────────────────────


def line_coverage(tree: Path, subject: str) -> float | None:
    """The line coverage JaCoCo reports for the class in subject (src/main/java/a/b/C.java), or
    None when the report or the class is missing."""
    report = tree / REPORT
    if not report.exists():
        return None
    name = subject.split("src/main/java/", 1)[-1].removesuffix(".java")
    root = ET.fromstring(_without_doctype(report.read_bytes()))
    for cls in root.iter("class"):
        if cls.get("name") == name:
            for counter in cls.findall("counter"):
                if counter.get("type") == "LINE":
                    missed, covered = int(counter.get("missed")), int(counter.get("covered"))
                    return covered / (missed + covered) if missed + covered else 1.0
    return None


def _without_doctype(xml: bytes) -> bytes:
    # JaCoCo's report names a DTD it doesn't ship; the parser would try to load it.
    return re.sub(rb"<!DOCTYPE[^>]*>", b"", xml)


def tests_score(passed: bool, coverage: float | None, minimum: float) -> tuple[float, bool]:
    """Score and pass for a tests task: nothing unless its tests pass; then the coverage reached,
    as a share of the minimum (capped at 1); passing at the minimum."""
    if not passed or coverage is None:
        return 0.0, False
    return round(min(coverage / minimum, 1.0), 3), coverage >= minimum


# ── review ───────────────────────────────────────────────────────────────


def review_prompt(path: str, text: str) -> str:
    """The critic's task, as git-agent asks its critics about the current file."""
    numbered = "\n".join(f"{i:4} {line}" for i, line in enumerate(text.splitlines(), 1))
    return (
        "You are a code reviewer focused on correctness. Review this file for bugs: logic errors,"
        " wrong conditions or boundaries, edge cases, null-safety. For each real problem give the"
        " line number, what is wrong and why it matters, as a numbered list. List only problems"
        " you are confident of; say 'None.' if there are none.\n\n"
        f"File: {path}\n\n{numbered}\n"
    )


def planted_line(text: str, replace: str) -> int:
    """The 1-based line where the planted text starts, or 0 when it isn't there."""
    at = text.find(replace)
    return text.count("\n", 0, at) + 1 if at >= 0 else 0


def names_bug(review: str, line: int, bug: str, slack: int = 3) -> bool:
    """Whether a review points at the planted bug: a cited line within slack of it, or the planted
    code quoted."""
    for m in _LINE.finditer(review):
        first = int(m.group(1))
        last = int(m.group(2) or first)
        if first - slack <= line <= last + slack:
            return True
    squash = lambda s: re.sub(r"\s+", "", s)  # noqa: E731
    return bool(bug.strip()) and squash(bug) in squash(review)


def review_judge_prompt(expected: str, review: str) -> str:
    return (
        "You grade a code review. The file had exactly one known bug, described here:\n\n"
        f"{expected}\n\nThe review:\n\n{review}\n\n"
        'Answer with JSON only: {"found": true or false (does the review identify that bug,'
        ' even in other words?), "false_claims": the number of the review\'s points that are'
        ' clearly wrong (not merely style or minor), "reason": one sentence}.'
    )


def review_score(found: bool, false_claims: int) -> float:
    """1 for finding the bug, less a quarter per clearly false claim; never below 0."""
    return round(max(0.0, (1.0 if found else 0.0) - FALSE_CLAIM_PENALTY * false_claims), 3)


# ── plan ─────────────────────────────────────────────────────────────────


def plan_prompt(instruction: str, context: dict[str, str]) -> str:
    parts = ["You are planning a change to an existing system. The change requested:", "",
             instruction.strip(), "", "What you know about the repository:"]
    for path, text in context.items():
        cut = text[:CONTEXT_LIMIT] + ("\n[…cut]" if len(text) > CONTEXT_LIMIT else "")
        parts += ["", f"=== {path} ===", cut]
    parts += ["", "Write the plan: the pieces of the system it touches, the order of the steps,"
              " what each step changes, how you would check it, and the risks. Be concrete."]
    return "\n".join(parts) + "\n"


def plan_judge_prompt(instruction: str, rubric: list[str], plan: str) -> str:
    items = "\n".join(f"{i}. {r}" for i, r in enumerate(rubric, 1))
    return (
        f"You grade a plan for this change request:\n\n{instruction}\n\n"
        f"A good plan covers these points (from what was actually done):\n\n{items}\n\n"
        f"The plan:\n\n{plan}\n\n"
        'Answer with JSON only: {"met": [the numbers of the points the plan covers, even in'
        ' other words], "reason": one sentence}.'
    )


def plan_score(met: list, rubric: list[str]) -> float:
    numbers = {int(n) for n in met if str(n).isdigit() and 1 <= int(n) <= len(rubric)}
    return round(len(numbers) / len(rubric), 3) if rubric else 0.0


# ── the judge's answers ──────────────────────────────────────────────────


def judge_json(text: str) -> dict:
    """The JSON object in a judge's answer (it may add prose or fences); {} when there is none."""
    match = _JSON.search(text)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}
