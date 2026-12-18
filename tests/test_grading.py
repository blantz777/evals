# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

import json

from conftest import FIXED, task_toml

from evals import grading, runner, tasks
from evals.config import Role
from evals.model import Reply

JUDGE = Role("judge", "gpt-oss:120b", 32768, "u", True, 4096)
CRITIC = Role("critic", "critic:35b", 32768, "u", False, 4096)
PLANNER = Role("planner", "plan:35b", 32768, "u", True, 8192)

REPORT = (
    '<?xml version="1.0"?><!DOCTYPE report PUBLIC "-//JACOCO//DTD Report 1.1//EN" "report.dtd">'
    '<report name="x"><package name="a/b"><class name="a/b/C">'
    '<counter type="INSTRUCTION" missed="1" covered="1"/><counter type="LINE" missed="1" covered="3"/>'
    '</class><class name="a/b/Empty"><counter type="LINE" missed="0" covered="0"/></class>'
    '<class name="a/b/NoLines"/></package></report>'
)


def answers(**by_role):
    """A model per role: each role's answer, recording the prompts."""
    seen = []

    def ask(role, prompt, model):
        seen.append((role.name, model, prompt))
        return Reply(by_role[role.name], 10, 5, 0.5)

    ask.seen = seen
    return ask


# ── pieces ──────────────────────────────────────────────────────────────


def test_line_coverage_from_jacocos_report(tmp_path):
    assert grading.line_coverage(tmp_path, "src/main/java/a/b/C.java") is None
    report = tmp_path / grading.REPORT
    report.parent.mkdir(parents=True)
    report.write_text(REPORT)
    assert grading.line_coverage(tmp_path, "src/main/java/a/b/C.java") == 0.75
    assert grading.line_coverage(tmp_path, "src/main/java/a/b/Empty.java") == 1.0
    assert grading.line_coverage(tmp_path, "src/main/java/a/b/NoLines.java") is None
    assert grading.line_coverage(tmp_path, "src/main/java/a/b/Gone.java") is None


def test_tests_score():
    assert grading.tests_score(False, 0.9, 0.8) == (0.0, False)
    assert grading.tests_score(True, None, 0.8) == (0.0, False)
    assert grading.tests_score(True, 0.4, 0.8) == (0.5, False)
    assert grading.tests_score(True, 0.9, 0.8) == (1.0, True)


def test_review_pieces():
    prompt = grading.review_prompt("a.py", "x = 1\ny = 2\n")
    assert "File: a.py" in prompt and "   2 y = 2" in prompt
    text = "a\nb\nreturn a - b\nc\n"
    assert grading.planted_line(text, "return a - b") == 3
    assert grading.planted_line(text, "zzz") == 0
    assert grading.names_bug("1. Line 5: wrong sign", 3, "")
    assert grading.names_bug("lines 10-12 look odd", 9, "")
    assert not grading.names_bug("line 20 is odd", 3, "")
    assert grading.names_bug("it says `return a-b`", 0, "return a - b")
    assert not grading.names_bug("looks fine", 0, "")
    judge = grading.review_judge_prompt("add subtracts", "1. bad")
    assert "add subtracts" in judge and '"found"' in judge
    assert grading.review_score(True, 0) == 1.0
    assert grading.review_score(True, 2) == 0.5
    assert grading.review_score(False, 1) == 0.0


def test_plan_pieces():
    prompt = grading.plan_prompt("Move it.", {"CLAUDE.md": "x" * (grading.CONTEXT_LIMIT + 5)})
    assert "Move it." in prompt and "=== CLAUDE.md ===" in prompt and "[…cut]" in prompt
    assert "[…cut]" not in grading.plan_prompt("Move it.", {"a": "short"})
    judge = grading.plan_judge_prompt("Move it.", ["one", "two"], "the plan")
    assert "1. one\n2. two" in judge and '"met"' in judge
    assert grading.plan_score([1, "2", 7, "x"], ["a", "b", "c", "d"]) == 0.5
    assert grading.plan_score([1], []) == 0.0


def test_judge_json_is_lenient():
    assert grading.judge_json('Sure.\n```json\n{"found": true}\n```') == {"found": True}
    assert grading.judge_json("no json") == {}
    assert grading.judge_json("{not json}") == {}
    assert grading.judge_json("[1, {2}]") == {}


# ── tasks of each kind, end to end ──────────────────────────────────────

REVIEW = '''id = "calc-review"
kind = "review"
repo = "calc"
base = "{fix}"
instruction = "Review it."
files = ["calc.py"]
grade = "judge"
expected = "add() multiplies instead of adding."
bug_find = "a * b"

[[plant]]
file = "calc.py"
find = "a + b"
replace = "a * b"
'''


def test_a_review_finds_the_planted_bug_by_line_or_by_the_judge(cache, tmp_path):
    task = tasks.parse(REVIEW.format(fix=cache["fix"]))
    opts = {"cache": cache["dir"], "work": tmp_path / "w"}

    cited = answers(critic="1. Line 2: it multiplies.", judge='{"found": true, "false_claims": 1}')
    r1 = runner.run_task(task, CRITIC, cited, "r", tmp_path / "o", judge=JUDGE, **opts)
    assert r1.passed and r1.score == 0.75 and "line 2; cited or quoted: True" in r1.grader
    critic_prompt = cited.seen[0][2]
    assert "   2     return a * b" in critic_prompt
    assert cited.seen[1][0] == "judge" and cited.seen[1][1] is None

    vague = answers(critic="It computes the wrong thing.", judge='{"found": true}')
    r2 = runner.run_task(task, CRITIC, vague, "r", tmp_path / "o", judge=JUDGE, model="cand", **opts)
    assert r2.passed and r2.score == 1.0 and r2.model == "cand"

    alone = runner.run_task(task, CRITIC, answers(critic="None."), "r", tmp_path / "o", **opts)
    assert not alone.passed and alone.score == 0.0 and alone.grader.endswith("not asked")


PLAN = '''id = "calc-plan"
kind = "plan"
repo = "calc"
base = "{fix}"
instruction = "Split calc into modules."
files = ["calc.py", "missing.md"]
grade = "judge"
rubric = ["a module per operation", "tests move with them", "a facade keeps imports working"]
'''


def test_a_plan_is_judged_against_its_rubric(cache, tmp_path):
    task = tasks.parse(PLAN.format(fix=cache["fix"]))
    opts = {"cache": cache["dir"], "work": tmp_path / "w"}

    ask = answers(planner="1. Make add.py.", judge='{"met": [1, 2], "reason": "no facade"}')
    result = runner.run_task(task, PLANNER, ask, "r", tmp_path / "o", judge=JUDGE, **opts)

    assert result.score == 0.667 and result.passed
    assert "=== calc.py ===" in ask.seen[0][2] and "missing.md" not in ask.seen[0][2]
    assert "3. a facade keeps imports working" in ask.seen[1][2]
    assert json.loads(result.grader.removeprefix("judge: "))["met"] == [1, 2]
    weak = answers(planner="?", judge="I can't tell.")
    assert not runner.run_task(task, PLANNER, weak, "r", tmp_path / "o", judge=JUDGE, **opts).passed


def test_a_tests_task_is_scored_by_the_coverage_its_tests_reach(cache, tmp_path):
    xml = tmp_path / "report.xml"
    xml.write_text(
        '<report><package name="p"><class name="calc.py">'
        '<counter type="LINE" missed="1" covered="9"/></class></package></report>'
    )
    grade = (
        f"mkdir -p build/reports/jacoco/test && cp {xml} build/reports/jacoco/test/"
        "jacocoTestReport.xml && python3 test_calc.py"
    )
    toml = task_toml(
        cache, id="calc-tests", kind="tests", base=cache["fix"],
        files=["test_calc.py", "calc.py"], grade=grade,
    ).replace('fix = "', 'old_fix = "') + 'subject = "calc.py"\nremove = ["test_calc.py"]\nmin_coverage = 0.8\n'
    task = tasks.parse(toml)
    test = "from calc import add\nassert add(1, 2) == 3\n"
    ask = answers(coder=f"=== FILE: test_calc.py ===\n{test}=== END ===\n"
                  f"=== FILE: calc.py ===\nbroken\n=== END ===\n")
    opts = {"cache": cache["dir"], "work": tmp_path / "w", "keep": True}

    result = runner.run_task(task, runner.Role("coder", "c", 1, "u", False, 1), ask, "r", tmp_path / "o", **opts)

    assert result.error == "" and result.passed and result.score == 1.0, result
    assert result.grader.startswith("coverage of calc.py: 90% (needs 80%)")
    # The old test was removed before the model saw the repo; it may change only the test.
    assert "assert add(2, 3) == 5" not in ask.seen[0][2]
    tree = tmp_path / "w" / "r" / "calc-tests" / "calc"
    assert (tree / "calc.py").read_text() == FIXED and result.files_changed == 1
    failing = answers(coder="=== FILE: test_calc.py ===\nassert False\n=== END ===\n")
    bad = runner.run_task(task, runner.Role("coder", "c", 1, "u", False, 1), failing, "r2", tmp_path / "o", **opts)
    assert not bad.passed and bad.score == 0.0
    assert bad.grader.startswith("coverage of calc.py: tests failed (needs 80%)")
