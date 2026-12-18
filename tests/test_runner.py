# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

import json

from conftest import FIXED, stub, task_toml

from evals import runner, tasks


def answer_for(path: str, text: str) -> str:
    return f"=== FILE: {path} ===\n{text}=== END ===\n"


def test_a_right_fix_passes_on_the_hidden_tests(cache, role, tmp_path):
    task = tasks.parse(task_toml(cache))
    seen = []

    result = runner.run_task(
        task, role, stub(answer_for("calc.py", FIXED), seen), "r1", tmp_path / "out",
        cache=cache["dir"], work=tmp_path / "work",
    )

    assert result.passed and result.score == 1.0, result
    assert result.error == "" and result.files_changed == 1
    assert (result.prompt_tokens, result.output_tokens, result.model_seconds) == (120, 40, 1.5)
    assert "ok" in result.grader
    # The model saw the buggy file, never the hidden test.
    prompt = seen[0][2]
    assert "return a - b" in prompt and "test_calc" not in prompt
    assert (tmp_path / "out" / "answers" / "calc-add.txt").read_text().startswith("=== FILE")
    assert not (tmp_path / "work" / "r1" / "calc-add").exists()


def test_a_wrong_answer_fails_and_keep_leaves_the_clone(cache, role, tmp_path):
    task = tasks.parse(task_toml(cache))

    result = runner.run_task(
        task, role, stub("I think the code is fine."), "r2", tmp_path / "out",
        cache=cache["dir"], work=tmp_path / "work", keep=True,
    )

    assert not result.passed and result.score == 0.0
    assert "SyntaxError" in result.grader
    tree = tmp_path / "work" / "r2" / "calc-add" / "calc"
    # The single allowed file took the unmarked answer; the included build is beside the clone.
    assert (tree / "calc.py").read_text() == "I think the code is fine.\n"
    assert (tmp_path / "work" / "r2" / "calc-add" / "build-logic" / "README").exists()


def test_errors_are_the_tasks_result(cache, role, tmp_path):
    bad = tasks.parse(task_toml(cache, base="0" * 40))
    opts = {"cache": cache["dir"], "work": tmp_path / "work"}

    failed = runner.run_task(bad, role, stub(""), "r3", tmp_path / "out", **opts)

    assert failed.error.startswith("RuntimeError: git checkout") and not failed.passed


def test_a_grade_that_runs_too_long_fails(cache, role, tmp_path):
    task = tasks.parse(task_toml(cache, grade="sleep 5", timeout=1))

    result = runner.run_task(
        task, role, stub(FIXED), "r4", tmp_path / "out", cache=cache["dir"], work=tmp_path / "w"
    )

    assert not result.passed and result.grader == "timed out after 1s"


def test_a_run_records_each_task_and_a_summary(cache, role, tmp_path):
    good = tasks.parse(task_toml(cache))
    bad = tasks.parse(task_toml(cache, id="calc-later", kind="plan", role=""))
    critic = runner.Role("planner", "plan:35b", 32768, "u", False, 4096)
    out = tmp_path / "out"

    results = runner.run(
        [good, bad], {"coder": role, "planner": critic}, stub(answer_for("calc.py", FIXED)),
        "r5", out, cache=cache["dir"], work=tmp_path / "work",
    )

    assert [r.passed for r in results] == [True, False]
    lines = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    assert [l["task"] for l in lines] == ["calc-add", "calc-later"]
    assert lines[0]["prompt_version"] == 2 and lines[0]["attempt"] == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["run"] == "r5"
    assert summary["roles"]["coder"] == {
        "model": "coder:27b",
        "tasks": 1,
        "passed": 1,
        "score": 1.0,
        "repeats": 1,
        "spread": [1, 1],
        "sampling": "fixed",
    }
    assert summary["roles"]["planner"]["score"] == 0.0
    assert list(summary["errors"]) == ["calc-later#1"]
    assert runner.summary([]) == {"run": "", "roles": {}, "errors": {}}


def test_verify_wants_a_fail_without_the_fix_and_a_pass_with_it(cache, tmp_path):
    good = tasks.parse(task_toml(cache))
    always = tasks.parse(task_toml(cache, id="always", grade="true"))
    never = tasks.parse(task_toml(cache, id="never", grade="false"))
    gone = tasks.parse(task_toml(cache, id="gone", base="0" * 40))
    opts = {"cache": cache["dir"], "work": tmp_path / "work"}

    assert runner.verify(good, **opts) == (True, "fails without the fix, passes with it")
    assert runner.verify(always, **opts) == (False, "the grade passes without the fix")
    assert runner.verify(never, **opts)[1].startswith("the grade fails with the fix")
    assert runner.verify(gone, **opts)[1].startswith("git checkout")
    assert not (tmp_path / "work" / "verify" / "calc-add").exists()


def test_a_task_grades_on_the_jdk_it_names(cache, tmp_path, monkeypatch):
    jdks = tmp_path / "jdks"
    for name in ("21.0.3-x", "21.0.8-amzn", "25-amzn"):
        (jdks / name / "bin").mkdir(parents=True)
        (jdks / name / "bin" / "java").write_text("")
    (jdks / "17-nojava").mkdir()
    monkeypatch.setattr(runner, "JDKS", jdks)
    assert runner.java_home("21", jdks) == jdks / "21.0.8-amzn"
    try:
        runner.java_home("17", jdks)
    except RuntimeError as e:
        assert "no JDK 17" in str(e)
    else:
        raise AssertionError("expected no JDK 17")
    task = tasks.parse(task_toml(cache, java="25", grade="test $JAVA_HOME = " + str(jdks / "25-amzn")))
    tree = runner.workspace(task, cache["dir"], tmp_path / "w")
    ok, out = runner.grade(task, tree)
    assert ok, out


PLANTED = '''id = "calc-planted"
kind = "fix"
repo = "calc"
base = "{fix}"
instruction = "add() gives the wrong sum."
files = ["calc.py"]
grade = "python3 test_calc.py"

[[plant]]
file = "calc.py"
find = "a + b"
replace = "a * b"
'''


def test_a_planted_bug_is_made_before_the_model_sees_the_code(cache, role, tmp_path):
    task = tasks.parse(PLANTED.format(fix=cache["fix"]))
    seen = []
    opts = {"cache": cache["dir"], "work": tmp_path / "work"}

    fixed = runner.run_task(task, role, stub(answer_for("calc.py", FIXED), seen), "p", tmp_path / "o", **opts)
    left = runner.run_task(task, role, stub("=== FILE: other.py ===\nx\n=== END ===\n"), "p", tmp_path / "o", **opts)

    assert "return a * b" in seen[0][2]
    assert fixed.passed and not left.passed
    assert runner.verify(task, **opts) == (True, "fails without the fix, passes with it")


def test_a_plant_that_doesnt_match_once_is_an_error(cache, role, tmp_path):
    task = tasks.parse(PLANTED.format(fix=cache["fix"]).replace('find = "a + b"', 'find = "zzz"'))
    result = runner.run_task(task, role, stub(""), "p", tmp_path / "o", cache=cache["dir"], work=tmp_path / "w")
    assert "plant: 'zzz' occurs 0 times in calc.py" in result.error


def test_each_task_runs_repeat_times_and_its_own_repeats_wins(cache, role, tmp_path):
    good = tasks.parse(task_toml(cache))
    once = tasks.parse(task_toml(cache, id="calc-once", repeats=1))
    answers = iter(
        [answer_for("calc.py", FIXED), "wrong", answer_for("calc.py", FIXED), answer_for("calc.py", FIXED)]
    )
    out = tmp_path / "out"

    def ask(role, prompt, model):
        return runner.Reply(next(answers), 1, 1, 0.1)

    results = runner.run(
        [good, once], {"coder": role}, ask, "r6", out, repeat=3, cache=cache["dir"],
        work=tmp_path / "work", sampling="production",
    )

    assert [(r.task, r.attempt, r.passed) for r in results] == [
        ("calc-add", 1, True), ("calc-add", 2, False), ("calc-add", 3, True), ("calc-once", 1, True)
    ]
    assert {r.sampling for r in results} == {"production"}
    assert (out / "answers" / "calc-add.2.txt").read_text() == "wrong"
    coder = json.loads((out / "summary.json").read_text())["roles"]["coder"]
    assert coder["tasks"] == 2 and coder["passed"] == 1.67 and coder["repeats"] == 3
    assert coder["spread"] == [1, 2] and coder["sampling"] == "production"
    # Old rows (no attempt, no sampling) count as one fixed run each.
    old = runner.roles_of([{"role": "c", "task": "t", "model": "m", "passed": True, "score": 1.0}])
    assert old["c"]["spread"] == [1, 1] and old["c"]["sampling"] == "fixed"


def test_a_pipeline_task_needs_the_pipeline_runner(cache, role, tmp_path):
    task = tasks.parse(task_toml(cache, kind="pipeline"))
    seen = []

    failed = runner.run_task(task, role, stub(""), "r7", tmp_path / "out", cache=cache["dir"],
                             work=tmp_path / "w")
    done = runner.run_task(
        task, role, stub(""), "r7", tmp_path / "out", cache=cache["dir"], work=tmp_path / "w",
        pipeline=lambda *a: seen.append(a) or setattr(a[4], "passed", True),
    )

    assert failed.error.startswith("RuntimeError: pipeline tasks need git-agent")
    assert done.passed and done.role == "pipeline" and seen[0][0] is task
