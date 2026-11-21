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


def test_errors_and_unsupported_kinds_are_the_tasks_result(cache, role, tmp_path):
    bad = tasks.parse(task_toml(cache, base="0" * 40))
    later = tasks.parse(task_toml(cache, kind="tests"))
    opts = {"cache": cache["dir"], "work": tmp_path / "work"}

    failed = runner.run_task(bad, role, stub(""), "r3", tmp_path / "out", **opts)
    unsupported = runner.run_task(later, role, stub(""), "r3", tmp_path / "out", **opts)

    assert failed.error.startswith("RuntimeError: git checkout") and not failed.passed
    assert unsupported.error.startswith("NotImplementedError: tests tasks")


def test_a_grade_that_runs_too_long_fails(cache, role, tmp_path):
    task = tasks.parse(task_toml(cache, grade="sleep 5", timeout=1))

    result = runner.run_task(
        task, role, stub(FIXED), "r4", tmp_path / "out", cache=cache["dir"], work=tmp_path / "w"
    )

    assert not result.passed and result.grader == "timed out after 1s"


def test_a_run_records_each_task_and_a_summary(cache, role, tmp_path):
    good = tasks.parse(task_toml(cache))
    bad = tasks.parse(task_toml(cache, id="calc-later", kind="review", role=""))
    critic = runner.Role("critic", "critic:35b", 32768, "u", False, 4096)
    out = tmp_path / "out"

    results = runner.run(
        [good, bad], {"coder": role, "critic": critic}, stub(answer_for("calc.py", FIXED)),
        "r5", out, cache=cache["dir"], work=tmp_path / "work",
    )

    assert [r.passed for r in results] == [True, False]
    lines = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    assert [l["task"] for l in lines] == ["calc-add", "calc-later"]
    assert lines[0]["prompt_version"] == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["run"] == "r5"
    assert summary["roles"]["coder"] == {"model": "coder:27b", "tasks": 1, "passed": 1, "score": 1.0}
    assert summary["roles"]["critic"]["score"] == 0.0
    assert list(summary["errors"]) == ["calc-later"]
    assert runner.summary([]) == {"run": "", "roles": {}, "errors": {}}
