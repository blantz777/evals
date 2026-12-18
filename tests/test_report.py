# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

import json
from datetime import datetime

from evals import report


def row(task, passed, role="coder", model="coder:27b", score=None, kind="fix", error="", grader="ok"):
    return {"run": "", "task": task, "kind": kind, "role": role, "model": model,
            "score": float(passed) if score is None else score, "passed": passed, "seconds": 10.0,
            "model_seconds": 4.0, "prompt_tokens": 100, "output_tokens": 50, "files_changed": 1,
            "grader": grader, "error": error, "prompt_version": 1}


def write_run(results, name, rows, baseline=False):
    folder = results / name
    folder.mkdir(parents=True)
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if baseline:
        (folder / "BASELINE").write_text("x")


def test_runs_load_oldest_first_and_skip_trials(tmp_path):
    write_run(tmp_path, "20261122-020000", [row("a", True)])
    write_run(tmp_path, "20261121-020000", [row("a", False), row("r", True, role="critic")])
    write_run(tmp_path, "20261122-090000-cand:7b", [row("a", True, model="cand:7b")])
    write_run(tmp_path, "step3-try", [row("a", True)])
    (tmp_path / "20261123-020000").mkdir()
    (tmp_path / "20261124-020000").mkdir()
    (tmp_path / "20261124-020000" / "results.jsonl").write_text("\n")
    runs = report.load_runs(tmp_path)
    assert [r.id for r in runs] == ["20261121-020000", "20261122-020000", "20261122-090000-cand:7b"]
    assert runs[0].roles["coder"] == {
        "model": "coder:27b",
        "tasks": 1,
        "passed": 0,
        "score": 0.0,
        "repeats": 1,
        "spread": [0, 0],
        "sampling": "fixed",
    }
    assert runs[2].candidate == "cand:7b" and runs[0].role("nope") == {}
    assert report.load_runs(tmp_path / "missing") == []


def test_regressions_name_a_role_drop_and_a_broken_streak(tmp_path):
    for day in range(1, 7):
        write_run(tmp_path, f"202611{day:02}-020000",
                  [row(t, True) for t in ("a", "b", "c", "d")])
    write_run(tmp_path, "20261107-020000",
              [row("a", False), row("b", False), row("c", False), row("d", True)])
    runs = report.load_runs(tmp_path)
    drops = report.regressions(runs)
    assert drops[0] == "coder: 1 passed, the last 6 runs averaged 4.0"
    assert "a fails after passing 5 runs running" in drops
    assert report.regressions(runs[:1]) == [] and report.regressions(runs[:6]) == []


def test_the_page_shows_roles_tasks_slowest_and_candidates(tmp_path):
    write_run(tmp_path, "20261120-020000", [row("a", True), row("p", False, role="planner", score=0.5)],
              baseline=True)
    write_run(tmp_path, "20261121-020000",
              [row("a", False, error="RuntimeError: boom"), row("b", True, grader=""),
               row("p", True, role="planner", score=0.8, grader="judge: {}\nmore")])
    write_run(tmp_path, "20261121-090000-cand:7b", [row("a", True, model="cand:7b")])
    page = report.render(report.load_runs(tmp_path), datetime(2026, 11, 21, 9, 30))
    assert "Built 2026-11-21 09:30 from 3 run(s)" in page
    assert "Latest run <code>20261121-020000</code>" in page and "no regression" in page
    assert "<td>coder</td><td>coder:27b</td><td>1/2</td><td><b>0.50</b></td><td>1.00</td>" in page
    assert "<td>planner</td>" in page and "<td>0.50</td></tr>" in page  # its baseline
    assert "<span class=good>■</span><span class=bad>✕</span>" in page  # task a: passed, then error
    assert "RuntimeError: boom" in page and "judge: {}" in page
    assert "<span class=mut>·</span><span class=good>■</span>" in page  # task b: not run, passed
    assert "Slowest tasks" in page
    assert "<td>cand:7b</td><td>1/1</td><td>1.00</td><td>0.50</td>" in page
    assert "No runs yet." in report.render([])


def test_write_builds_the_page_and_logs_each_run_once(tmp_path):
    results, out, log = tmp_path / "results", tmp_path / "report", tmp_path / "results.log"
    assert report.write(results, out, log) == []
    assert not log.exists() and "No runs yet." in (out / "index.html").read_text()
    write_run(results, "20261121-020000", [row("a", True)])
    report.write(results, out, log)
    report.write(results, out, log)
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and lines[0].endswith("\t20261121-020000\tok\tcoder=1/1")


def test_main_rebuilds_and_marks_a_baseline(tmp_path, capsys):
    results = tmp_path / "results"
    write_run(results, "20261121-020000", [row("a", True)])
    assert report.main(["--results", str(results), "--report", str(tmp_path / "r")]) == 0
    assert "Report:" in capsys.readouterr().out
    assert report.main(["--results", str(results), "--report", str(tmp_path / "r"),
                        "--baseline", "20261121-020000"]) == 0
    assert (results / "20261121-020000" / "BASELINE").exists()
    assert report.main(["--results", str(results), "--baseline", "nope"]) == 2
    for day in range(1, 7):
        write_run(results, f"202611{day:02}-030000", [row("a", True), row("b", True), row("c", True)])
    write_run(results, "20261130-030000", [row("a", False), row("b", False), row("c", False)])
    report.main(["--results", str(results), "--report", str(tmp_path / "r")])
    assert "regressed: coder" in capsys.readouterr().out


def test_repeated_runs_show_rates_spread_and_compare_only_like_runs(tmp_path):
    def rows(results, sampling="production", version=2):
        out = []
        for task, passes in results.items():
            for n, p in enumerate(passes, 1):
                r = row(task, p)
                r.update(attempt=n, sampling=sampling, prompt_version=version)
                out.append(r)
        return out

    # Five fixed-sampling runs at version 1 where everything passed: not comparable with the
    # production runs that follow, so the drop below is no regression.
    for day in range(1, 6):
        write_run(tmp_path, f"202611{day:02}-020000", [row(t, True) for t in "abcde"])
    for day in range(6, 11):
        write_run(tmp_path, f"202611{day:02}-020000",
                  rows({"a": [True] * 3, "b": [True] * 3, "c": [True, False, True]}))
    write_run(tmp_path, "20261111-020000",
              rows({"a": [False] * 3, "b": [True, True, False], "c": [True, False, True]}))
    runs = report.load_runs(tmp_path)
    latest = runs[-1]
    assert latest.rate("b") == 2 / 3 and latest.rate("zz") is None
    assert latest.role("coder")["spread"] == [1, 2]
    assert latest.kind("coder") == ("production", 2)
    drops = report.regressions(runs)
    assert drops == ["a fails after passing 5 runs running"], drops
    page = report.render(runs, datetime(2026, 11, 11))
    assert "1.33/3 (1–2, 3 runs, production)" in page
    assert "◧" in page and "class=part" in page
    one = {"passed": 2, "tasks": 3, "sampling": "production"}
    assert report._passed_cell(one) == "2/3 (production)"
    assert report._passed_cell({"passed": 2, "tasks": 3}) == "2/3"
