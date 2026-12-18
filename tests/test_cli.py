# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

import json

import pytest
from conftest import FIXED, stub, task_toml

from evals import cli


@pytest.fixture
def setup(cache, tmp_path, monkeypatch):
    tasks_dir = tmp_path / "tasks"
    (tasks_dir / "fix").mkdir(parents=True)
    (tasks_dir / "fix" / "calc-add.toml").write_text(task_toml(cache))
    (tasks_dir / "fix" / "calc-two.toml").write_text(task_toml(cache, id="calc-two"))
    props = tmp_path / "cluster.properties"
    props.write_text(
        "cluster.ollama.ultra64.url=http://u64\ncluster.ollama.m2max.url=http://m2\n"
        "cluster.ollama.ultra128.url=http://u128\ncluster.model.code=coder:27b\n"
        "cluster.model.critic=critic:35b\ncluster.model.plan=plan:35b\n"
        "cluster.model.brainiac=gpt-oss:120b\ncluster.num-ctx.code=32768\n"
    )
    monkeypatch.setenv("CLUSTER_CONFIG", str(props))
    return {"tasks": tasks_dir, "cache": cache["dir"], "tmp": tmp_path}


def args(setup, *more):
    return ["--tasks", str(setup["tasks"]), "--cache", str(setup["cache"]),
            "--work", str(setup["tmp"] / "work"), *more]


def test_list_shows_roles_and_tasks(setup, capsys):
    assert cli.main(args(setup, "--list")) == 0
    out = capsys.readouterr().out
    assert "role coder: coder:27b (num_ctx 32768) via http://u64/api/chat" in out
    assert "calc-add  fix  calc@" in out and "calc-two" in out


def test_a_run_of_chosen_tasks(setup, capsys):
    out_dir = setup["tmp"] / "out"
    seen = []
    code = cli.main(
        args(setup, "--task", "calc-two", "--out", str(out_dir), "--repeat", "1"),
        stub(f"=== FILE: calc.py ===\n{FIXED}=== END ===\n", seen),
    )
    assert code == 0
    assert "1/1 runs passed (1 tasks); results in" in capsys.readouterr().out
    lines = (out_dir / "results.jsonl").read_text().splitlines()
    assert [json.loads(l)["task"] for l in lines] == ["calc-two"]
    assert seen[0][1] is None


def test_a_candidate_model_for_one_role(setup, monkeypatch, capsys):
    monkeypatch.setattr(cli, "DEFAULT_RESULTS", setup["tmp"] / "results")
    seen = []
    assert cli.main(args(setup, "--role", "coder", "--model", "cand:7b"), stub("", seen)) == 0
    assert {m for _, m, _ in seen} == {"cand:7b"}
    runs = list((setup["tmp"] / "results").iterdir())
    assert len(runs) == 1 and runs[0].name.endswith("-cand:7b")
    # A run in the results folder rebuilds the report beside it.
    assert (setup["tmp"] / "report" / "index.html").exists()
    assert "Report:" in capsys.readouterr().out


def test_nothing_to_run_and_bad_arguments(setup, capsys):
    assert cli.main(args(setup, "--role", "critic")) == 2
    assert "No tasks match." in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(args(setup, "--model", "x"))


def test_the_default_model_call_is_the_real_one(setup, monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli.model,
        "chat",
        lambda role, prompt, model=None, fixed=False: calls.append((model, fixed))
        or stub("")(role, prompt, model),
    )
    monkeypatch.setattr(cli, "DEFAULT_RESULTS", setup["tmp"] / "results")
    assert cli.main(args(setup, "--task", "calc-add")) == 0
    assert calls == [(None, False)] * 3
    calls.clear()
    assert cli.main(args(setup, "--task", "calc-add", "--repeat", "1", "--sampling", "fixed")) == 0
    assert calls == [(None, True)]
    with pytest.raises(SystemExit):
        cli.main(args(setup, "--repeat", "0"))


def test_main_reads_sys_argv(setup, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run.py", *args(setup, "--list")])
    assert cli.main() == 0


def test_verify_checks_the_tasks_without_a_model(setup, capsys):
    (setup["tasks"] / "plan").mkdir()
    (setup["tasks"] / "plan" / "p.toml").write_text(
        (setup["tasks"] / "fix" / "calc-add.toml").read_text()
        .replace('id = "calc-add"', 'id = "p"').replace('kind = "fix"', 'kind = "plan"')
    )
    assert cli.main(args(setup, "--verify", "--task", "calc-add", "--task", "p")) == 0
    assert "ok   calc-add: fails without the fix" in capsys.readouterr().out
    (setup["tasks"] / "fix" / "calc-bad.toml").write_text(
        (setup["tasks"] / "fix" / "calc-add.toml").read_text()
        .replace('id = "calc-add"', 'id = "calc-bad"').replace("python3 test_calc.py", "true")
    )
    assert cli.main(args(setup, "--verify", "--task", "calc-bad")) == 1
    assert "BAD  calc-bad: the grade passes without the fix" in capsys.readouterr().out
