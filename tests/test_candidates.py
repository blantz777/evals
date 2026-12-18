# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

from conftest import sh

from evals import candidates


def test_commits_with_a_few_sources_and_their_tests(cache, tmp_path):
    src = tmp_path / "src" / "calc"
    # A doc-only change and a change with no test are not candidates.
    (src / "README.md").write_text("calc\n")
    (src / "calc.py").write_text("def add(a, b):\n    return b + a\n")
    sh(src, "git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "Tidy add")
    (src / "test_calc.py").write_text("from calc import add\nassert add(1, 1) == 2\n")
    (src / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    sh(src, "git", "add", ".")
    sh(src, "git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "Add more tests")
    sh(cache["dir"] / "calc.git", "git", "fetch", "-q", str(src), "master:master")

    found = candidates.candidates("calc", cache["dir"])

    assert [(c.subject, c.kind, c.main, c.tests) for c in found] == [
        ("Add more tests", "feature", ("calc.py",), ("test_calc.py",)),
        ("fix add", "fix", ("calc.py",), ("test_calc.py",)),
    ]
    assert found[1].commit == cache["fix"] and found[1].parent == cache["base"]
    assert found[1].tsv().split("\t")[:3] == ["calc", cache["fix"][:10], "fix"]
    assert candidates.candidates("calc", cache["dir"], max_files=0) == []


def test_main_prints_a_table(cache, capsys):
    assert candidates.main(["--cache", str(cache["dir"])]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("repo\tcommit\tkind")
    assert any(line.startswith("calc\t") for line in out[1:])
    assert candidates.main(["--cache", str(cache["dir"]), "--repo", "build-logic"]) == 0
