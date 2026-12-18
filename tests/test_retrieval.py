# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""The retrieval eval (Ai-router#13) with a stub router."""

import json

import pytest

from evals import retrieval


def write_set(root, name, text):
    (root / "retrieval").mkdir(exist_ok=True)
    (root / "retrieval" / f"{name}.tsv").write_text(text)


def test_load_skips_comments_and_splits_alternatives(tmp_path):
    write_set(tmp_path, "documents", "# c\n\nq1\tWhat?\ta.md | b/*.html\n")
    assert retrieval.load("documents", tmp_path) == [
        {"id": "q1", "question": "What?", "expected": ["a.md", "b/*.html"]}]
    write_set(tmp_path, "code", "bad line\n")
    with pytest.raises(ValueError, match="code.tsv:1"):
        retrieval.load("code", tmp_path)


def test_the_shipped_sets_load():
    assert len(retrieval.load("documents")) >= 40
    assert len(retrieval.load("code")) >= 15


def test_rank_and_score():
    assert retrieval.rank(["x", "dir/a.md", "b.md"], ["*/a.md", "b.md"]) == 2
    assert retrieval.rank(["x"], ["y"]) is None
    s = retrieval.score([1, 3, None, 10])
    assert s == {"recall@1": 0.25, "recall@5": 0.5, "recall@20": 0.75,
                 "mrr": pytest.approx((1 + 1 / 3 + 1 / 10) / 4)}
    assert retrieval.score([])["mrr"] == 0


def stub(urls):
    def fetch(url, timeout=120):
        urls.append(url)
        if "/api/rag/search" in url:
            if "Unranked" in url:
                return {"vector": [{"path": "a.md"}], "reranked": None}
            return {"vector": [{"path": "x.md"}, {"path": "a.md"}],
                    "reranked": [{"path": "a.md"}, {"path": "x.md"}]}
        hits = [{"repo": "R", "path": "src/A.java"}, {"repo": "R", "path": "src/B.java"}]
        return hits if "rerank=false" in url else list(reversed(hits))
    return fetch


def test_run_set_both_orders(tmp_path):
    urls = []
    docs = [{"id": "d1", "question": "What is a?", "expected": ["a.md"]},
            {"id": "d2", "question": "Unranked", "expected": ["a.md"]},
            {"id": "d3", "question": "Nothing", "expected": ["zzz"]}]
    res = retrieval.run_set("http://r", "documents", docs, stub(urls))
    assert res["questions"][0] == {"id": "d1", "vector": 2, "reranked": 1}
    assert "reranked" not in res["questions"][1]
    # A question without a reranked list (reranker off) counts as missed in that order.
    assert res["scores"]["reranked"]["recall@1"] == pytest.approx(1 / 3)
    assert "limit=20" in urls[0] and "What%20is%20a%3F" in urls[0]

    code = [{"id": "c1", "question": "q", "expected": ["R/*/B.java"]}]
    res = retrieval.run_set("http://r", "code", code, stub(urls))
    assert res["questions"][0] == {"id": "c1", "vector": 2, "reranked": 1}
    assert any("rerank=false" in u for u in urls) and any("rerank=true" in u for u in urls)


def test_table_reports_deltas_and_misses():
    results = {"documents": {"questions": [{"id": "d1", "vector": None, "reranked": None}],
                             "scores": {"vector": retrieval.score([None])}}}
    previous = {"documents": {"scores": {"vector": retrieval.score([1])}}}
    text = retrieval.table(results, previous)
    assert "(-1.00 R@5, -1.00 MRR)" in text
    assert "not in the top 20 either way: d1" in text
    assert "R@" in retrieval.table(results)


def test_main_saves_runs_and_compares(tmp_path, monkeypatch, capsys):
    write_set(tmp_path, "documents", "d1\tWhat is a?\ta.md\n")
    write_set(tmp_path, "code", "c1\tq\tR/src/B.java\n")
    monkeypatch.setattr(retrieval, "ROOT", tmp_path)
    out = tmp_path / "out"
    stamps = iter(["20261122-000001", "20261122-000002"])
    assert retrieval.main(["--out", str(out)], stub([]), lambda fmt: next(stamps)) == 0
    assert retrieval.main(["--set", "code", "--out", str(out)], stub([]),
                          lambda fmt: next(stamps)) == 0
    runs = sorted(out.glob("*.json"))
    assert [p.name for p in runs] == ["20261122-000001.json", "20261122-000002.json"]
    assert set(json.loads(runs[1].read_text())) == {"code"}
    assert "code" in capsys.readouterr().out


def test_get_reads_json(monkeypatch):
    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": 1}'

    monkeypatch.setattr(retrieval.urllib.request, "urlopen", lambda url, timeout: Resp())
    assert retrieval.get("http://x") == {"ok": 1}

