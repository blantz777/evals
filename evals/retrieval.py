# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""The retrieval eval (Ai-router#13): recall@k of the router's retrieval on golden question sets.

Two sets in retrieval/:
- documents.tsv: questions about the RAG collection (the alias `documents`; documents_v4 since 2026-12-16), each with the document(s)
  that answer it, as paths with fnmatch patterns and alternatives (`a.md | b*.html`);
- code.tsv: questions about the cluster's own code (code_v1), each with the file(s) that answer it,
  as `repo/path` patterns.

Each question is asked of the live router twice: in the vector order and in the reranker's
(`GET /api/rag/search`, which returns both; `GET /api/code/search` with `rerank=false` and
without). Reported per set and order: recall@1, @5 and @20 (the share of questions whose answer
is in the top k) and MRR (the mean of 1/rank of the first right hit, 0 when missing). A run is
saved as JSON under ~/ai-env/evals/retrieval/ and compared with the one before it.

    ./retrieval.py                     # both sets
    ./retrieval.py --set code          # one
    ./retrieval.py --router http://localhost:8080 --out DIR
"""

import argparse
import fnmatch
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETS = ("documents", "code")
KS = (1, 5, 20)
LIMIT = 20


def load(name, root=None):
    """The questions of a set: [{id, question, expected: [pattern]}]."""
    questions = []
    root = root or ROOT
    for number, line in enumerate((root / "retrieval" / f"{name}.tsv").read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"{name}.tsv:{number}: expected id, question, expected")
        questions.append({"id": parts[0], "question": parts[1],
                          "expected": [p.strip() for p in parts[2].split("|") if p.strip()]})
    return questions


def get(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def ranked(router, name, question, fetch=get):
    """{order: [path]} for one question: 'vector' and, when there is one, 'reranked'."""
    q = urllib.parse.quote(question)
    if name == "documents":
        data = fetch(f"{router}/api/rag/search?q={q}&limit={LIMIT}")
        out = {"vector": [h["path"] for h in data.get("vector") or []]}
        if data.get("reranked") is not None:
            out["reranked"] = [h["path"] for h in data["reranked"]]
        return out
    base = f"{router}/api/code/search?q={q}&limit={LIMIT}&tests=true"
    paths = {}
    for order, flag in (("vector", "false"), ("reranked", "true")):
        hits = fetch(f"{base}&rerank={flag}")
        paths[order] = [f"{h['repo']}/{h['path']}" for h in hits]
    return paths


def rank(paths, expected):
    """1-based rank of the first path any expected pattern matches, or None."""
    for i, path in enumerate(paths, 1):
        if any(fnmatch.fnmatchcase(path, p) for p in expected):
            return i
    return None


def score(ranks):
    """recall@k and MRR of a list of ranks (None: missed)."""
    n = len(ranks) or 1
    out = {f"recall@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in KS}
    out["mrr"] = sum(1 / r for r in ranks if r) / n
    return out


def run_set(router, name, questions, fetch=get):
    per_question = []
    for q in questions:
        orders = ranked(router, name, q["question"], fetch)
        per_question.append({"id": q["id"], **{o: rank(p, q["expected"]) for o, p in orders.items()}})
    orders = sorted({o for r in per_question for o in r if o != "id"})
    return {"questions": per_question,
            "scores": {o: score([r.get(o) for r in per_question]) for o in orders}}


def table(results, previous=None):
    lines = [f"{'set':<10} {'order':<9} " + " ".join(f"{'R@' + str(k):>6}" for k in KS)
             + f" {'MRR':>6}"]
    for name, res in results.items():
        for order, s in res["scores"].items():
            row = f"{name:<10} {order:<9} " + " ".join(f"{s[f'recall@{k}']:6.2f}" for k in KS)
            row += f" {s['mrr']:6.2f}"
            before = (previous or {}).get(name, {}).get("scores", {}).get(order)
            if before:
                row += f"   ({s['recall@5'] - before['recall@5']:+.2f} R@5,"
                row += f" {s['mrr'] - before['mrr']:+.2f} MRR)"
            lines.append(row)
        missed = [r["id"] for r in res["questions"] if all(v is None for k, v in r.items() if k != "id")]
        if missed:
            lines.append(f"  {name}: not in the top {LIMIT} either way: {', '.join(missed)}")
    return "\n".join(lines)


def main(argv=None, fetch=get, now=time.strftime):
    ap = argparse.ArgumentParser(description="Recall@k of the router's retrieval (Ai-router#13).")
    ap.add_argument("--set", choices=SETS, action="append", help="a set (default: both)")
    ap.add_argument("--router", default="http://localhost:8080")
    ap.add_argument("--out", default=str(Path.home() / "ai-env" / "evals" / "retrieval"))
    args = ap.parse_args(argv)
    results = {name: run_set(args.router, name, load(name), fetch) for name in args.set or SETS}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    earlier = sorted(out.glob("*.json"))
    previous = json.loads(earlier[-1].read_text()) if earlier else None
    (out / f"{now('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(results, indent=1))
    print(table(results, previous))
    return 0
