#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Do the per-document summaries and keywords help retrieval? (ingest-watcher#5)

ingest-watcher writes `summary` (one sentence) and `keywords` (up to six terms) for each document,
from Apple's on-device model, onto every chunk; nothing reads them yet. This measures them on the
chunk-context experiment's sample (experiments/chunk_context.py: each golden question's 60 nearest
chunks plus every chunk of its answers; run that first), never the live collection.

Variants, each ranking the sample by cosine to the question (AllMiniLM, the router's
/v1/embeddings), then optionally reordering the top 20 chunks with the cross-encoder (the router
host's reranker, :8090):

- stored:   the live vectors (chunk text alone);
- summary:  "<summary>\\n" + chunk text, for chunks whose document has a summary;
- keywords: "<keywords>\\n" + chunk text, likewise;
- both:     summary, keywords, then the text.
Chunks without the field keep the stored vector. "+rerank" rows give the reranker the same text
the variant embedded. Scored by document as evals/retrieval.py does, on all 50 questions and on the
questions whose answers are in the annotated sources (the documentation mirrors).

    python3 experiments/annotations.py [--router URL] [--reranker URL] [--dir DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunk_context import cosine, embed, post  # noqa: E402
from evals import retrieval  # noqa: E402

TOP = 20


def rerank(url: str, question: str, texts: list[str]) -> list[float]:
    scores = post(f"{url}/rerank", {"query": question, "texts": texts})
    out = [0.0] * len(texts)
    for s in scores:
        out[s["index"]] = s["score"]
    return out


def paths_in_order(ids: list[str], sample: dict) -> list[str]:
    paths: list[str] = []
    for i in ids:
        p = sample[i]["path"]
        if p not in paths:
            paths.append(p)
    return paths[: retrieval.LIMIT]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", default="http://localhost:8080")
    ap.add_argument("--reranker", default="http://127.0.0.1:8090")
    ap.add_argument("--dir", type=Path,
                    default=Path.home() / "ai-env" / "evals" / "experiments" / "chunk-context")
    args = ap.parse_args(argv)
    saved = json.loads((args.dir / "sample.json").read_text())
    sample, qvecs = saved["sample"], saved["qvecs"]
    notes = json.loads((args.dir / "annotations.json").read_text())
    questions = retrieval.load("documents")[: len(qvecs)]
    annotated_sources = {p.split("/")[0] for p, v in notes.items() if v.get("summary")}
    subset = [i for i, q in enumerate(questions)
              if any(e.split("/")[0] in annotated_sources for e in q["expected"])]
    ids = sorted(sample)

    def text_for(variant: str, i: str) -> str:
        n = notes.get(sample[i]["path"], {})
        parts = []
        if variant in ("summary", "both") and n.get("summary"):
            parts.append(n["summary"])
        if variant in ("keywords", "both") and n.get("keywords"):
            parts.append(n["keywords"])
        return "\n".join(parts + [sample[i]["text"]])

    results = {}
    for variant in ("stored", "summary", "keywords", "both"):
        if variant == "stored":
            vectors = {i: sample[i]["vector"] for i in ids}
        else:
            changed = [i for i in ids if text_for(variant, i) != sample[i]["text"]]
            vectors = {i: sample[i]["vector"] for i in ids}
            vectors.update(zip(changed, embed(args.router, [text_for(variant, i) for i in changed])))
        plain, reranked = [], []
        for q, qv in zip(questions, qvecs):
            order = sorted(ids, key=lambda i: -cosine(qv, vectors[i]))
            plain.append(retrieval.rank(paths_in_order(order, sample), q["expected"]))
            top = order[:TOP]
            scores = rerank(args.reranker, q["question"], [text_for(variant, i) for i in top])
            order2 = [i for _, i in sorted(zip(scores, top), key=lambda t: -t[0])] + order[TOP:]
            reranked.append(retrieval.rank(paths_in_order(order2, sample), q["expected"]))
        for name, ranks in ((variant, plain), (variant + "+rerank", reranked)):
            results[name] = {"all": retrieval.score(ranks),
                             "docs": retrieval.score([ranks[i] for i in subset]),
                             "ranks": ranks}
    (args.dir / "annotations-results.json").write_text(json.dumps(results, indent=1))
    print(f"questions: {len(questions)} (documentation subset: {len(subset)});"
          f" annotated sources: {', '.join(sorted(annotated_sources))}")
    head = " ".join(f"{'R@' + str(k):>6}" for k in retrieval.KS) + f" {'MRR':>6}"
    print(f"{'variant':<16} {'all: ' + head}   {'docs: ' + head}")
    for name, r in results.items():
        cells = []
        for part in ("all", "docs"):
            s = r[part]
            cells.append(" ".join(f"{s[f'recall@{k}']:6.2f}" for k in retrieval.KS) + f" {s['mrr']:6.2f}")
        print(f"{name:<16}      {cells[0]}         {cells[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
