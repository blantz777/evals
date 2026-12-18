#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Chunk context experiment (cluster-build#18): does a line of context per chunk, embedded with it,
find the right document more often? Measured with the retrieval golden set (retrieval/documents.tsv,
Ai-router#13) on a sample, never the live collection: nothing is written to Qdrant.

The sample: for each golden question, its 60 nearest chunks in the live collection (the competition
that matters) plus every chunk of the documents that answer it (at most 120 a document). Three
ways to embed each chunk, compared on the same sample:

- stored:  the vector in the live collection (the chunk text alone; today's retrieval);
- title:   "<document title>\\n" + the chunk text, no model;
- title+summary: the title, the document's one-line summary where it has one, the chunk;
- context: one sentence from the fast model situating the chunk in its document (the document's
           first chunks and the chunk itself in the prompt), + "\\n" + the chunk text.

Each question is embedded (the router's /v1/embeddings, the same AllMiniLM-L6-v2) and the sample
ranked by cosine per variant; recall@1/5/20 and MRR by document, as evals/retrieval.py scores
them. The model's sentences are cached (contexts.jsonl), so a stopped run resumes.

    python3 experiments/chunk_context.py [--router http://localhost:8080] [--out DIR] [--limit N]

The fast model is called through the router's pass-through at background priority, with the fast
backend's num_ctx (no reload). Results: DIR/results.json and the table on stdout.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evals import retrieval  # noqa: E402

KEY_FILE = Path.home() / ".config" / "qdrant" / "api-key"
QDRANT = "http://10.0.0.254:6333"
COLLECTION = "documents"  # the alias of the live collection; read only
NEAREST = 60
PER_DOC = 120
HEAD_CHUNKS = 3
FAST_MODEL = "qwen3.5:4b"
FAST_NUM_CTX = 16384

PROMPT = """<document title="{title}">
{head}
</document>
Here is a chunk of that document:
<chunk>
{chunk}
</chunk>
Write one short sentence (under 30 words) that situates this chunk within the document, naming the
document's subject and what the chunk is about, to help a search find it. Answer with the sentence
only."""


def post(url: str, body: dict, headers: dict | None = None, timeout: float = 300) -> dict:
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def qdrant(path: str, body: dict) -> dict:
    return post(f"{QDRANT}{path}", body, {"api-key": KEY_FILE.read_text().strip()})["result"]


def embed(router: str, texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), 256):
        data = post(f"{router}/v1/embeddings", {"model": "x", "input": texts[i : i + 256]})
        out += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
    return out


def scroll(filt: dict, with_vector: bool = True, limit: int = 10_000) -> list[dict]:
    points, offset = [], None
    while True:
        body = {"filter": filt, "limit": min(limit - len(points), 1000), "with_payload": True,
                "with_vector": with_vector}
        if offset is not None:
            body["offset"] = offset
        page = qdrant(f"/collections/{COLLECTION}/points/scroll", body)
        points += page["points"]
        offset = page.get("next_page_offset")
        if offset is None or len(points) >= limit:
            return points


def paths_of(source: str) -> list[str]:
    seen, offset = set(), None
    while True:
        body = {"filter": {"must": [{"key": "source", "match": {"value": source}}]},
                "limit": 5000, "with_payload": ["path"], "with_vector": False}
        if offset is not None:
            body["offset"] = offset
        page = qdrant(f"/collections/{COLLECTION}/points/scroll", body)
        seen |= {p["payload"]["path"] for p in page["points"]}
        offset = page.get("next_page_offset")
        if offset is None:
            return sorted(seen)


def chunk(point: dict) -> dict:
    p = point["payload"]
    return {"id": str(point["id"]), "path": p.get("path", ""), "text": p.get("text_segment", ""),
            "index": p.get("chunk_index", 0), "vector": point["vector"]}


def build_sample(router: str, questions: list[dict]) -> tuple[dict, list[list[float]]]:
    sample: dict[str, dict] = {}
    qvecs = embed(router, [q["question"] for q in questions])
    for _q, vec in zip(questions, qvecs):
        hits = qdrant(f"/collections/{COLLECTION}/points/search",
                      {"vector": vec, "limit": NEAREST, "with_payload": True, "with_vector": True})
        for h in hits:
            sample.setdefault(str(h["id"]), chunk(h))
    by_source: dict[str, list[str]] = {}
    wanted: set[str] = set()
    for q in questions:
        for pattern in q["expected"]:
            if any(c in pattern for c in "*?["):
                source = pattern.split("/", 1)[0]
                if source not in by_source:
                    by_source[source] = paths_of(source)
                wanted |= {p for p in by_source[source] if fnmatch.fnmatchcase(p, pattern)}
            else:
                wanted.add(pattern)
    for path in sorted(wanted):
        for p in scroll({"must": [{"key": "path", "match": {"value": path}}]}, limit=PER_DOC):
            sample.setdefault(str(p["id"]), chunk(p))
    return sample, qvecs


def heads(sample: dict) -> dict[str, str]:
    """Each document's first chunks, joined (the context prompt's view of the document)."""
    out = {}
    for path in sorted({c["path"] for c in sample.values()}):
        first = scroll({"must": [{"key": "path", "match": {"value": path}},
                                 {"key": "chunk_index", "range": {"lt": HEAD_CHUNKS}}]},
                       with_vector=False, limit=HEAD_CHUNKS)
        first.sort(key=lambda p: p["payload"].get("chunk_index", 0))
        out[path] = "\n".join(p["payload"].get("text_segment", "") for p in first)[:3000]
    return out


def summaries(sample: dict) -> dict[str, str]:
    """Each document's one-line summary (ingest-watcher's `summary` payload), where it has one."""
    out = {}
    for path in sorted({c["path"] for c in sample.values()}):
        first = scroll({"must": [{"key": "path", "match": {"value": path}}]}, with_vector=False, limit=1)
        text = (first[0]["payload"].get("summary") or "").strip() if first else ""
        if text:
            out[path] = text
    return out


def title(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0] if "." in name else name
    if stem.lower() == "index" and "/" in path:
        stem = path.rsplit("/", 2)[-2]
    return stem.replace("_", " ")


def contexts(router: str, sample: dict, head: dict, cache: Path) -> dict[str, str]:
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            row = json.loads(line)
            done[row["id"]] = row["context"]
    todo = [c for c in sample.values() if c["id"] not in done]
    start = time.monotonic()
    with cache.open("a") as out:
        for n, c in enumerate(todo, 1):
            body = {"model": FAST_MODEL, "stream": False, "think": False,
                    "messages": [{"role": "user", "content": PROMPT.format(
                        title=title(c["path"]), head=head.get(c["path"], ""), chunk=c["text"])}],
                    "options": {"num_ctx": FAST_NUM_CTX, "num_predict": 80, "temperature": 0}}
            reply = post(f"{router}/ollama/ultra128/api/chat", body,
                         {"X-Cluster-Priority": "background"})
            text = " ".join(reply.get("message", {}).get("content", "").split())
            done[c["id"]] = text
            out.write(json.dumps({"id": c["id"], "context": text}) + "\n")
            out.flush()
            if n % 100 == 0:
                rate = n / (time.monotonic() - start)
                print(f"  contexts {n}/{len(todo)}, {rate:.1f}/s", flush=True)
    return done


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1)


def ranked_paths(qvec: list[float], ids: list[str], vectors: dict[str, list[float]],
                 sample: dict) -> list[str]:
    order = sorted(ids, key=lambda i: -cosine(qvec, vectors[i]))
    paths: list[str] = []
    for i in order:
        p = sample[i]["path"]
        if p not in paths:
            paths.append(p)
        if len(paths) >= retrieval.LIMIT:
            break
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", default="http://localhost:8080")
    ap.add_argument("--out", type=Path, default=Path.home() / "ai-env" / "evals" / "experiments"
                    / "chunk-context")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (a trial)")
    ap.add_argument("--sample-only", action="store_true", help="build the sample, report its size")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    questions = retrieval.load("documents")
    if args.limit:
        questions = questions[: args.limit]
    sample_file = args.out / "sample.json"
    if sample_file.exists():
        saved = json.loads(sample_file.read_text())
        sample, qvecs = saved["sample"], saved["qvecs"]
    else:
        sample, qvecs = build_sample(args.router, questions)
        sample_file.write_text(json.dumps({"sample": sample, "qvecs": qvecs}))
    docs = len({c["path"] for c in sample.values()})
    print(f"sample: {len(sample)} chunks from {docs} documents, {len(questions)} questions")
    if args.sample_only:
        return 0
    head = heads(sample)
    ctx = contexts(args.router, sample, head, args.out / "contexts.jsonl")
    ids = sorted(sample)
    variants = {"stored": {i: sample[i]["vector"] for i in ids}}
    title_vecs = embed(args.router, [title(sample[i]["path"]) + "\n" + sample[i]["text"] for i in ids])
    variants["title"] = dict(zip(ids, title_vecs))
    ctx_vecs = embed(args.router, [ctx[i] + "\n" + sample[i]["text"] for i in ids])
    variants["context"] = dict(zip(ids, ctx_vecs))
    summary = summaries(sample)
    print(f"summaries: {len(summary)} of {docs} documents")
    ts_vecs = embed(args.router, ["\n".join(x for x in (title(sample[i]["path"]),
                                                         summary.get(sample[i]["path"], ""),
                                                         sample[i]["text"]) if x) for i in ids])
    variants["title+summary"] = dict(zip(ids, ts_vecs))
    results = {}
    for name, vectors in variants.items():
        ranks = [retrieval.rank(ranked_paths(qv, ids, vectors, sample), q["expected"])
                 for q, qv in zip(questions, qvecs)]
        results[name] = {"scores": retrieval.score(ranks),
                         "questions": [{"id": q["id"], "rank": r} for q, r in zip(questions, ranks)]}
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"{'variant':<14} " + " ".join(f"{'R@' + str(k):>6}" for k in retrieval.KS) + f" {'MRR':>6}")
    for name, res in results.items():
        s = res["scores"]
        print(f"{name:<14} " + " ".join(f"{s[f'recall@{k}']:6.2f}" for k in retrieval.KS)
              + f" {s['mrr']:6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
