# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""cluster-build#26 step 1: can code search find the right file without Claude's .ua summaries?

    python eval.py <out.json> <repo>...   (the reranker venv's Python)

Chunks are identical in every arm: each class and function in the repo's .ua graph (line ranges,
at most 60 lines) plus each file's first 60 lines, main sources only. Questions as in
cluster-build#24: docs (CLAUDE.md sentences naming a class, names removed; answer = its file) and
commits (subjects of commits changing 1-4 main source files; answer = those files). Ranks are by
file (first chunk of each file). Arms:
  <embedder>/<summary>          vector search; summary = claude (the .ua's) or none
  <arm>+rerank                  bge-reranker-v2-m3 (the running service) over the top 30 chunks
  bm25                          keyword search over identifiers and words, no summary
  <embedder>/none+bm25          reciprocal-rank fusion of the two
Embedders: minilm (all-MiniLM-L6-v2, today's) and qwen3 (Qwen3-Embedding-0.6B, code-aware, 32K).
"""

import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

AI = Path.home() / "git/ai"
CODE = re.compile(r"\.(java|kt|ts|tsx|js|jsx|mjs|py)$")
TEST = re.compile(r"(^|/)(src/test/|test/|tests/|__tests__/)|\.(test|spec)\.[jt]sx?$|Test\.java$")
WINDOW = 60
RERANK_TOP = 30
RERANKER = "http://127.0.0.1:8090/rerank"
QWEN_QUERY = "Instruct: Given a question about a software project, retrieve the source code that implements it\nQuery: "


def main_source(p):
    return bool(CODE.search(p)) and not TEST.search(p)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def commit_questions(repo, files):
    out = []
    for block in git(repo, "log", "--no-merges", "--format=%x00%s", "--name-only").split("\x00")[1:]:
        lines = [l for l in block.split("\n") if l.strip()]
        if not lines:
            continue
        answers = sorted({p for p in lines[1:] if main_source(p) and p in files})
        if not 1 <= len(answers) <= 4:
            continue
        q = re.sub(r"\s*\((?:[\w-]+)?#\d+[^)]*\)|\[[\w-]+\]", "", lines[0]).strip()
        if len(q.split()) >= 3:
            out.append((q, answers))
    return out


def doc_questions(repo, files):
    doc = repo / "CLAUDE.md"
    if not doc.exists():
        return []
    by_name = {}
    for f in files:
        by_name.setdefault(Path(f).stem, []).append(f)
    text = re.sub(r"```.*?```", " ", doc.read_text(errors="replace"), flags=re.S)
    out, seen = [], set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n\s*[-*|]\s*|\n{2,}", text):
        names = {n.split(".")[0].split("(")[0] for n in re.findall(r"`([A-Z][A-Za-z0-9]+)(?:[.#(][^`]*)?`", sentence)}
        answers = sorted({f for n in names for f in by_name.get(n, [])})
        if not 1 <= len(answers) <= 2:
            continue
        q = re.sub(r"`[^`]*`", " ", sentence)
        q = re.sub(r"[*_|#>]+", " ", q)
        q = re.sub(r"\s+", " ", q).strip()[:300]
        if len(q.split()) < 6 or q in seen:
            continue
        seen.add(q)
        out.append((q, answers))
    return out


def summaries(graph):
    by_file = {}
    for n in graph.get("nodes", []):
        path = n.get("filePath")
        if not path or not n.get("summary"):
            continue
        entry = by_file.setdefault(path, ["", []])
        if n.get("type") == "file":
            entry[0] = n["summary"]
        elif isinstance(n.get("lineRange"), list) and len(n["lineRange"]) == 2:
            s, e = n["lineRange"]
            entry[1].append((s, e, n["summary"]))
    for entry in by_file.values():
        entry[1].sort(key=lambda r: r[1] - r[0])
    return by_file


def summary_for(index, path, start, end):
    file_summary, ranges = index.get(path, ("", []))
    for s, e, text in ranges:
        if s <= start <= e:
            return text
    return file_summary


def chunks(repo, graph):
    tracked = set(git(repo, "ls-files").split("\n"))
    files = sorted({n["filePath"] for n in graph["nodes"]
                    if n.get("filePath") and main_source(n["filePath"]) and n["filePath"] in tracked})
    out = []
    for path in files:
        lines = (repo / path).read_text(errors="replace").split("\n")
        out.append((path, path.split("/")[-1], 1, min(len(lines), WINDOW)))
        for n in graph["nodes"]:
            if n.get("filePath") == path and n.get("type") in ("class", "function") and n.get("lineRange"):
                s, e = n["lineRange"]
                out.append((path, n["name"], s, min(e, s + WINDOW - 1)))
    return out, set(files)


def file_ranks(order, chunk_list, answers):
    seen = set()
    for ci in order:
        f = chunk_list[ci][0]
        if f in seen:
            continue
        seen.add(f)
        if f in answers:
            return len(seen)
    return 999


def words(text):
    # identifiers split on case and underscores, plus the whole identifier
    out = []
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_]*", text):
        out.append(tok.lower())
        parts = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", tok)
        if len(parts) > 1:
            out += [p.lower() for p in parts]
    return [w for w in out if len(w) > 1]


def bm25(docs, queries, k1=1.2, b=0.75):
    toks = [Counter(words(d)) for d in docs]
    lens = np.array([sum(t.values()) for t in toks], dtype=float)
    avg = lens.mean()
    df = Counter(w for t in toks for w in t)
    n = len(docs)
    idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    scores = np.zeros((len(queries), n))
    for qi, q in enumerate(queries):
        for w in set(words(q)):
            if w not in idf:
                continue
            tf = np.array([t.get(w, 0) for t in toks], dtype=float)
            scores[qi] += idf[w] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens / avg))
    return scores


def rrf(*score_mats, k=60):
    out = np.zeros_like(score_mats[0])
    for m in score_mats:
        ranks = (-m).argsort(axis=1).argsort(axis=1)
        out += 1.0 / (k + ranks + 1)
    return out


def rerank(query, texts):
    body = json.dumps({"query": query, "texts": texts, "truncate": True}).encode()
    req = urllib.request.Request(RERANKER, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.load(r)
    scores = [0.0] * len(texts)
    for item in res:
        scores[item["index"]] = item["score"]
    return scores


def stats(ranks):
    n = len(ranks)
    return {"hit@1": round(sum(r == 1 for r in ranks) / n, 3), "hit@5": round(sum(r <= 5 for r in ranks) / n, 3),
            "mrr": round(sum(1 / r for r in ranks) / n, 3)}


def main():
    out_path = Path(sys.argv[1])
    repos = sys.argv[2:]
    models = {
        "minilm": SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="mps"),
        "qwen3": SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="mps"),
    }
    models["qwen3"].max_seq_length = 1024
    totals = {}  # (source, arm) -> ranks
    per_repo = []
    timing = {}
    for name in repos:
        repo = AI / name
        graph = json.loads((repo / ".ua/knowledge-graph.json").read_text())
        chunk_list, files = chunks(repo, graph)
        if not chunk_list:
            print(f"{name}: no main-source chunks; skipped", file=sys.stderr, flush=True)
            continue
        index = summaries(graph)
        codes, summs = [], []
        for path, _symbol, s, e in chunk_list:
            codes.append("\n".join((repo / path).read_text(errors="replace").split("\n")[s - 1:e]))
            summs.append(summary_for(index, path, s, e))
        texts = {
            "none": [f"{name}/{p} — {sym}\n{c}" for (p, sym, _, _), c in zip(chunk_list, codes)],
            "claude": [f"{name}/{p} — {sym}\n{sm}\n{c}" for (p, sym, _, _), sm, c in zip(chunk_list, summs, codes)],
        }
        qsets = {"docs": doc_questions(repo, files), "commits": commit_questions(repo, files)}
        qsets = {k: v for k, v in qsets.items() if v}
        if not qsets:
            continue
        allq = [q for qs in qsets.values() for q, _ in qs]
        scores = {}
        for mname, model in models.items():
            prefix = QWEN_QUERY if mname == "qwen3" else ""
            t0 = time.time()
            qe = model.encode([prefix + q for q in allq], normalize_embeddings=True, batch_size=32)
            for summ in ("none", "claude"):
                ce = model.encode(texts[summ], normalize_embeddings=True, batch_size=16)
                scores[f"{mname}/{summ}"] = qe @ ce.T
            timing[f"{name}/{mname}"] = round(time.time() - t0, 1)
        scores["bm25"] = bm25(texts["none"], allq)
        for mname in models:
            scores[f"{mname}/none+bm25"] = rrf(scores[f"{mname}/none"], scores["bm25"])
        repo_row = {"repo": name, "files": len(files), "chunks": len(chunk_list),
                    "questions": {k: len(v) for k, v in qsets.items()}, "arms": {}}
        offset = 0
        for source, qs in qsets.items():
            for arm, mat in list(scores.items()):
                ranks = [file_ranks(mat[offset + i].argsort()[::-1], chunk_list, set(a)) for i, (_, a) in enumerate(qs)]
                totals.setdefault((source, arm), []).extend(ranks)
                repo_row["arms"].setdefault(source, {})[arm] = stats(ranks)
            # rerank the top 30 of selected arms; the reranker reads what that arm embedded
            for arm in ("minilm/claude", "minilm/none", "qwen3/none", "qwen3/claude", "qwen3/none+bm25"):
                summ = "claude" if arm.endswith("claude") else "none"
                ranks = []
                for i, (q, a) in enumerate(qs):
                    top = scores[arm][offset + i].argsort()[::-1][:RERANK_TOP]
                    rs = rerank(q, [texts[summ][c] for c in top])
                    order = [top[j] for j in np.argsort(rs)[::-1]]
                    ranks.append(file_ranks(order, chunk_list, set(a)))
                totals.setdefault((source, arm + "+rerank"), []).extend(ranks)
                repo_row["arms"][source][arm + "+rerank"] = stats(ranks)
            offset += len(qs)
        per_repo.append(repo_row)
        print(f"{name}: {len(files)} files, {len(chunk_list)} chunks, {repo_row['questions']}", file=sys.stderr, flush=True)
    overall = {}
    for (source, arm), ranks in totals.items():
        overall.setdefault(source, {})[arm] = stats(ranks) | {"n": len(ranks)}
    out_path.write_text(json.dumps({"overall": overall, "repos": per_repo, "timing_s": timing}, indent=1))
    for source, arms in overall.items():
        print(f"\n{source}")
        for arm, s in sorted(arms.items(), key=lambda kv: -kv[1]["mrr"]):
            print(f"  {arm:28s} hit@1 {s['hit@1']:.3f}  hit@5 {s['hit@5']:.3f}  mrr {s['mrr']:.3f}  (n={s['n']})")


if __name__ == "__main__":
    main()
