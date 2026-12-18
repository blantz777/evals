# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""cluster-build#26 step 2: step 1's questions through the running router's code search.

    python code_search_endtoend.py <out.json> [router] [repo...]   (the reranker venv's Python)

The docs and commit questions of code_search_embedders.py, asked of GET /api/code/search on the
router (its host only), scoped to the question's repo, main sources only, the top 10 hits. Ranks are
by file, as in step 1; a question whose files aren't in the top 10 counts as a miss (rank 999). Each
question is scored twice: over every hit ("all") and over source-file hits only ("code", step 1's
setting). The docs questions are CLAUDE.md sentences and the router indexes CLAUDE.md too, so in
"all" a search that finds that very sentence counts as a miss. Run it before and after a change to
code search to compare the whole pipeline (chunker, embedder, keyword search, reranker).
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from code_search_embedders import AI, commit_questions, doc_questions, git, main_source, stats

REPOS = ["Ai-router", "git-agent", "spock", "ingest-watcher", "mcpserver", "frontend-protocols", "mcpclient"]
LIMIT = 10


def main_files(repo):
    return {p for p in git(repo, "ls-files").split("\n") if p and main_source(p)}


def search(router, repo, q):
    url = f"{router}/api/code/search?" + urllib.parse.urlencode(
        {"q": q, "repo": repo, "tests": "false", "limit": LIMIT})
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def rank(hits, answers, code_only=False):
    seen = []
    for h in hits:
        if code_only and not main_source(h["path"]):
            continue
        if h["path"] not in seen:
            seen.append(h["path"])
            if h["path"] in answers:
                return len(seen)
    return 999


def main():
    out = Path(sys.argv[1])
    router = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8080"
    repos = sys.argv[3:] or REPOS
    totals, rows, times = {}, [], []
    for name in repos:
        repo = AI / name
        files = main_files(repo)
        for source, qs in (("docs", doc_questions(repo, files)), ("commits", commit_questions(repo, files))):
            for q, answers in qs:
                t0 = time.time()
                hits = search(router, name, q)
                times.append(time.time() - t0)
                r = rank(hits, set(answers))
                rc = rank(hits, set(answers), code_only=True)
                totals.setdefault(source, []).append(r)
                totals.setdefault(source + "/code", []).append(rc)
                rows.append({"repo": name, "source": source, "q": q, "answers": answers, "rank": r,
                             "rank_code": rc, "hits": [[h["path"], round(h["score"], 4)] for h in hits]})
        print(f"{name}: done", file=sys.stderr, flush=True)
    times.sort()
    result = {"router": router, "overall": {s: stats(r) | {"n": len(r)} for s, r in totals.items()},
              "median_s": round(times[len(times) // 2], 3), "rows": rows}
    out.write_text(json.dumps(result, indent=1))
    for s, v in result["overall"].items():
        print(f"{s:13s} hit@1 {v['hit@1']:.3f}  hit@5 {v['hit@5']:.3f}  mrr {v['mrr']:.3f}  (n={v['n']})")
    print(f"median {result['median_s']} s per search")


if __name__ == "__main__":
    main()
