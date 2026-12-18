# evals

The coding eval suite: README.md says what it does and how to run it; the plan and its steps are
`../cluster-build/docs/Coding_Eval_Plan.md` (cluster-build#2).

- Standard-library Python 3.11+ (`tomllib`); the tests need `.venv` (`pytest`, `pytest-cov`:
  `python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt`). Check:
  `.venv/bin/python -m pytest` or `cd ../cluster-build && ./check-all.sh evals`; 95% line + branch
  coverage, like every repo. CI shares this `.venv` (`ops/ci/ci-check.sh`).
- `evals/`: `config.py` (cluster.properties + roles.toml), `tasks.py` (task files), `model.py` (one
  Ollama call through the router's node gate, background priority; production sampling unless
  `fixed`), `answer.py` (prompt, answer → files), `runner.py` (workspace, apply, hidden tests,
  grade, results; each task `--repeat` times, default 3), `pipeline.py` (pipeline tasks through a
  private git-agent on scratch repos), `report.py`, `cli.py` (`run.py`).
- `retrieval.py` / `evals/retrieval.py` (Ai-router#13): recall@k of the router's retrieval on
  `retrieval/documents.tsv` and `retrieval/code.tsv`, through `/api/rag/search` and
  `/api/code/search` (router host only); results in `~/ai-env/evals/retrieval/`. README.md has
  the baseline.
- Tests build throwaway git repos with a real bug and fix commit and answer with a stub model; no
  test calls a real model or Gradle.
- A change to the prompt bumps `answer.PROMPT_VERSION`.
- Commit or push only when the user asks; results and scratch clones live under `~/ai-env/evals/`,
  never in the repo.

## Licence headers

Every new file carries the licence notice (cluster-build#55; the rule is in `~/git/ai/CLAUDE.md`,
"Licence headers on every new file"). Java: Spotless adds it on compile. Shell, Python, JavaScript
and TypeScript: add `# SPDX-License-Identifier: GPL-3.0-or-later` and
`# Copyright (C) 2026 Brian Lantz` (`//` in JS/TS) after any `#!` line, or run
`python3 ../cluster-build/ops/lint/licence_headers.py apply .`. CI's lint fails a push without them.
