# evals: the cluster's coding eval suite

Enhancement #8 (cluster-build#2; plan: `cluster-build/docs/Coding_Eval_Plan.md`). A fixed set of
coding tasks from these repos' own history, run against each role's model (coder, critic,
planner) and scored automatically, so a model swap, a `num_ctx` or prompt change, or a git-agent
change shows up as numbers.

```bash
./run.py --list                       # the roles (model, context, endpoint) and the tasks
./run.py                              # every task, results in ~/ai-env/evals/results/<run>/
./run.py --kind fix --task <id>       # some of them
./run.py --role coder --model qwen3.9:32b   # a candidate model for one role
./run.py --repeat 1 --sampling fixed  # one run per task at temperature 0 (before evals#1)
.venv/bin/python -m pytest            # the runner's own tests (95% line + branch gate)
```

## How a task runs

1. A scratch clone of the repo at the task's base commit, from git-agent's bare caches
   (`~/ai-env/git-agent-workspace/repos`), under `~/ai-env/evals/work/`; a build it includes from a
   sibling folder (`includeBuild '../build-logic'`) is cloned beside it.
2. The prompt: the instruction and the files it may change (`evals/answer.py`, versioned by
   `PROMPT_VERSION`; scores from two versions aren't compared).
3. One model call through the router's pass-through for the role's node
   (`cluster.ollama.<node>.gateway-url`, `X-Cluster-Priority: background`), with the role's model
   and `num_ctx` from `~/ai-env/cluster/cluster.properties` (or `$CLUSTER_CONFIG`). `roles.toml`
   maps each role to its node and keys. Sampling is production's (`--sampling production`, the
   default since evals#1): no temperature or seed, so the model's own defaults apply, as in
   git-agent's calls. `--sampling fixed` is temperature 0 and seed 42; the judge always is.
   A task's `notes` are for people and never reach the model (before prompt version 2 they did,
   and named the planted bug).
4. The answer's files written back, cleaned like git-agent cleans a coder's answer.
5. The fix commit's tests (`hidden_tests`) checked out on top, so the model never sees them; then
   the task's `grade` command, which passes on exit 0.
6. One JSON line per run of a task in `results.jsonl` (attempt, sampling, score, pass, seconds,
   tokens, the grader's last lines, any error), the answer in `answers/<task>.txt` (later runs
   `<task>.<n>.txt`), and `summary.json` per role.

**Several runs per task** (evals#1): each task runs `--repeat` times (default 3; a task's own
`repeats` wins), so a model that passes a task two times in three shows as 0.67, not as pass or
fail by luck. A role's "passed" is the sum of its tasks' pass rates, with the spread (the fewest
and most passed in one attempt). The report shows ◧ for a task that passed in some runs, and
compares a run only with runs of the same sampling and prompt version, so the switch to
production sampling isn't flagged as a regression.

**Pipeline tasks** (`tasks/pipeline/`, kind `pipeline`, `evals/pipeline.py`): the task goes
through git-agent's own pipeline (`tool`, default `fix_issue`: its prompt, build check, retry and
edit blocks), not one model call, so a git-agent change shows. Each run starts a private git-agent
from its jar (the deployed `~/ai-env/git-agent/git-agent-0.0.1-SNAPSHOT.jar`, or `--git-agent-jar`)
on a free port, with only scratch repos (a bare clone of the cache with branch `eval/<id>`, the
planted bug committed on it), the pull-request flow, app requests and pruning off, and its
workspace, run records and log in the task's scratch folder: nothing reaches Forgejo or the real
git-agent. The tool is called over MCP; the proposal branch it pushes is checked out, hidden tests
added (mined tasks), and the grade run. Tokens come from git-agent's run record (git-agent#18),
kept with the tool's report in `pipeline/<task>.<attempt>/`. One run a night (`repeats = 1`).

## Tasks

`tasks/<kind>/<id>.toml`, kinds `fix`, `feature`, `tests`, `review`, `plan`, `pipeline`. Two fix
tasks span two files (`cloud-chat-token-counts-two-providers`,
`rag-common-search-threshold-and-text`: a bug planted in each, both test classes graded):

```toml
id = "ai-router-session-id-null"
kind = "fix"
repo = "Ai-router"                 # git-agent's name; its bare cache must exist
base = "<commit before the fix>"
fix = "<the fix commit>"
instruction = "SessionIdExtractor throws when …; make it fall back to …"
files = ["src/main/java/…/SessionIdExtractor.java"]
hidden_tests = ["src/test/java/…/SessionIdExtractorTest.java"]
grade = "./gradlew test --tests '…SessionIdExtractorTest' -x spotlessApply -x spotlessCheck -x jacocoTestCoverageVerification -q --console=plain"
timeout = 900
java = "21"                        # optional: the JDK the grade runs on, for an older commit
```

A Java task's grade skips Spotless and the coverage gate: an older commit's google-java-format
doesn't run on today's JDK, and the gate isn't what's graded. `java` picks an installed SDKMAN JDK
(`~/.sdkman/candidates/java/<version>*`), so a commit from before Java 27 builds on the JDK it was
written for (Lombok 1.18.34, in June's builds, needs 21).

## Finding and checking tasks

```bash
python3 -m evals.candidates > candidates.tsv   # commits with 1-3 source files and their tests
./run.py --tasks <dir> --verify                # each fix/feature task: fails without its fix,
                                               # passes with it (no model)
```

**Planted bugs** (user's choice, 2026-11-21: most real fixes are in files too large for a 32k
context): a fix task can instead start at a commit and plant a bug with `[[plant]]` tables (`file`,
`find` occurring once, `replace`); the model sees the bugged file and the repo's own tests grade it.
`--verify` checks the tests fail with the bug and pass without it.

## Nightly

A login agent on defiant, `com.lantz.evals-nightly` (`ops/com.lantz.evals-nightly.plist`, installed
with `ops/install-nightly.sh`), runs `ops/nightly.sh` at 02:00: every task against each role's
current model, from a clean copy of `ai/evals` at `origin/master` (`~/ai-env/evals/src`, never this
checkout), then the report is rebuilt. One run at a time (`~/ai-env/evals/nightly.lock`); each
run's output is `~/ai-env/evals/logs/<time>.log`, kept 60 days.

```bash
launchctl kickstart gui/$(id -u)/com.lantz.evals-nightly   # a full run now
ops/nightly.sh --role coder --model qwen3.9:32b             # a candidate, from the clean copy
```

Not a Forgejo scheduled workflow, as first planned: the runner stops a job after 2 hours and takes
one job at a time, so a 1½–3 hour run would be cut off and would hold up CI checks meanwhile.

## The report

Every run into `~/ai-env/evals/results/` rebuilds `~/ai-env/evals/report/index.html`, which the
router serves at **`/evals/`** (linked from the dashboard). It shows, per role, the latest score
against the previous run, the last-7-runs average and the baseline; each task's recent results as
a strip; the slowest tasks; and candidate runs apart. A run is marked **regressed** when a role
passed more than two tasks fewer than its 7-run average, or a task that passed five runs running
now fails; each run's verdict is also a line in `~/ai-env/evals/results.log`.

```bash
python3 -m evals.report                      # rebuild it
python3 -m evals.report --baseline <run id>  # mark a run as its roles' baseline (before a model swap)
```

A run given its own `--out` folder name is a trial and stays out of the report.

## Grading

| Kind | The model gets | Scored |
|---|---|---|
| `fix`, `feature` | the instruction and the files it may change | 1 if the grade command passes (hidden tests from the fix commit, or the repo's own tests for a planted bug), else 0 |
| `tests` | the class (`subject`) and an empty test file; the class's own tests are removed (`remove`) | 0 unless its tests pass; then the line coverage JaCoCo reports for the class, as a share of `min_coverage` (0.8), capped at 1; passes at the minimum |
| `review` (critic) | the bugged file with line numbers | found when it cites the planted line (± 3) or quotes the planted code, or the judge says it described `expected`; 1 if found, minus 0.25 per clearly false claim (judge) |
| `plan` (planner) | the instruction and the repo's notes (`files`, 40,000 characters at most) | the judge's share of the `rubric` covered; passes at 0.6 |

The judge is the `judge` role (gpt-oss on defiant), asked for JSON; it always runs its own model,
even in a candidate run. A change to the judge, like a change to a model, needs a new baseline.

## Retrieval eval (Ai-router#13)

`./retrieval.py` measures the router's retrieval, not a model: recall@1, @5 and @20 and MRR of two
golden question sets, each asked in the vector order and in the reranker's.
- `retrieval/documents.tsv` (50 questions): the RAG collection (the alias `documents`), through the router's
  `GET /api/rag/search` (both orders in one call). Stable sources only (the wikis and the
  documentation mirrors); news items are pruned after 90 days.
- `retrieval/code.tsv` (17 questions): code search (`cluster.code-search.collection`), through `GET /api/code/search` with
  `rerank=false` and without.

Each question names the document(s) that answer it as paths with fnmatch patterns and `|`
alternatives (a wiki keeps several copies of a page under hash suffixes). Both endpoints answer
only on the router's host, so run it on defiant. A run is saved as JSON in
`~/ai-env/evals/retrieval/` and printed against the one before it, so a change of embedding model,
chunking, reranker or threshold shows up as numbers.

```bash
./retrieval.py                 # both sets
./retrieval.py --set code      # one
```

Baseline, 2026-11-22 (all-MiniLM-L6-v2, bge-reranker-v2-m3):

| set | order | R@1 | R@5 | R@20 | MRR |
|---|---|---|---|---|---|
| documents | vector | 0.48 | 0.76 | 0.86 | 0.60 |
| documents | reranked | 0.50 | 0.78 | 0.86 | 0.61 |
| code | vector | 0.41 | 0.88 | 1.00 | 0.59 |
| code | reranked | 0.29 | 0.88 | 0.94 | 0.51 |

Every expected document was checked to be in Qdrant, so the misses are retrieval's: the large
pages (Picard, Data, Tony Stark, Peter Parker, the Death Star) lose to small pages that match the
question's words more closely, and the reranker lowers code search's rank-1 accuracy.

## Licence

This project is licensed under the GNU General Public License, version 3 or later (GPL-3.0-or-later). See [LICENSE](LICENSE).
