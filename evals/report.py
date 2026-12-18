# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""The report (step 4 of the plan): index.html in ~/ai-env/evals/report, which the router serves
at /evals/. Per role, the latest run's score against the previous run, the last-7-runs average and
the baseline; per task, a strip of its recent results; the slowest tasks; candidate runs apart.
A run is marked "regressed" when a role passed more than two tasks fewer than its 7-run average,
or a task that passed in every run of five runs running now fails in every run; the same verdict
goes to results.log. Since evals#1 a run can run each task several times: a task's result in a run
is the share of its runs that passed, a role's "passed" the sum of those, with the spread (fewest
and most passed in one of the run's attempts). Runs are compared only with runs of the same
sampling (production or fixed) and prompt version.

    python3 -m evals.report        # rebuild the report from every run in ~/ai-env/evals/results
    python3 -m evals.report --baseline <run>   # mark a run as its roles' baseline
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .runner import roles_of

HOME = Path.home() / "ai-env" / "evals"
RESULTS = HOME / "results"
REPORT = HOME / "report"
LOG = HOME / "results.log"
WINDOW = 7
STRIP = 14
STREAK = 5


@dataclass
class Run:
    """One run's results. A candidate run (its id ends in -<model>) tries another model."""

    id: str
    rows: list[dict]
    candidate: str = ""
    baseline: bool = False
    roles: dict = field(default_factory=dict)

    def role(self, name: str) -> dict:
        return self.roles.get(name, {})

    def kind(self, role: str) -> tuple:
        """What a role's results are comparable by: its sampling and prompt version."""
        rows = [r for r in self.rows if r["role"] == role]
        return (
            self.role(role).get("sampling", "fixed"),
            max((r.get("prompt_version", 1) for r in rows), default=1),
        )

    def rate(self, task: str) -> float | None:
        """The share of a task's runs that passed, or None when it didn't run."""
        rows = [r for r in self.rows if r["task"] == task]
        return sum(bool(r["passed"]) for r in rows) / len(rows) if rows else None


def load_runs(results: Path = RESULTS) -> list[Run]:
    """Every run with results, oldest first."""
    runs = []
    for folder in sorted(p for p in results.iterdir() if p.is_dir()) if results.exists() else []:
        lines = folder / "results.jsonl"
        if not lines.exists() or not folder.name[:8].isdigit():
            continue  # a run given its own --out name is a trial, not history
        rows = [json.loads(l) for l in lines.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        parts = folder.name.split("-", 2)
        candidate = parts[2] if len(parts) == 3 and parts[0].isdigit() else ""
        runs.append(Run(folder.name, rows, candidate, (folder / "BASELINE").exists(), roles_of(rows)))
    return runs


def regressions(history: list[Run]) -> list[str]:
    """What dropped in the newest of these (nightly) runs, in words; [] when nothing did. Each role
    is compared only with earlier runs of the same sampling and prompt version."""
    if len(history) < 2:
        return []
    latest = history[-1]
    found = []
    for role, now in latest.roles.items():
        same = [r for r in history[:-1] if r.role(role) and r.kind(role) == latest.kind(role)]
        before = [r.role(role)["passed"] for r in same[-WINDOW:]]
        if before and sum(before) / len(before) - now["passed"] > 2:
            found.append(
                f"{role}: {now['passed']:g} passed, the last {len(before)} runs averaged"
                f" {sum(before) / len(before):.1f}"
            )
        for task in sorted({r["task"] for r in latest.rows if r["role"] == role}):
            if latest.rate(task) != 0:
                continue
            streak = [r.rate(task) for r in same[-STREAK:]]
            if len(streak) == STREAK and all(x == 1 for x in streak):
                found.append(f"{task} fails after passing {STREAK} runs running")
    return found


def _passed_cell(s: dict) -> str:
    """"12.33/23 (11–14, 3 runs, production)", or "12/23" for one run."""
    text = f"{s['passed']:g}/{s['tasks']}"
    if s.get("repeats", 1) > 1:
        low, high = s.get("spread", [0, 0])
        text += f" ({low:g}–{high:g}, {s['repeats']} runs, {s.get('sampling', 'fixed')})"
    elif s.get("sampling") == "production":
        text += " (production)"
    return text


def _score(s: dict) -> str:
    return f"{s['score'] / s['tasks']:.2f}" if s else "—"


def render(runs: list[Run], now: datetime | None = None) -> str:
    """The report page."""
    nightly = [r for r in runs if not r.candidate]
    candidates = [r for r in runs if r.candidate]
    out = [_HEAD, f"<h1>Coding evals</h1><p class=muted>Built {(now or datetime.now()):%Y-%m-%d %H:%M}"
           f" from {len(runs)} run(s). Plan: cluster-build docs/Coding_Eval_Plan.md.</p>"]
    if not nightly:
        out.append("<p>No runs yet.</p>")
    else:
        latest = nightly[-1]
        drops = regressions(nightly)
        status = (
            "<span class='bad'>regressed</span>: " + "; ".join(html.escape(d) for d in drops)
            if drops else "<span class='good'>no regression</span>"
        )
        out.append(f"<h2>Latest run <code>{html.escape(latest.id)}</code></h2><p>{status}</p>")
        out.append(_roles_table(latest, nightly))
        out.append(_tasks_table(nightly))
        out.append(_slowest(latest))
    if candidates:
        out.append("<h2>Candidate runs</h2><table><tr><th>Run</th><th>Role</th><th>Model</th>"
                   "<th>Passed</th><th>Score</th><th>Current model, same run date</th></tr>")
        for run in reversed(candidates):
            for role, s in run.roles.items():
                ref = next((r for r in reversed(nightly) if r.id[:8] <= run.id[:8] and r.role(role)), None)
                out.append(
                    f"<tr><td><code>{html.escape(run.id)}</code></td><td>{role}</td>"
                    f"<td>{html.escape(s['model'])}</td><td>{_passed_cell(s)}</td>"
                    f"<td>{_score(s)}</td><td>{_score(ref.role(role)) if ref else '—'}</td></tr>"
                )
        out.append("</table>")
    out.append("</body></html>\n")
    return "\n".join(out)


def _roles_table(latest: Run, nightly: list[Run]) -> str:
    rows = ["<table><tr><th>Role</th><th>Model</th><th>Passed (spread)</th><th>Score</th>"
            f"<th>Previous</th><th>Last {WINDOW} avg</th><th>Baseline</th></tr>"]
    for role, s in sorted(latest.roles.items()):
        prev = next((r.role(role) for r in reversed(nightly[:-1]) if r.role(role)), {})
        window = [r.role(role) for r in nightly[-WINDOW:] if r.role(role)]
        avg = sum(w["score"] / w["tasks"] for w in window) / len(window)
        base = next((r.role(role) for r in reversed(nightly) if r.baseline and r.role(role)), {})
        rows.append(
            f"<tr><td>{role}</td><td>{html.escape(s['model'])}</td><td>{_passed_cell(s)}</td>"
            f"<td><b>{_score(s)}</b></td><td>{_score(prev)}</td><td>{avg:.2f}</td>"
            f"<td>{_score(base)}</td></tr>"
        )
    return "\n".join(rows + ["</table>"])


def _tasks_table(nightly: list[Run]) -> str:
    recent = nightly[-STRIP:]
    tasks = sorted({row["task"] for run in recent for row in run.rows})
    rows = [f"<h2>Tasks</h2><p class=muted>Oldest to newest, last {len(recent)} run(s):"
            " ■ passed, ◧ passed in some of its runs, □ failed, ✕ error, · not run.</p><table><tr><th>Task</th><th>Kind</th>"
            "<th>History</th><th>Latest score</th><th>Latest</th></tr>"]
    for task in tasks:
        cells, last = [], None
        for run in recent:
            rows_of = [r for r in run.rows if r["task"] == task]
            row = rows_of[-1] if rows_of else None
            last = row or last
            rate = run.rate(task)
            cells.append(
                "<span class=mut>·</span>" if row is None
                else "<span class=bad>✕</span>" if all(r["error"] for r in rows_of)
                else "<span class=good>■</span>" if rate == 1
                else "<span class=bad>□</span>" if rate == 0
                else "<span class=part>◧</span>"
            )
        detail = html.escape(_detail(last)[:140]) if last else ""
        rows.append(
            f"<tr><td><code>{html.escape(task)}</code></td><td>{last['kind'] if last else ''}</td>"
            f"<td class=strip>{''.join(cells)}</td><td>{last['score'] if last else ''}</td>"
            f"<td class=muted>{detail}</td></tr>"
        )
    return "\n".join(rows + ["</table>"])


def _detail(row: dict) -> str:
    """A result's one line: its error, else the grader's first line."""
    if row["error"]:
        return row["error"]
    return row["grader"].splitlines()[0] if row["grader"] else ""


def _slowest(latest: Run) -> str:
    rows = ["<h2>Slowest tasks, latest run</h2><table><tr><th>Task</th><th>Seconds</th>"
            "<th>Model seconds</th><th>Prompt tokens</th><th>Output tokens</th></tr>"]
    for row in sorted(latest.rows, key=lambda r: -r["seconds"])[:8]:
        rows.append(
            f"<tr><td><code>{html.escape(row['task'])}</code></td><td>{row['seconds']}</td>"
            f"<td>{row['model_seconds']}</td><td>{row['prompt_tokens']}</td>"
            f"<td>{row['output_tokens']}</td></tr>"
        )
    return "\n".join(rows + ["</table>"])


def write(results: Path = RESULTS, report: Path = REPORT, log: Path = LOG) -> list[str]:
    """Rebuilds the report; appends the newest nightly run's verdict to results.log once."""
    runs = load_runs(results)
    report.mkdir(parents=True, exist_ok=True)
    (report / "index.html").write_text(render(runs))
    nightly = [r for r in runs if not r.candidate]
    drops = regressions(nightly)
    if nightly:
        latest = nightly[-1]
        line = (f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{latest.id}\t"
                + ("REGRESSED: " + "; ".join(drops) if drops else "ok") + "\t"
                + " ".join(f"{k}={v['passed']:g}/{v['tasks']}" for k, v in sorted(latest.roles.items())))
        seen = log.read_text() if log.exists() else ""
        if f"\t{latest.id}\t" not in seen:
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as f:
                f.write(line + "\n")
    return drops


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m evals.report", description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--baseline", help="mark this run as its roles' baseline")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    if args.baseline:
        folder = args.results / args.baseline
        if not (folder / "results.jsonl").exists():
            print(f"No run {args.baseline} in {args.results}", file=sys.stderr)
            return 2
        (folder / "BASELINE").write_text(f"{datetime.now():%Y-%m-%d %H:%M}\n")
    drops = write(args.results, args.report, args.results.parent / "results.log")
    print(f"Report: {args.report / 'index.html'}" + (f"; regressed: {'; '.join(drops)}" if drops else ""))
    return 0


_HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Coding evals</title>
<style>
:root { --bg:#fbfaf7; --fg:#1f1d1a; --muted:#7a746b; --line:#e5e0d6; --good:#2f7d4f; --bad:#b4442c; }
@media (prefers-color-scheme: dark) { :root { --bg:#17181a; --fg:#e8e6e1; --muted:#9a958c;
  --line:#2c2e31; --good:#6cc28f; --bad:#ef8a6f; } }
body { background:var(--bg); color:var(--fg); font:14px/1.5 -apple-system,system-ui,sans-serif;
  margin:0 auto; padding:16px; max-width:1100px; }
h1 { font-size:22px; margin:8px 0 2px; } h2 { font-size:16px; margin:26px 0 8px; }
table { border-collapse:collapse; width:100%; display:block; overflow-x:auto; }
th, td { text-align:left; padding:5px 10px 5px 0; border-bottom:1px solid var(--line);
  vertical-align:top; white-space:nowrap; }
td.muted { white-space:normal; } .muted, .mut { color:var(--muted); } .good { color:var(--good); }
.bad { color:var(--bad); } .part { color:#b8860b; } .strip { letter-spacing:2px; font-size:13px; } code { font-size:12.5px; }
a { color:inherit; }
</style></head><body><p class=muted><a href="/">← Cluster dashboard</a></p>"""


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
