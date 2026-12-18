# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""run.py's command line: which tasks, which roles or candidate model, where results go."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from . import config, model, pipeline, report, runner, tasks

DEFAULT_RESULTS = report.RESULTS


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run.py", description="Run the coding eval tasks against the cluster's models."
    )
    p.add_argument("--tasks", type=Path, default=tasks.TASKS_DIR, help="the tasks folder")
    p.add_argument("--kind", action="append", choices=tasks.KINDS, help="only these kinds")
    p.add_argument("--task", action="append", help="only these task ids")
    p.add_argument("--role", help="only this role's tasks")
    p.add_argument("--model", help="a candidate model for --role, instead of the role's own")
    p.add_argument("--out", type=Path, help="results folder (default ~/ai-env/evals/results/<run>)")
    p.add_argument("--cache", type=Path, default=runner.DEFAULT_CACHE, help="bare repo caches")
    p.add_argument("--work", type=Path, default=runner.DEFAULT_WORK, help="scratch clones")
    p.add_argument("--keep", action="store_true", help="keep each task's scratch clone")
    p.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="runs of each task (default 3; a task's own repeats wins), for the spread",
    )
    p.add_argument(
        "--sampling",
        choices=("production", "fixed"),
        default="production",
        help="production: the model's own temperature, as git-agent calls it (default);"
        " fixed: temperature 0 and a fixed seed. The judge is always fixed",
    )
    p.add_argument(
        "--git-agent-jar",
        type=Path,
        default=None,
        help="the git-agent jar pipeline tasks run (default: the deployed one)",
    )
    p.add_argument("--list", action="store_true", help="list the tasks and roles, run nothing")
    p.add_argument(
        "--verify",
        action="store_true",
        help="check each fix/feature task fails without its fix and passes with it; no model",
    )
    args = p.parse_args(argv)
    if args.repeat < 1:
        p.error("--repeat must be at least 1")
    if args.model and not args.role:
        p.error("--model needs --role: a candidate is compared within one role")
    return args


def main(argv: list[str] | None = None, ask: runner.Ask | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    chosen = tasks.load(args.tasks, tuple(args.kind or tasks.KINDS))
    if args.task:
        chosen = [t for t in chosen if t.id in args.task]
    if args.role:
        chosen = [t for t in chosen if t.model_role == args.role]
    if args.verify:
        bad = 0
        for t in chosen:
            if t.kind not in ("fix", "feature"):
                continue
            ok, why = runner.verify(t, args.cache, args.work)
            bad += not ok
            print(f"{'ok  ' if ok else 'BAD '} {t.id}: {why}")
        return 1 if bad else 0
    roles = config.roles(config.read_properties(config.properties_path()))
    if args.list:
        for name, role in roles.items():
            print(f"role {name}: {role.model} (num_ctx {role.num_ctx}) via {role.url}")
        for t in chosen:
            print(f"{t.id}  {t.kind}  {t.repo}@{t.base[:7]}  {t.model_role}")
        return 0
    if not chosen:
        print("No tasks match.", file=sys.stderr)
        return 2
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{args.model}" if args.model else "")
    out = args.out or DEFAULT_RESULTS / run_id
    fixed = args.sampling == "fixed"
    results = runner.run(
        chosen,
        roles,
        ask
        or (
            lambda role, prompt, m: model.chat(
                role, prompt, model=m, fixed=fixed or role.name == "judge"
            )
        ),
        run_id,
        out,
        repeat=args.repeat,
        cache=args.cache,
        work=args.work,
        model=args.model,
        keep=args.keep,
        sampling=args.sampling,
        pipeline=pipeline.Runner(args.git_agent_jar),
    )
    passed = sum(r.passed for r in results)
    print(f"{passed}/{len(results)} runs passed ({len(chosen)} tasks); results in {out}")
    if out.parent == DEFAULT_RESULTS:
        home = DEFAULT_RESULTS.parent
        drops = report.write(DEFAULT_RESULTS, home / "report", home / "results.log")
        print(f"Report: {home / 'report' / 'index.html'}"
              + ("; regressed: " + "; ".join(drops) if drops else ""))
    return 0
