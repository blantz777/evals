#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Which critic setup finds the planted bugs best? (git-agent#35)

Runs every review task against one setup, as a trial (its own --out folder, never in the report):

- today:    roles.toml [critic] (node m2max, model key critic), the harness's review prompt;
- brainiac: the critic role on the judge's node (ultra128, key brainiac), same prompt;
- today+ / brainiac+: the same two with the rewritten instruction (NEW_REVIEW below).

The judge is always roles.toml [judge]. Setups run one after another, never in parallel.

    experiments/critic_trial.py <setup> [--repeat 2] [--out DIR] [--task ID ...]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals import config, grading, model, runner, tasks  # noqa: E402

NEW_REVIEW = (
    "You are a code reviewer focused on correctness. Read the file line by line and check it for"
    " each of these bug classes in turn: (1) inverted or off-by-one comparisons and boundaries"
    " (<, <=, >, >=, size - 1, indexes); (2) wrong operators (&& vs ||, + vs -, min vs max, ==,"
    " !=, a dropped or extra !); (3) swapped or wrongly ordered arguments and values; (4) missing"
    " null or empty handling and wrong defaults; (5) resource leaks and state that is never reset"
    " or released; (6) a condition or branch that does the opposite of what the method's name,"
    " comments or the surrounding code say.\n"
    "For each real problem give the line number, quote the exact code of that line, say what is"
    " wrong and why it matters, as a numbered list. List only problems you are confident of, and"
    " do not report style. Say 'No issues found.' only after you have checked every class above.\n\n"
)


def new_review_prompt(path: str, text: str) -> str:
    numbered = "\n".join(f"{i:4} {line}" for i, line in enumerate(text.splitlines(), 1))
    return f"{NEW_REVIEW}File: {path}\n\n{numbered}\n"


SETUPS = {
    "today": ("critic", False),
    "brainiac": ("brainiac", False),
    "today+": ("critic", True),
    "brainiac+": ("brainiac", True),
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("setup", choices=SETUPS)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--out", type=Path)
    p.add_argument("--task", action="append")
    args = p.parse_args(argv)
    roles = config.roles(config.read_properties(config.properties_path()))
    which, new_prompt = SETUPS[args.setup]
    if which == "brainiac":
        j = roles["judge"]  # defiant's brainiac (ultra128), asked as a critic
        roles["critic"] = replace(roles["critic"], model=j.model, num_ctx=j.num_ctx, url=j.url,
                                  think=j.think, num_predict=j.num_predict)
    if new_prompt:
        grading.review_prompt = new_review_prompt
    chosen = tasks.load(tasks.TASKS_DIR, ("review",))
    if args.task:
        chosen = [t for t in chosen if t.id in args.task]
    out = args.out or Path.home() / "ai-env" / "evals" / "trials" / f"critic-{args.setup}"
    results = runner.run(
        chosen, roles,
        lambda role, prompt, m: model.chat(role, prompt, model=m, fixed=role.name == "judge"),
        f"critic-{args.setup}", out, repeat=args.repeat, sampling="production",
    )
    print(f"{args.setup}: found {sum(r.passed for r in results)}/{len(results)}; results in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
