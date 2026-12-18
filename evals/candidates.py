# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Candidate tasks from the repos' history (step 2 of the plan): commits that change one to three
source files together with their tests, which make a fix or feature task whose hidden tests are
that commit's own. It only lists them; each chosen task is then checked by running its grade with
the fix applied (must pass) and without it (must fail).

    python3 -m evals.candidates [--repo Ai-router] [--max-files 3] > candidates.tsv
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .runner import DEFAULT_CACHE, git

FIX_WORDS = re.compile(r"\b(fix|fixes|fixed|bug|broken|wrong|crash|npe|null|regression)\b", re.I)
_MAIN = re.compile(r"^src/main/.+\.(java|kt|py|ts|tsx|js|jsx)$|^[\w-]+\.py$")
_TEST = re.compile(r"^src/test/.+(Test|Tests)\.(java|kt)$|(^|/)test_\w+\.py$|\.test\.(ts|tsx|js)$")


@dataclass(frozen=True)
class Candidate:
    repo: str
    commit: str
    parent: str
    kind: str  # "fix" or "feature", guessed from the subject
    main: tuple[str, ...]
    tests: tuple[str, ...]
    subject: str

    def tsv(self) -> str:
        return "\t".join(
            [self.repo, self.commit[:10], self.kind, ",".join(self.main), ",".join(self.tests),
             self.subject]
        )


def candidates(repo: str, cache: Path = DEFAULT_CACHE, max_files: int = 3) -> list[Candidate]:
    """The repo's non-merge commits on master that change 1..max_files source files and at least one
    test (added or modified), and nothing else but docs."""
    out = git(cache / f"{repo}.git", "log", "--no-merges", "--format=@@%H %P %s",
              "--name-status", "master")
    found = []
    for block in out.split("@@")[1:]:
        lines = [l for l in block.splitlines() if l.strip()]
        commit, parent, *rest = lines[0].split(" ")
        subject = " ".join(rest)
        main, tests, other = [], [], []
        for line in lines[1:]:
            status, _, path = line.partition("\t")
            path = path.split("\t")[-1]
            if _TEST.search(path) and status[0] in "AM":
                tests.append(path)
            elif _MAIN.search(path) and status[0] == "M":
                main.append(path)
            elif not path.endswith(".md"):
                other.append(path)
        if tests and 1 <= len(main) <= max_files and not other:
            kind = "fix" if FIX_WORDS.search(subject) else "feature"
            found.append(Candidate(repo, commit, parent, kind, tuple(main), tuple(tests), subject))
    return found


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m evals.candidates", description=__doc__)
    p.add_argument("--repo", action="append", help="only these repos (git-agent's names)")
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--max-files", type=int, default=3)
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    repos = args.repo or sorted(c.name[:-4] for c in args.cache.glob("*.git"))
    print("repo\tcommit\tkind\tmain\ttests\tsubject")
    for repo in repos:
        for c in candidates(repo, args.cache, args.max_files):
            print(c.tsv())
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
