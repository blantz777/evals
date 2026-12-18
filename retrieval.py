#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Recall@k of the router's retrieval on the golden question sets (Ai-router#13): ./retrieval.py --help."""
import sys

from evals.retrieval import main

if __name__ == "__main__":
    sys.exit(main())
