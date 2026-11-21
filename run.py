#!/usr/bin/env python3
"""Runs the coding eval tasks against the cluster's models: ./run.py --help."""
import sys

from evals.cli import main

if __name__ == "__main__":
    sys.exit(main())
