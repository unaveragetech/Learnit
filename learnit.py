#!/usr/bin/env python3
"""Learnit entry point (original filename kept as a thin shim).

Usage:
    python learnit.py [--generations 5] [--seed 42] ...
    python -m learnit [--generations 5] [--seed 42] ...

The implementation lives in the learnit/ package: tasks, teachers,
students, reflection, memory, and the teaching-loop engine.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from learnit.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
