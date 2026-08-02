#!/usr/bin/env python3
"""Entry point (AGENTS.md §6.4).

Equivalent to `python code/run.py`. Both work from any working directory:

    python code/main.py
    python code/run.py

The dataset is located by walking upward for a directory containing
dataset/messages.csv, so this bundle can be unpacked anywhere next to a
dataset/ folder. See router/config.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make `router` importable regardless of the caller's working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
