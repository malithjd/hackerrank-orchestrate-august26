#!/usr/bin/env python3
"""AGENTS.md §6.4 entry point.

The real entrypoint is `run.py` at the repo root (Master Prompt §4). This shim
exists so that `python code/main.py` also works, since AGENTS.md names it as
the conventional Python entry point for this repo.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
