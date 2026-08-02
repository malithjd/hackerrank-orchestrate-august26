"""Make `router` importable no matter where pytest is invoked from.

Supports both `pytest code/tests/` from the repo root and `pytest tests/` from
inside code/.
"""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
