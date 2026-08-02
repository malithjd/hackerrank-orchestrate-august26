"""Load secrets from a root .env file into the process environment.

Secrets are read from environment variables only (§6.3 / AGENTS.md rule 4).
This module just makes a root .env populate that environment, so the key never
has to be exported by hand.

Deliberately dependency-free: a six-line parser beats adding python-dotenv for
this. Values already present in the real environment always win, so an exported
variable is never silently overridden by a stale file.

Nothing here ever logs a value.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


def load_dotenv(path: Path | None = None, override: bool = False) -> list[str]:
    """Load KEY=VALUE pairs from `path`. Returns the NAMES loaded, never values."""
    from router import config

    if path is None:
        # Look at the repo root first, then inside code/ — the submitted
        # bundle may carry its own .env next to run.py.
        for candidate in (config.ROOT / ".env", config.CODE_DIR / ".env"):
            if candidate.exists():
                path = candidate
                break
        else:
            return []
    if not path.exists():
        return []

    loaded: list[str] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        log.warning("could not read %s: %s", path.name, exc)
        return []

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        # Strip one layer of matching quotes.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if not key:
            continue
        if key in os.environ and not override:
            continue
        os.environ[key] = value
        loaded.append(key)

    if loaded:
        log.info("loaded %d variable(s) from %s: %s", len(loaded), path.name, ", ".join(loaded))
    return loaded
