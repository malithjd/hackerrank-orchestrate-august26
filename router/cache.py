"""Content-hash keyed on-disk JSON cache for every model call (§5.2).

Key = sha256(prompt template version + model id + the exact input payload).
A second run makes zero network calls, which is what makes both the eval loop
and invariant #12 (byte-identical reruns) work.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from router import config

log = logging.getLogger(__name__)


def cache_key(kind: str, payload: Any) -> str:
    blob = json.dumps(
        {
            "kind": kind,
            "prompt_version": config.PROMPT_VERSION,
            "model": config.MODEL_ID,
            "payload": payload,
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class JsonCache:
    """One JSON file per message_id, holding every channel's observation."""

    def __init__(self, directory: Path | None = None, enabled: bool = True):
        self.dir = directory or config.OBSERVATIONS_DIR
        self.enabled = enabled
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path(self, message_id: str) -> Path:
        return self.dir / f"{message_id}.json"

    def get(self, message_id: str, key: str) -> dict | None:
        if not self.enabled:
            return None
        path = self._path(message_id)
        if not path.exists():
            self.misses += 1
            return None
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("cache read failed for %s: %s", message_id, exc)
            self.misses += 1
            return None
        entry = blob.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        return entry

    def put(self, message_id: str, key: str, value: dict) -> None:
        path = self._path(message_id)
        blob: dict[str, Any] = {}
        if path.exists():
            try:
                blob = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                blob = {}
        blob[key] = value
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(blob, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(path)
