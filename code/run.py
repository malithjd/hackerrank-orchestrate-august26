#!/usr/bin/env python3
"""Single entrypoint: `python run.py` -> dataset/output.csv

Flags:
  --stub-observations   force the regex stub (no API calls, no ASR)
  --no-cache            re-observe even when a cached observation exists
  --limit N             observe/route only the first N messages (smoke test)
  --no-media            skip image + audio observation (text channel only)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Make `router` importable regardless of the caller's working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from router import config
from router.env import load_dotenv
from router.loaders import load_context
from router.pipeline import dump_traces, run_pipeline, summarize, write_output

# Populate the environment from a root .env before anything reads a key.
load_dotenv()


def build_observer(args, store) -> tuple[object, str]:
    """Pick the observation path and say plainly which one is in use.

    Note that the absence of an API key does NOT force the pure stub: ASR is
    local, so the Observer still transcribes voice notes and only the text and
    image channels degrade to regexes. --stub-observations is the way to get
    the fully offline path.
    """
    if args.stub_observations:
        from router.observe_stub import observe_message_stub
        return observe_message_stub, "stub only (forced by --stub-observations)"

    try:
        from router.observe import build_observer_object
    except ImportError as exc:
        from router.observe_stub import observe_message_stub
        return observe_message_stub, f"stub only (observation layer unavailable: {exc})"

    obj = build_observer_object(store, use_cache=not args.no_cache, with_media=not args.no_media)
    if os.environ.get("ANTHROPIC_API_KEY"):
        return obj, f"model ({config.MODEL_ID}) for text+image, local ASR for voice"
    return obj, "regex stub for text+image (ANTHROPIC_API_KEY unset), local ASR for voice"


def main() -> int:
    parser = argparse.ArgumentParser(description="Message Notification Router")
    parser.add_argument("--stub-observations", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-media", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    store = load_context()
    observer, mode = build_observer(args, store)
    print(f"Observation mode: {mode}")

    # Observation is the only network-bound stage; fill the cache in parallel
    # first (§6), then route sequentially from cache so the run stays ordered
    # and deterministic.
    if hasattr(observer, "prewarm"):
        msgs = store.messages if args.limit is None else store.messages.head(args.limit)
        observer.prewarm(msgs)
        observer = observer.observe

    results = run_pipeline(store=store, observer=observer, limit=args.limit)

    if args.limit is None:
        write_output(results, store)
        print(f"Wrote {config.OUTPUT_CSV.relative_to(config.ROOT)} ({len(results)} rows) — validation passed.")
    else:
        print(f"--limit {args.limit}: skipped writing output.csv (partial run)")

    dump_traces(results)
    print(summarize(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
