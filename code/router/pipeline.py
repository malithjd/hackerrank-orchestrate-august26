"""Orchestration end to end (Master Prompt §5.7).

load -> observe (cached) -> featurize -> retrieve -> decide -> write -> validate
"""

from __future__ import annotations

import csv
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from router import config
from router.decide import Decision, Evidence, decide
from router.features import compute_features
from router.loaders import ContextStore, load_context
from router.observe_stub import observe_message_stub
from router.reasons import PATTERN_MUTE_REASONS
from router.retrieval import EvidenceRetriever
from router.schemas import MessageObservation
from router.validate import validate_output

log = logging.getLogger(__name__)


@dataclass
class RowResult:
    message_id: str
    decision: Decision
    features: Any
    observation: MessageObservation


def read_template_order(path: Path) -> list[str]:
    """The output.csv template ships a fixed (shuffled) ID order. Preserve it."""
    if not path.exists():
        return []
    try:
        tmpl = pd.read_csv(path)
    except Exception:
        return []
    if "message_id" not in tmpl.columns:
        return []
    return [str(x) for x in tmpl["message_id"].tolist()]


def _query_text(msg: Any, obs: MessageObservation) -> str:
    """Text used for retrieval: typed text, or the ASR transcript for voice."""
    text = msg.get("message_text")
    text = "" if text is None or pd.isna(text) else str(text).strip()
    if text:
        return text
    if obs.transcript_text:
        return obs.transcript_text
    return ""


def run_pipeline(
    store: ContextStore | None = None,
    messages: pd.DataFrame | None = None,
    observer=None,
    limit: int | None = None,
) -> list[RowResult]:
    """Route a set of messages. `observer(msg) -> MessageObservation`."""
    store = store or load_context()
    messages = store.messages if messages is None else messages
    observer = observer or observe_message_stub
    retriever = EvidenceRetriever(store)

    if limit is not None:
        messages = messages.head(limit)

    results: list[RowResult] = []
    for _, msg in messages.iterrows():
        obs = observer(msg)
        text = _query_text(msg, obs)
        feat = compute_features(store, msg, text=text)

        # Two-pass retrieval: an initial decision tells us whether this is a
        # pattern-mute (which cites two IDs per §5.4), then we retrieve again
        # with that hint. The decision itself is unchanged by evidence, so this
        # cannot create a feedback loop.
        provisional = decide(obs, feat, Evidence())
        hint = "pattern_mute" if (
            provisional.action == "mute" and provisional.reason_key in PATTERN_MUTE_REASONS
        ) else None
        evidence = retriever.retrieve(msg, obs, text, decision_hint=hint)
        final = decide(obs, feat, evidence)

        results.append(
            RowResult(message_id=str(msg["message_id"]), decision=final, features=feat, observation=obs)
        )
    return results


def write_output(results: list[RowResult], store: ContextStore, path: Path | None = None) -> pd.DataFrame:
    """Write dataset/output.csv in the template's ID order, then validate."""
    path = path or config.OUTPUT_CSV
    by_id = {r.message_id: r for r in results}

    order = read_template_order(path)
    known = set(by_id)
    # Template order first, then anything the template omitted (defensive).
    ordered = [m for m in order if m in known] + [m for m in by_id if m not in set(order)]

    rows = []
    for mid in ordered:
        d = by_id[mid].decision
        rows.append(
            {
                "message_id": mid,
                "action": d.action,
                "message_type": d.message_type,
                "reason": d.reason,
                "confidence": f"{d.confidence:.2f}",
                "evidence_message_ids": d.evidence_str(),
            }
        )

    df = pd.DataFrame(rows, columns=[
        "message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids",
    ])
    df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8", lineterminator="\n")

    notes = validate_output(df, store, expected_order=ordered)
    for n in notes:
        log.info("%s", n)
    return df


def dump_traces(results: list[RowResult], path: Path | None = None) -> None:
    path = path or config.TRACE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps({
                "message_id": r.message_id,
                "action": r.decision.action,
                "message_type": r.decision.message_type,
                "confidence": r.decision.confidence,
                "rule_id": r.decision.rule_id,
                "reason_key": r.decision.reason_key,
                "evidence": r.decision.evidence_ids,
                "trace": r.decision.trace,
            }, default=str) + "\n")


def summarize(results: list[RowResult]) -> str:
    """The summary table run.py prints (§5.7)."""
    lines: list[str] = []
    actions = Counter(r.decision.action for r in results)
    types = Counter(r.decision.message_type for r in results)
    rules = Counter(r.decision.rule_id for r in results)

    lines.append(f"\n{'='*62}\n ROUTING SUMMARY  ({len(results)} messages)\n{'='*62}")
    lines.append("\nBy action:")
    for a in config.ACTIONS:
        n = actions.get(a, 0)
        confs = [r.decision.confidence for r in results if r.decision.action == a]
        mean = sum(confs) / len(confs) if confs else 0.0
        lo, hi = config.CONFIDENCE_BANDS[a]
        lines.append(f"  {a:8s} {n:4d}  mean_conf={mean:.3f}  band=[{lo},{hi}]")

    lines.append("\nBy message_type:")
    for t, n in types.most_common():
        lines.append(f"  {t:18s} {n:4d}")

    lines.append("\nBy rule_id:")
    for rid, n in rules.most_common():
        lines.append(f"  {rid:20s} {n:4d}")

    cited = sum(1 for r in results if r.decision.evidence_ids)
    two = sum(1 for r in results if len(r.decision.evidence_ids) > 1)
    lines.append(f"\nEvidence: {cited}/{len(results)} cite >=1 id ({cited/max(len(results),1):.0%}), {two} cite two")

    n_default = rules.get("R_DEFAULT", 0)
    if n_default:
        ids = [r.message_id for r in results if r.decision.rule_id == "R_DEFAULT"]
        frac = n_default / max(len(results), 1)
        marker = "OK" if frac <= config.R_DEFAULT_MAX_FRACTION else "HIGH"
        lines.append(
            f"\nR_DEFAULT: {n_default} rows ({frac:.0%}, "
            f"sanity bound {config.R_DEFAULT_MAX_FRACTION:.0%}) [{marker}]"
        )
        lines.append(f"  {', '.join(ids)}")
    else:
        lines.append("\nR_DEFAULT: 0 rows")

    degraded = [r.message_id for r in results if r.observation.degraded]
    if degraded:
        lines.append(f"\nDegraded observations ({len(degraded)}): {', '.join(degraded[:20])}")
    return "\n".join(lines)
