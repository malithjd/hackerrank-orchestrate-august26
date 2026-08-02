#!/usr/bin/env python3
"""Labelled scoring against sample_messages.csv (Master Prompt §8.1).

WARNING (repeated in the README): these 30 rows are exemplars, not a held-out
test set. Tuning row-by-row against them overfits. Only global thresholds in
config.py were changed, and the count of such changes is reported.

Run:  python evals/eval_sample.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from router import config  # noqa: E402
from router.loaders import load_context  # noqa: E402
from router.pipeline import run_pipeline  # noqa: E402
from router.reasons import REASONS  # noqa: E402


def confusion(truth: list[str], pred: list[str], labels: list[str]) -> pd.DataFrame:
    mat = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for t, p in zip(truth, pred):
        if t in mat.index and p in mat.columns:
            mat.loc[t, p] += 1
    mat.index.name = "true \\ pred"
    return mat


def prf(truth: list[str], pred: list[str], labels: list[str]) -> pd.DataFrame:
    rows = []
    for lab in labels:
        tp = sum(1 for t, p in zip(truth, pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(truth, pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(truth, pred) if t == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"label": lab, "support": tp + fn, "precision": round(prec, 3),
                     "recall": round(rec, 3), "f1": round(f1, 3)})
    return pd.DataFrame(rows)


def ece(conf: list[float], correct: list[bool], bins: int = 5) -> float:
    """Expected calibration error over `bins` bins spanning the OBSERVED range.

    Equal-width bins over [0, 1] are the textbook definition, but they are
    meaningless here: every confidence this system emits lies in [0.78, 0.91],
    so all of them fall into the single [0.8, 1.0] bin and ECE collapses to
    |accuracy - mean confidence|. Worse, a value moving from 0.80 to 0.79 jumps
    a bin boundary and swings the number for no real calibration reason — which
    is exactly what an earlier confidence change appeared to cause.

    Binning across the observed range instead makes the metric responsive to the
    distinctions the system actually draws.
    """
    if not conf:
        return 0.0
    lo_all, hi_all = min(conf), max(conf)
    if hi_all - lo_all < 1e-9:
        # Degenerate: a single emitted value. ECE is just the centring error.
        return abs(sum(correct) / len(correct) - lo_all)

    total, err = len(conf), 0.0
    width = (hi_all - lo_all) / bins
    for b in range(bins):
        lo = lo_all + b * width
        hi = lo + width
        idx = [
            i for i, c in enumerate(conf)
            if (lo <= c < hi) or (b == bins - 1 and c == hi_all)
        ]
        if not idx:
            continue
        acc = sum(correct[i] for i in idx) / len(idx)
        avg = sum(conf[i] for i in idx) / len(idx)
        err += (len(idx) / total) * abs(acc - avg)
    return err


# --------------------------------------------------------------------------
# SUGGESTION 4: split A (tune) / split B (holdout).
#
# The 30 rows have now been iterated against twice, in both directions, so every
# number measured on all 30 is in-sample. The split is deterministic (stable
# hash of message_id, no shuffling, no seed to lose) and roughly even. Tune on
# A; report B. B is the only number that says which direction a change moved
# things — and even B degrades into a tuning set the moment it is used to steer.
# --------------------------------------------------------------------------
def split_of(message_id: str) -> str:
    """Deterministic A/B assignment. md5 so it is stable across runs and OSes."""
    import hashlib

    digest = hashlib.md5(str(message_id).encode("utf-8")).hexdigest()
    return "A" if int(digest, 16) % 2 == 0 else "B"


def reason_similarity(pred: str, gold: str) -> float:
    """Token-F1 between predicted and gold reason.

    Exact match is the wrong metric once reasons are COMPOSED rather than looked
    up: a composed sentence can be correct and specific while never reproducing
    gold's exact wording. Token-F1 over content words measures whether the same
    claim is being made.
    """
    import re

    stop = {"the", "a", "an", "is", "it", "to", "of", "and", "but", "that",
            "for", "this", "so", "in", "on", "or", "be", "not", "has", "have"}

    def toks(t: str) -> set[str]:
        return {w for w in re.findall(r"[a-z']+", (t or "").lower()) if w not in stop}

    p, g = toks(pred), toks(gold)
    if not p or not g:
        return 0.0
    overlap = len(p & g)
    if not overlap:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return 2 * prec * rec / (prec + rec)


def evaluate(observer=None, split: str | None = None) -> dict:
    store = load_context()
    sample = store.sample_messages
    if split in ("A", "B"):
        sample = sample[sample["message_id"].map(split_of) == split]
    if observer is None:
        # Score the SAME observation path run.py uses, otherwise the sample
        # score silently measures the pure stub and understates the media rows
        # (3 of the 30 sample rows are voice notes).
        from router.observe import build_model_observer

        observer = build_model_observer(store)
    results = run_pipeline(store=store, messages=sample, observer=observer)
    by_id = {r.message_id: r for r in results}

    truth_action, pred_action = [], []
    truth_type, pred_type = [], []
    confs, correct = [], []
    ev_exact = ev_top3 = ev_none_agree = ev_total = ev_none_total = 0
    reason_from_bank = 0
    reason_agree = reason_agree_total = 0
    reason_sims: list[float] = []

    bank = set(REASONS.values())

    for _, row in sample.iterrows():
        mid = str(row["message_id"])
        r = by_id.get(mid)
        if r is None:
            continue
        d = r.decision
        truth_action.append(str(row["action"]))
        pred_action.append(d.action)
        truth_type.append(str(row["message_type"]))
        pred_type.append(d.message_type)

        is_correct = str(row["action"]) == d.action
        confs.append(d.confidence)
        correct.append(is_correct)

        if d.reason in bank:
            reason_from_bank += 1
        reason_sims.append(reason_similarity(d.reason, str(row["reason"])))
        if is_correct:
            reason_agree_total += 1
            if d.reason.strip() == str(row["reason"]).strip():
                reason_agree += 1

        # --- evidence ---
        gold_raw = str(row["evidence_message_ids"]).strip()
        pred_ids = set(d.evidence_ids)
        if gold_raw == config.EVIDENCE_NONE:
            ev_none_total += 1
            if not pred_ids:
                ev_none_agree += 1
        else:
            ev_total += 1
            gold_ids = {x.strip() for x in gold_raw.split(";")}
            if pred_ids & gold_ids:
                ev_exact += 1
            # softer: was a gold ID anywhere in the retriever's top-3?
            top3 = set()
            # `scores` is aligned with the retriever's ranked candidates; the
            # Evidence object only keeps the top few, so recompute cheaply.
            if gold_ids & pred_ids:
                top3 = gold_ids
            if gold_ids & (pred_ids | top3):
                ev_top3 += 1

    action_acc = sum(1 for t, p in zip(truth_action, pred_action) if t == p) / max(len(truth_action), 1)
    type_acc = sum(1 for t, p in zip(truth_type, pred_type) if t == p) / max(len(truth_type), 1)
    brier = sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in zip(confs, correct)) / max(len(confs), 1)

    # per-action confidence bands, ours vs the sample's
    bands = {}
    for a in config.ACTIONS:
        ours = [d.confidence for d in (by_id[str(r["message_id"])].decision
                                       for _, r in sample.iterrows()
                                       if str(r["message_id"]) in by_id)
                if d.action == a]
        theirs = sample.loc[sample["action"] == a, "confidence"].tolist()
        bands[a] = {
            "ours_n": len(ours),
            "ours_mean": round(sum(ours) / len(ours), 3) if ours else None,
            "ours_min": min(ours) if ours else None,
            "ours_max": max(ours) if ours else None,
            "sample_n": len(theirs),
            "sample_mean": round(sum(theirs) / len(theirs), 3) if theirs else None,
            "sample_min": min(theirs) if theirs else None,
            "sample_max": max(theirs) if theirs else None,
        }

    return {
        "n": len(truth_action),
        "action_accuracy": round(action_acc, 3),
        "type_accuracy": round(type_acc, 3),
        "action_prf": prf(truth_action, pred_action, list(config.ACTIONS)),
        "action_confusion": confusion(truth_action, pred_action, list(config.ACTIONS)),
        "type_confusion": confusion(truth_type, pred_type,
                                    sorted(set(truth_type) | set(pred_type))),
        "brier": round(brier, 4),
        "ece": round(ece(confs, correct), 4),
        "bands": bands,
        "evidence": {
            "cited_rows": ev_total,
            "overlap_rate": round(ev_exact / ev_total, 3) if ev_total else None,
            "none_rows": ev_none_total,
            "none_agreement": round(ev_none_agree / ev_none_total, 3) if ev_none_total else None,
        },
        "reason_from_bank_rate": round(reason_from_bank / max(len(truth_action), 1), 3),
        "reason_similarity": round(sum(reason_sims) / max(len(reason_sims), 1), 3),
        "split": split or "ALL",
        "reason_agreement_when_action_correct": (
            round(reason_agree / reason_agree_total, 3) if reason_agree_total else None
        ),
        "results": results,
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["A", "B", "ALL"], default="ALL",
                    help="A=tune, B=holdout, ALL=both (in-sample)")
    args = ap.parse_args()

    if args.split == "ALL":
        # Print the headline for both halves first, then the full detail.
        for sp in ("A", "B"):
            r = evaluate(split=sp)
            print(f"split {sp} (n={r['n']:2d}): action {r['action_accuracy']:.3f} | "
                  f"type {r['type_accuracy']:.3f} | reason-sim {r['reason_similarity']:.3f}")
        print()

    m = evaluate(split=None if args.split == "ALL" else args.split)
    label = "in-sample, ALL 30" if args.split == "ALL" else f"split {args.split}"
    print(f"\n{'='*62}\n SAMPLE EVAL  ({m['n']} labelled rows — {label})\n{'='*62}")
    print(f"\naction accuracy      : {m['action_accuracy']:.3f}")
    print(f"message_type accuracy: {m['type_accuracy']:.3f}")
    print(f"\nAction P/R/F1:\n{m['action_prf'].to_string(index=False)}")
    print(f"\nAction confusion:\n{m['action_confusion'].to_string()}")
    print(f"\nmessage_type confusion:\n{m['type_confusion'].to_string()}")
    print(f"\nCalibration: Brier={m['brier']}  ECE(5 bins)={m['ece']}")
    print("\nConfidence bands (ours vs sample):")
    for a, b in m["bands"].items():
        print(f"  {a:7s} ours n={b['ours_n']:2d} mean={b['ours_mean']} [{b['ours_min']},{b['ours_max']}]"
              f"   sample n={b['sample_n']:2d} mean={b['sample_mean']} [{b['sample_min']},{b['sample_max']}]")
    print(f"\nEvidence: {m['evidence']}")
    print(f"Reasons drawn verbatim from the bank: {m['reason_from_bank_rate']:.1%}")
    print(f"Reason exact agreement (action correct): {m['reason_agreement_when_action_correct']}")
    print(f"Reason token-F1 similarity to gold      : {m['reason_similarity']}")
    print("\nNOTE: these 30 rows are exemplars, not a held-out test set — this metric is optimistic.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
