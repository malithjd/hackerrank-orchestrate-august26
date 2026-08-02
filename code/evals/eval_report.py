#!/usr/bin/env python3
"""Writes evals/report.md (Master Prompt §8.3).

Both score tables, both confusion matrices, the rule-firing histogram, the
message_type distribution vs the sample's, the R_DEFAULT rows, and the 10
lowest-confidence decisions with their traces.

Run:  python evals/eval_report.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from router import config  # noqa: E402
from router.loaders import load_context  # noqa: E402
from router.pipeline import run_pipeline  # noqa: E402

import evals.eval_sample as eval_sample  # noqa: E402


def main() -> int:
    store = load_context()
    full = run_pipeline(store=store)
    metrics = eval_sample.evaluate()

    out: list[str] = []
    w = out.append

    w("# Evaluation report")
    w("")
    w(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    w(f"Observation source: `{full[0].observation.source}`")
    w("")

    # ---------------- sample scoring ----------------
    w("## 1. Labelled scoring — `sample_messages.csv` (30 rows)")
    w("")
    w("> These 30 rows are **exemplars, not a held-out test set**. Tuning against them")
    w("> row-by-row overfits; only global thresholds in `config.py` were adjusted.")
    w("> Treat these numbers as optimistic.")
    w("")
    w(f"| metric | value |")
    w(f"|---|---|")
    w(f"| action accuracy | **{metrics['action_accuracy']:.3f}** |")
    w(f"| message_type accuracy | **{metrics['type_accuracy']:.3f}** |")
    w(f"| Brier score (confidence as P(correct)) | {metrics['brier']} |")
    w(f"| ECE (5 bins) | {metrics['ece']} |")
    w(f"| reasons drawn verbatim from the bank | {metrics['reason_from_bank_rate']:.1%} |")
    w(f"| reason agreement where action is correct | {metrics['reason_agreement_when_action_correct']} |")
    w("")
    w("### Action precision / recall / F1")
    w("")
    w(metrics["action_prf"].to_markdown(index=False))
    w("")
    w("### Action confusion matrix")
    w("")
    w(metrics["action_confusion"].to_markdown())
    w("")
    w("### message_type confusion matrix")
    w("")
    w(metrics["type_confusion"].to_markdown())
    w("")

    # ---------------- calibration ----------------
    w("### Confidence calibration vs the sample's bands")
    w("")
    w("| action | ours n | ours mean | ours range | sample n | sample mean | sample range |")
    w("|---|---|---|---|---|---|---|")
    for a, b in metrics["bands"].items():
        w(f"| {a} | {b['ours_n']} | {b['ours_mean']} | [{b['ours_min']}, {b['ours_max']}] | "
          f"{b['sample_n']} | {b['sample_mean']} | [{b['sample_min']}, {b['sample_max']}] |")
    w("")

    # ---------------- evidence ----------------
    ev = metrics["evidence"]
    w("### Evidence quality")
    w("")
    w(f"- rows where the sample cites at least one ID: {ev['cited_rows']}")
    w(f"- our citation overlaps the gold citation: **{ev['overlap_rate']}**")
    w(f"- rows where the sample cites `none`: {ev['none_rows']}, agreement: {ev['none_agreement']}")
    w("")

    # ---------------- full run ----------------
    w("## 2. Full run — `messages.csv` (110 rows)")
    w("")
    actions = Counter(r.decision.action for r in full)
    w("| action | count | mean confidence |")
    w("|---|---|---|")
    for a in config.ACTIONS:
        cs = [r.decision.confidence for r in full if r.decision.action == a]
        mean = sum(cs) / len(cs) if cs else 0
        w(f"| {a} | {actions.get(a,0)} | {mean:.3f} |")
    w("")

    w("### message_type distribution vs the sample's")
    w("")
    ours = Counter(r.decision.message_type for r in full)
    theirs = Counter(store.sample_messages["message_type"])
    w("| message_type | ours (110) | ours % | sample (30) | sample % |")
    w("|---|---|---|---|---|")
    for t in config.MESSAGE_TYPES:
        o, s = ours.get(t, 0), theirs.get(t, 0)
        w(f"| {t} | {o} | {o/len(full):.1%} | {s} | {s/len(store.sample_messages):.1%} |")
    w("")

    w("### Rule-firing histogram")
    w("")
    rules = Counter(r.decision.rule_id for r in full)
    w("| rule_id | fired |")
    w("|---|---|")
    for rid, n in rules.most_common():
        w(f"| `{rid}` | {n} |")
    w("")

    # ---------------- R_DEFAULT ----------------
    defaults = [r for r in full if r.decision.rule_id == "R_DEFAULT"]
    w(f"### `R_DEFAULT` rows — {len(defaults)} of {len(full)} "
      f"(sanity bound {config.R_DEFAULT_MAX_FRACTION:.0%})")
    w("")
    if defaults:
        w("| message_id | action | type | conversation | media |")
        w("|---|---|---|---|---|")
        for r in defaults:
            msg = store.messages[store.messages["message_id"] == r.message_id].iloc[0]
            media = msg["media_type"] if isinstance(msg["media_type"], str) else "-"
            w(f"| {r.message_id} | {r.decision.action} | {r.decision.message_type} | "
              f"{msg['conversation_type']} | {media} |")
    else:
        w("None.")
    w("")

    # ---------------- lowest confidence ----------------
    w("### 10 lowest-confidence decisions (with traces)")
    w("")
    lowest = sorted(full, key=lambda r: r.decision.confidence)[:10]
    for r in lowest:
        d = r.decision
        w(f"- **{r.message_id}** — `{d.action}` / `{d.message_type}` / conf {d.confidence} / "
          f"rule `{d.rule_id}`")
        w(f"  - reason: {d.reason}")
        w(f"  - trace: `{json.dumps(d.trace, default=str)[:400]}`")
    w("")

    # ---------------- invariants ----------------
    w("## 3. Invariants")
    w("")
    proc = subprocess.run([sys.executable, str(ROOT / "evals" / "eval_invariants.py")],
                          cwd=ROOT, capture_output=True, text=True)
    tail = proc.stdout.strip().splitlines()
    summary = tail[-1] if tail else "not run"
    w(f"`python evals/eval_invariants.py` -> **{summary}**")
    w("")
    w("```")
    for line in tail:
        w(line)
    w("```")
    w("")

    path = config.EVALS / "report.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)}")
    print(f"  action accuracy {metrics['action_accuracy']:.3f} | "
          f"type accuracy {metrics['type_accuracy']:.3f} | {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
