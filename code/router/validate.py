"""Stage G — output validation (Master Prompt §5.7).

Every validator fails the run loudly. A submission that silently violates the
contract is worse than one that refuses to write.
"""

from __future__ import annotations

import pandas as pd

from router import config
from router.loaders import ContextStore

REQUIRED_COLUMNS = [
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
]


class ValidationError(AssertionError):
    pass


def validate_output(df: pd.DataFrame, store: ContextStore, expected_order: list[str]) -> list[str]:
    """Raise on any contract violation. Returns a list of non-fatal notes."""
    notes: list[str] = []
    errors: list[str] = []

    # ---- columns, exact order ----
    if list(df.columns) != REQUIRED_COLUMNS:
        errors.append(f"columns are {list(df.columns)}, must be exactly {REQUIRED_COLUMNS}")

    # ---- row count and ID set ----
    want = set(store.messages["message_id"])
    got = set(df["message_id"])
    if len(df) != len(store.messages):
        errors.append(f"{len(df)} rows, expected {len(store.messages)}")
    if want != got:
        errors.append(
            f"message_id set mismatch: missing={sorted(want - got)[:5]} extra={sorted(got - want)[:5]}"
        )
    if df["message_id"].duplicated().any():
        errors.append("duplicate message_id rows")

    # ---- template ordering preserved (§5.7) ----
    if expected_order and list(df["message_id"]) != expected_order:
        errors.append("message_id order does not match the output.csv template order")

    # ---- vocabularies ----
    bad_action = set(df["action"]) - set(config.ACTIONS)
    if bad_action:
        errors.append(f"invalid action values: {bad_action}")
    bad_type = set(df["message_type"]) - set(config.MESSAGE_TYPES)
    if bad_type:
        errors.append(f"invalid message_type values: {bad_type}")

    # ---- confidence ----
    conf = pd.to_numeric(df["confidence"], errors="coerce")
    if conf.isna().any():
        errors.append("non-numeric confidence values present")
    else:
        if not ((conf > 0) & (conf <= 1)).all():
            errors.append("confidence outside (0, 1]")
        # two decimals
        if not (conf.round(2) == conf).all():
            errors.append("confidence not rounded to 2 decimals")
        for action, (lo, hi) in config.CONFIDENCE_BANDS.items():
            sel = df["action"] == action
            if sel.any():
                v = conf[sel]
                if not ((v >= lo) & (v <= hi)).all():
                    errors.append(
                        f"{action} confidence outside band [{lo}, {hi}]: "
                        f"min={v.min()} max={v.max()}"
                    )

    # ---- reason ----
    reason = df["reason"].fillna("")
    if (reason.str.len() == 0).any():
        errors.append("empty reason values present")
    if (reason.str.len() > config.REASON_MAX_CHARS).any():
        errors.append(f"reason longer than {config.REASON_MAX_CHARS} chars")
    if reason.str.contains(r"[\r\n]", regex=True).any():
        errors.append("reason contains a newline")

    # ---- evidence ----
    hist_ids = set(store.message_history["message_id"].astype(str))
    user_of = dict(
        zip(
            store.message_history["message_id"].astype(str),
            store.message_history["user_id"].astype(str),
        )
    )
    msg_user = dict(
        zip(store.messages["message_id"].astype(str), store.messages["user_id"].astype(str))
    )
    cited = 0
    for _, row in df.iterrows():
        raw = str(row["evidence_message_ids"]).strip()
        if raw == config.EVIDENCE_NONE or raw == "":
            continue
        cited += 1
        for eid in raw.split(";"):
            eid = eid.strip()
            if eid not in hist_ids:
                errors.append(f"{row['message_id']}: evidence {eid} not in message_history")
            elif user_of.get(eid) != msg_user.get(str(row["message_id"])):
                errors.append(
                    f"{row['message_id']}: evidence {eid} belongs to user "
                    f"{user_of.get(eid)}, not {msg_user.get(str(row['message_id']))}"
                )
    notes.append(f"evidence coverage: {cited}/{len(df)} rows cite at least one ID")

    if errors:
        raise ValidationError(
            "output.csv failed validation:\n  - " + "\n  - ".join(errors)
        )
    return notes
