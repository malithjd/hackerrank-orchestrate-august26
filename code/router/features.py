"""Stage C — deterministic features (Master Prompt §5.3).

Pure pandas/Python. Zero model calls, zero network. Everything here is
reproducible from the CSVs alone.

Note on naming: nothing in this module is a verdict. `sender_trust`,
`biz_risk` etc. are *descriptions of history*, consumed by decide.py — which
is forbidden from reading them in Tiers 0-1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any

import pandas as pd
from rapidfuzz import fuzz

from router import config
from router.loaders import ContextStore


@dataclass
class Features:
    """Deterministic, model-free features for one message."""

    message_id: str
    user_id: str
    conversation_type: str
    group_id: str | None = None
    business_id: str | None = None
    sender_user_id: str | None = None
    forwarded_count: int = 0
    created_at: Any = None

    # --- sender trust (§5.3) ---
    sender_trust: str = "unknown"
    sender_is_cold: bool = False
    sender_n: float = 0.0
    open_rate: float = 0.0
    reply_rate: float = 0.0
    dismiss_rate: float = 0.0
    mute_rate: float = 0.0
    report_rate: float = 0.0
    mean_forwarded_count: float = 0.0

    # --- group context ---
    group_type: str | None = None
    role: str | None = None
    group_muted_by_user: int = 0
    group_notifications_dismissed_30d: int = 0
    group_messages_read_30d: int = 0
    group_member_count: int = 0
    group_messages_30d: int = 0
    group_is_high_traffic: bool = False

    # --- business legitimacy ---
    biz_risk: str = "unknown"
    verified: int | None = None
    domain_mismatch: str = "unknown"  # "yes" | "no" | "unknown"  (three-valued)
    account_age_days: float | None = None
    domain_age_days: float | None = None
    user_reports_30d: float | None = None
    brand_name: str | None = None
    brand_has_verified_twin: bool = False

    # --- user-business relationship ---
    why_user_knows_account: str | None = None
    allows_promotions: int | None = None
    opted_out: bool = False
    activity_count_180d: float | None = None
    biz_messages_opened_30d: float | None = None
    biz_messages_dismissed_30d: float | None = None
    relationship_missing: bool = False
    days_since_last_activity: float | None = None
    expects_transactional: bool = False
    expects_transactional_strong: bool = False
    stale_marketing_relationship: bool = False

    # --- repetition ---
    prior_dup_count: int = 0
    prior_dup_dismiss_rate: float = 0.0
    prior_dup_report_rate: float = 0.0

    # --- timing / load ---
    in_dnd: bool = False
    hour_of_day: int = 0
    user_notifications_sent_mean_14d: float = 0.0
    user_dismiss_rate_14d: float = 0.0
    user_load_percentile: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# DND wraparound (§5.3 — unit-tested for 00:00-06:30 and 23:30-07:30)
# --------------------------------------------------------------------------


def parse_dnd_window(window: Any) -> tuple[int, int] | None:
    """Parse 'HH:MM-HH:MM' into (start_minutes, end_minutes). None if unparseable."""
    if window is None or (isinstance(window, float) and math.isnan(window)):
        return None
    text = str(window).strip()
    if "-" not in text:
        return None
    start_s, _, end_s = text.partition("-")
    try:
        sh, sm = (int(x) for x in start_s.strip().split(":"))
        eh, em = (int(x) for x in end_s.strip().split(":"))
    except ValueError:
        return None
    return sh * 60 + sm, eh * 60 + em


def in_dnd_window(ts: Any, window: Any) -> bool:
    """True if timestamp falls inside the DND window.

    The window wraps midnight for almost every user (§2.3g), so a naive
    `start <= t < end` is wrong: for 22:00-07:00 that comparison is never true.
    When start > end the window spans midnight and the test inverts to an OR.
    A window with start == end is treated as empty (not 24h).
    """
    parsed = parse_dnd_window(window)
    if parsed is None or ts is None or pd.isna(ts):
        return False
    start, end = parsed
    minutes = ts.hour * 60 + ts.minute
    if start == end:
        return False
    if start < end:
        return start <= minutes < end
    # wraps midnight: inside if after start OR before end
    return minutes >= start or minutes < end


# --------------------------------------------------------------------------
# Sender trust (§5.3)
# --------------------------------------------------------------------------


def _shrink(rate: float, n: float, prior: float, m: float = config.TRUST_SHRINKAGE_M) -> float:
    """Shrink a rate toward the global prior for small n.

    (k*rate + m*prior) / (k+m) with m≈2, per §5.3. This keeps u_053 (n=3,
    report_rate 1.00) and u_044 (n=2) from reading as maximally extreme on
    almost no evidence, while leaving n=20+ senders essentially untouched.
    """
    if n <= 0:
        return prior
    return (n * rate + m * prior) / (n + m)


def compute_sender_trust(store: ContextStore, sender_user_id: str | None) -> dict[str, Any]:
    if sender_user_id is None or pd.isna(sender_user_id):
        return {
            "sender_trust": "unknown",
            "sender_is_cold": False,
            "sender_n": 0.0,
            "open_rate": 0.0,
            "reply_rate": 0.0,
            "dismiss_rate": 0.0,
            "mute_rate": 0.0,
            "report_rate": 0.0,
            "mean_forwarded_count": 0.0,
        }

    raw = store.sender_stats.get(str(sender_user_id))
    if raw is None:
        # §5.3: does not occur in this dataset, but handle it.
        return {
            "sender_trust": "mixed",
            "sender_is_cold": True,
            "sender_n": 0.0,
            "open_rate": 0.0,
            "reply_rate": 0.0,
            "dismiss_rate": 0.0,
            "mute_rate": 0.0,
            "report_rate": 0.0,
            "mean_forwarded_count": 0.0,
        }

    n = raw["n"]
    g = store.global_rates
    open_rate = _shrink(raw["open_rate"], n, g["open_rate"])
    reply_rate = _shrink(raw["reply_rate"], n, g["reply_rate"])
    dismiss_rate = _shrink(raw["dismiss_rate"], n, g["dismiss_rate"])
    mute_rate = _shrink(raw["mute_rate"], n, g["mute_rate"])
    report_rate = _shrink(raw["report_rate"], n, g["report_rate"])
    mean_fwd = raw["mean_forwarded_count"]

    # DEVIATION from the literal §5.3 pseudocode (logged as issue #7).
    # §5.3 asks for shrinkage toward the global mean AND gates `trusted` on
    # `report_rate == 0`. Those two instructions are mutually exclusive: the
    # global report prior is 0.133, so after shrinkage *no* sender has a report
    # rate of exactly 0 and the `trusted` class is unreachable — u_043/045/046/054
    # all collapsed to "mixed". Resolution: the `== 0` gate reads the RAW rate
    # (zero reports across n>=3 observations is a real observation, not a
    # small-sample artifact), while the `>= 0.30` untrusted gate reads the SHRUNK
    # rate (so a 2-3 row sender cannot be branded untrusted on noise alone).
    raw_report_rate = raw["report_rate"]

    # Ordered exactly as §5.3 specifies: trusted first, then untrusted,
    # then low_value, else mixed.
    if raw_report_rate == 0 and open_rate >= config.TRUST_OPEN_RATE and n >= config.TRUST_MIN_N:
        trust = "trusted"
    elif report_rate >= config.UNTRUSTED_REPORT_RATE:
        trust = "untrusted"
    elif (
        mean_fwd >= config.LOW_VALUE_MEAN_FORWARD
        or dismiss_rate >= config.LOW_VALUE_DISMISS_RATE
    ):
        trust = "low_value"
    else:
        trust = "mixed"

    return {
        "sender_trust": trust,
        "sender_is_cold": False,
        "sender_n": n,
        "open_rate": open_rate,
        "reply_rate": reply_rate,
        "dismiss_rate": dismiss_rate,
        "mute_rate": mute_rate,
        "report_rate": report_rate,
        "mean_forwarded_count": mean_fwd,
    }


# --------------------------------------------------------------------------
# Business legitimacy (§5.3)
# --------------------------------------------------------------------------


def compute_domain_mismatch(official: Any, used: Any) -> str:
    """Three-valued domain comparison.

    DEVIATION from §2.3b (logged as issue #2): the brief states all 26
    `verified==0` accounts have official_domain != domain_used_by_sender. In the
    real data only 25 do — `business_032` (Green Cross Pharmacy) has a NaN
    official_domain. §5.3 already prescribes "treat NaN official_domain as
    unknown", and that is load-bearing: collapsing unknown into "mismatch"
    would make Green Cross an impersonator and destroy the very counter-example
    §2.3b builds. So this returns three values, and only "yes" feeds
    R_IMPERSONATE.
    """
    if official is None or (isinstance(official, float) and math.isnan(official)):
        return "unknown"
    if used is None or (isinstance(used, float) and math.isnan(used)):
        return "unknown"
    return "yes" if str(official).strip() != str(used).strip() else "no"


def compute_business_features(store: ContextStore, business_id: str | None) -> dict[str, Any]:
    biz = store.business(business_id)
    if biz is None:
        return {
            "biz_risk": "unknown",
            "verified": None,
            "domain_mismatch": "unknown",
            "account_age_days": None,
            "domain_age_days": None,
            "user_reports_30d": None,
            "brand_name": None,
            "brand_has_verified_twin": False,
        }

    verified = int(biz.get("verified", 0) or 0)
    mismatch = compute_domain_mismatch(
        biz.get("official_domain"), biz.get("domain_used_by_sender")
    )
    account_age = biz.get("account_age_days")
    domain_age = biz.get("domain_used_by_sender_age_days")
    reports = biz.get("user_reports_30d")

    def _f(v: Any) -> float:
        return float(v) if v is not None and not pd.isna(v) else float("inf")

    # §5.3 cascade. Note `domain_mismatch == "yes"` — never "unknown".
    if verified == 0 and mismatch == "yes" and (
        _f(domain_age) < config.IMPERSONATION_DOMAIN_AGE_DAYS
        or _f(account_age) < config.IMPERSONATION_ACCOUNT_AGE_DAYS
        or (reports is not None and not pd.isna(reports)
            and float(reports) >= config.IMPERSONATION_MIN_REPORTS)
    ):
        risk = "impersonation"
    elif verified == 1 and mismatch == "yes":
        # Thrillophilia / Polaris: verified, decades old, using a link shortener.
        # Promotional, not scam (§2.3b).
        risk = "shortener_promo"
    elif (
        verified == 0
        and account_age is not None
        and not pd.isna(account_age)
        and float(account_age) > config.SMALL_LEGIT_MIN_ACCOUNT_AGE_DAYS
        and reports is not None
        and not pd.isna(reports)
        and float(reports) <= config.SMALL_LEGIT_MAX_REPORTS
    ):
        risk = "small_legit"  # Green Cross Pharmacy
    elif verified == 1 and mismatch == "no":
        risk = "legit"
    else:
        risk = "unknown"

    # Brand twin: same brand_name exists verified with a matching domain.
    brand = biz.get("brand_name")
    twin = False
    if brand is not None and not pd.isna(brand):
        ba = store.business_accounts
        same_brand = ba[ba["brand_name"] == brand]
        for _, other in same_brand.iterrows():
            if int(other.get("verified", 0) or 0) == 1 and compute_domain_mismatch(
                other.get("official_domain"), other.get("domain_used_by_sender")
            ) == "no":
                twin = True
                break

    return {
        "biz_risk": risk,
        "verified": verified,
        "domain_mismatch": mismatch,
        "account_age_days": None if account_age is None or pd.isna(account_age) else float(account_age),
        "domain_age_days": None if domain_age is None or pd.isna(domain_age) else float(domain_age),
        "user_reports_30d": None if reports is None or pd.isna(reports) else float(reports),
        "brand_name": None if brand is None or pd.isna(brand) else str(brand),
        "brand_has_verified_twin": twin,
    }


# --------------------------------------------------------------------------
# User-business relationship (§5.3)
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Expectation vocabulary (§5.3)
#
# `why_user_knows_account` has 90 distinct values here and an open vocabulary in
# general, so these are TOKEN matches with an explicit default — never an
# exact-string enumeration. A term this code has never seen must land somewhere
# sane rather than silently scoring False and drifting every business row to
# digest.
#
# Tokens match as substrings, so `recent_grocery_delivery`, `recent_order` and
# `has_recent_purchase` all resolve identically.
# --------------------------------------------------------------------------

# Dead or explicitly-rejected. Checked FIRST: "old_travel_search" and
# "travel_promotions_opted_out" also contain live-sounding tokens.
_STALE_TOKENS = (
    "old", "ignored", "opted_out", "abandoned", "expired", "lapsed",
    "unsubscrib", "dormant", "inactive", "former", "past", "cancel",
)

# A live transactional relationship.
_EXPECT_TOKENS = (
    "recent", "active", "upcoming", "delivery", "prescription", "registered",
    "confirmed", "frequent", "order", "booking", "appointment", "subscription",
    "payment", "purchase", "refill", "renewal", "shipment", "reservation",
    "enrolled", "member", "account", "interest", "search", "list",
)

# Expectation STRENGTH gates whether a routine status update earns an interrupt.
# Strong = waiting on something imminent or scheduled.
#
# OVERFITTING REVIEW: `recent` was briefly promoted to STRONG on the strength of
# a SINGLE labelled row (sample_msg_004). One row is noise, so it has been
# returned to the weak bucket — the prior that override replaced.
#
# `delivery_expected` is deliberately the compound token, not bare `delivery`:
# `recent_grocery_delivery` describes a delivery that already happened, and a
# bare match would quietly re-promote it to strong and undo the A1 removal.
_STRONG_TOKENS = (
    "delivery_expected", "upcoming", "active", "confirmed", "registered",
    "reservation", "shipment", "appointment", "enrolled",
)


def _has_token(text: str, tokens: tuple) -> bool:
    return any(tok in text for tok in tokens)


def classify_expectation(why):
    """(expects_transactional, expects_strong, stale) over an open vocabulary.

    Default when nothing matches: expects_transactional=True, not False. A
    relationship row exists, so the user does know this business; assuming no
    expectation would push every unrecognised term to digest — the silent
    fall-through this function exists to prevent. `strong` stays False on the
    default, so an unknown term still reaches digest through the Tier-3 gate on
    its merits rather than through a missing feature.
    """
    text = (why or "").strip().lower()
    if not text:
        return (False, False, False)
    if _has_token(text, _STALE_TOKENS):
        return (False, False, True)
    if _has_token(text, _EXPECT_TOKENS):
        return (True, _has_token(text, _STRONG_TOKENS), False)
    return (True, False, False)  # explicit majority default


def compute_relationship(
    store: ContextStore, user_id: str, business_id: str | None, now: Any
) -> dict[str, Any]:
    if business_id is None or pd.isna(business_id):
        return {
            "why_user_knows_account": None,
            "allows_promotions": None,
            "opted_out": False,
            "activity_count_180d": None,
            "biz_messages_opened_30d": None,
            "biz_messages_dismissed_30d": None,
            "relationship_missing": False,
            "days_since_last_activity": None,
            "expects_transactional": False,
            "expects_transactional_strong": False,
            "stale_marketing_relationship": False,
        }

    rel = store.user_business(user_id, business_id)
    if rel is None:
        # One of the 9 cold pairs — itself a signal (§2.2).
        return {
            "why_user_knows_account": None,
            "allows_promotions": None,
            "opted_out": False,
            "activity_count_180d": None,
            "biz_messages_opened_30d": None,
            "biz_messages_dismissed_30d": None,
            "relationship_missing": True,
            "days_since_last_activity": None,
            "expects_transactional": False,
            "expects_transactional_strong": False,
            "stale_marketing_relationship": False,
        }

    why = rel.get("why_user_knows_account")
    why_s = "" if why is None or pd.isna(why) else str(why).lower()
    opted_out_at = rel.get("promotions_opted_out_at")
    opted_out = opted_out_at is not None and not pd.isna(opted_out_at)

    last_activity = rel.get("last_activity_at")
    days_since = None
    if last_activity is not None and not pd.isna(last_activity) and now is not None and not pd.isna(now):
        days_since = float((now - last_activity).total_seconds() / 86400.0)

    def _num(key: str) -> float | None:
        v = rel.get(key)
        return None if v is None or pd.isna(v) else float(v)

    _expects, _strong, _stale = classify_expectation(why_s)

    return {
        "why_user_knows_account": why_s or None,
        "allows_promotions": None if rel.get("allows_promotions") is None or pd.isna(rel.get("allows_promotions")) else int(rel["allows_promotions"]),
        "opted_out": opted_out,
        "activity_count_180d": _num("activity_count_180d"),
        "biz_messages_opened_30d": _num("messages_opened_30d"),
        "biz_messages_dismissed_30d": _num("messages_dismissed_30d"),
        "relationship_missing": False,
        "days_since_last_activity": days_since,
        "expects_transactional": _expects,
        "expects_transactional_strong": _strong,
        "stale_marketing_relationship": _stale,
    }


# --------------------------------------------------------------------------
# Repetition (§5.3)
# --------------------------------------------------------------------------


def compute_repetition(
    store: ContextStore, user_id: str, text: str
) -> dict[str, Any]:
    """Near-duplicate count of this text in the SAME user's history.

    This is what makes msg_024 / msg_051 / msg_066 mute: the user has seen this
    exact shopping-offer text before and dismissed it.
    """
    text = (text or "").strip()
    if not text:
        return {"prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "prior_dup_report_rate": 0.0}

    hist = store.history_for_user(str(user_id))
    if hist.empty:
        return {"prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "prior_dup_report_rate": 0.0}

    dup_ids: list[str] = []
    for _, row in hist.iterrows():
        cand = row.get("message_text")
        if cand is None or pd.isna(cand):
            continue
        if fuzz.token_set_ratio(text, str(cand)) >= config.DUP_FUZZ_THRESHOLD:
            dup_ids.append(str(row["message_id"]))

    if not dup_ids:
        return {"prior_dup_count": 0, "prior_dup_dismiss_rate": 0.0, "prior_dup_report_rate": 0.0}

    ev = store.history_events
    sub = ev[(ev["message_id"].isin(dup_ids)) & (ev["user_id"] == user_id)]
    if sub.empty:
        return {
            "prior_dup_count": len(dup_ids),
            "prior_dup_dismiss_rate": 0.0,
            "prior_dup_report_rate": 0.0,
        }
    return {
        "prior_dup_count": len(dup_ids),
        "prior_dup_dismiss_rate": float(sub["notification_dismissed"].mean()),
        "prior_dup_report_rate": float(sub["message_reported"].mean()),
    }


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def compute_features(store: ContextStore, msg: Any, text: str | None = None) -> Features:
    """Compute the full deterministic feature set for one message row."""
    user_id = str(msg["user_id"])
    group_id = msg.get("group_id")
    group_id = None if group_id is None or pd.isna(group_id) else str(group_id)
    business_id = msg.get("business_id")
    business_id = None if business_id is None or pd.isna(business_id) else str(business_id)
    sender = msg.get("sender_user_id")
    sender = None if sender is None or pd.isna(sender) else str(sender)
    created_at = msg.get("created_at")
    body = text if text is not None else msg.get("message_text")
    body = "" if body is None or pd.isna(body) else str(body)

    feat = Features(
        message_id=str(msg["message_id"]),
        user_id=user_id,
        conversation_type=str(msg.get("conversation_type", "")),
        group_id=group_id,
        business_id=business_id,
        sender_user_id=sender,
        forwarded_count=int(msg.get("forwarded_count", 0) or 0),
        created_at=created_at,
    )

    for k, v in compute_sender_trust(store, sender).items():
        setattr(feat, k, v)
    for k, v in compute_business_features(store, business_id).items():
        setattr(feat, k, v)
    for k, v in compute_relationship(store, user_id, business_id, created_at).items():
        setattr(feat, k, v)
    for k, v in compute_repetition(store, user_id, body).items():
        setattr(feat, k, v)

    # ---- group context ----
    grp = store.group(group_id)
    mem = store.membership(group_id, user_id)
    if grp is not None:
        feat.group_type = str(grp.get("group_type")) if not pd.isna(grp.get("group_type")) else None
        feat.group_member_count = int(grp.get("member_count", 0) or 0)
        feat.group_messages_30d = int(grp.get("messages_30d", 0) or 0)
        if feat.group_member_count > 0:
            per_member = feat.group_messages_30d / feat.group_member_count
            all_ratio = (
                store.groups["messages_30d"] / store.groups["member_count"].replace(0, pd.NA)
            ).dropna()
            feat.group_is_high_traffic = bool(
                per_member >= all_ratio.quantile(0.75)
            ) if len(all_ratio) else False
    if mem is not None:
        feat.group_muted_by_user = int(mem.get("group_muted_by_user", 0) or 0)
        feat.group_notifications_dismissed_30d = int(mem.get("notifications_dismissed_30d", 0) or 0)
        feat.group_messages_read_30d = int(mem.get("messages_read_30d", 0) or 0)

    # Sender's role IN THIS GROUP. Recorded for the trace and for R_ADMIN_OPS
    # only — Tier-0/1 must never read it (§5.5).
    if group_id is not None and sender is not None:
        sender_mem = store.membership(group_id, sender)
        if sender_mem is not None:
            feat.role = str(sender_mem.get("role")) if not pd.isna(sender_mem.get("role")) else None

    # ---- timing / load ----
    user_row = store.user(user_id)
    if user_row is not None and created_at is not None and not pd.isna(created_at):
        feat.in_dnd = in_dnd_window(created_at, user_row.get("do_not_disturb_window"))
        feat.hour_of_day = int(created_at.hour)
    load = store.user_load.get(user_id)
    if load is not None:
        feat.user_notifications_sent_mean_14d = load["notifications_sent_mean_14d"]
        feat.user_dismiss_rate_14d = load["dismiss_rate_14d"]
        all_sent = sorted(v["notifications_sent_mean_14d"] for v in store.user_load.values())
        if all_sent:
            below = sum(1 for x in all_sent if x <= feat.user_notifications_sent_mean_14d)
            feat.user_load_percentile = below / len(all_sent)

    return feat
