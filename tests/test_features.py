"""Unit tests for the deterministic feature layer (Master Prompt §7.2).

These need no model and no network — they are the checkpoint that features are
correct before any observation exists.
"""

from __future__ import annotations

import pandas as pd
import pytest

from router import config
from router.features import (
    compute_business_features,
    compute_domain_mismatch,
    compute_sender_trust,
    in_dnd_window,
    parse_dnd_window,
    _shrink,
)
from router.loaders import load_context


@pytest.fixture(scope="module")
def store():
    return load_context()


def ts(s: str):
    return pd.Timestamp(s)


# ---------------------------------------------------------------- DND window


def test_parse_dnd_window():
    assert parse_dnd_window("22:00-07:00") == (22 * 60, 7 * 60)
    assert parse_dnd_window("00:00-06:30") == (0, 6 * 60 + 30)
    assert parse_dnd_window("garbage") is None
    assert parse_dnd_window(None) is None
    assert parse_dnd_window(float("nan")) is None


@pytest.mark.parametrize(
    "window,when,expected",
    [
        # §5.3 explicitly requires these two windows be unit-tested.
        ("00:00-06:30", "2026-07-20 00:00", True),
        ("00:00-06:30", "2026-07-20 03:15", True),
        ("00:00-06:30", "2026-07-20 06:29", True),
        ("00:00-06:30", "2026-07-20 06:30", False),  # end is exclusive
        ("00:00-06:30", "2026-07-20 12:00", False),
        ("00:00-06:30", "2026-07-20 23:59", False),
        ("23:30-07:30", "2026-07-20 23:30", True),   # wraps midnight
        ("23:30-07:30", "2026-07-20 23:59", True),
        ("23:30-07:30", "2026-07-20 00:01", True),
        ("23:30-07:30", "2026-07-20 07:29", True),
        ("23:30-07:30", "2026-07-20 07:30", False),
        ("23:30-07:30", "2026-07-20 12:00", False),
        ("23:30-07:30", "2026-07-20 23:29", False),
        # the common case
        ("22:00-07:00", "2026-07-20 21:59", False),
        ("22:00-07:00", "2026-07-20 22:00", True),
        ("22:00-07:00", "2026-07-20 03:00", True),
        ("22:00-07:00", "2026-07-20 08:00", False),
        # a non-wrapping daytime window still works
        ("09:00-17:00", "2026-07-20 12:00", True),
        ("09:00-17:00", "2026-07-20 08:00", False),
    ],
)
def test_in_dnd_window(window, when, expected):
    assert in_dnd_window(ts(when), window) is expected


def test_in_dnd_window_degenerate():
    """start == end is empty, not 24h — a user is never permanently in DND."""
    assert in_dnd_window(ts("2026-07-20 12:00"), "08:00-08:00") is False
    assert in_dnd_window(None, "22:00-07:00") is False
    assert in_dnd_window(ts("2026-07-20 12:00"), None) is False


def test_dnd_count_matches_brief(store):
    """§2.3g: exactly 8 of 110 messages fall inside their recipient's DND."""
    count = 0
    for _, m in store.messages.iterrows():
        u = store.user(str(m["user_id"]))
        if u and in_dnd_window(m["created_at"], u.get("do_not_disturb_window")):
            count += 1
    assert count == 8, f"expected 8 in-DND messages per §2.3g, got {count}"


# ---------------------------------------------------------------- shrinkage


def test_shrink_pulls_small_n_toward_prior():
    # u_053-like: n=3, rate=1.0, prior≈0.13 -> shrinks visibly
    shrunk = _shrink(1.0, 3, 0.133, m=2.0)
    assert 0.6 < shrunk < 1.0
    # large n barely moves
    assert abs(_shrink(0.67, 21, 0.133, m=2.0) - 0.67) < 0.06
    # n=0 falls back to the prior entirely
    assert _shrink(0.5, 0, 0.133) == 0.133


# ---------------------------------------------------------------- trust


@pytest.mark.parametrize(
    "sender,expected",
    [
        ("u_043", "trusted"),    # society admin, 0 reports, 0.94 open
        ("u_045", "trusted"),    # school admin
        ("u_046", "trusted"),    # work lead
        ("u_054", "trusted"),    # benign casual chat, 1.00 open, 0 reports
        ("u_049", "untrusted"),  # 0.67 report rate
        ("u_050", "untrusted"),  # 0.45 report rate
        ("u_052", "untrusted"),  # 0.56 report rate
        ("u_053", "untrusted"),  # admin role but 100% reported — role is NOT trust
        ("u_051", "low_value"),  # 7.8 mean forwards, 0 reports
    ],
)
def test_sender_trust_archetypes(store, sender, expected):
    assert compute_sender_trust(store, sender)["sender_trust"] == expected


def test_admin_role_does_not_confer_trust(store):
    """§2.3a trap: u_053 is a real group admin whose history is 100% reported."""
    t = compute_sender_trust(store, "u_053")
    assert t["sender_trust"] == "untrusted"
    assert t["report_rate"] >= config.UNTRUSTED_REPORT_RATE


def test_u_041_is_not_untrusted(store):
    """The family contact must read as trustworthy-ish — which is exactly why
    msg_046 (their OTP request) is the dangerous case Tier 1 must still mute."""
    t = compute_sender_trust(store, "u_041")
    assert t["sender_trust"] in {"trusted", "mixed"}
    assert t["report_rate"] < config.UNTRUSTED_REPORT_RATE


def test_unknown_sender_handled(store):
    t = compute_sender_trust(store, None)
    assert t["sender_trust"] == "unknown"
    t2 = compute_sender_trust(store, "u_999_does_not_exist")
    assert t2["sender_is_cold"] is True


# ---------------------------------------------------------------- domains


def test_domain_mismatch_is_three_valued():
    assert compute_domain_mismatch("amazon.in", "amazonpay-delivery.in") == "yes"
    assert compute_domain_mismatch("amazon.in", "amazon.in") == "no"
    # NaN official_domain is UNKNOWN, not a mismatch — this is what keeps
    # Green Cross Pharmacy out of R_IMPERSONATE (issue #2).
    assert compute_domain_mismatch(float("nan"), "greencrosspharmacy.in") == "unknown"
    assert compute_domain_mismatch(None, "x.com") == "unknown"


def test_green_cross_is_small_legit_not_impersonation(store):
    """§2.3b counter-example: unverified but 420-day-old, 0 reports."""
    f = compute_business_features(store, "business_032")
    assert f["biz_risk"] == "small_legit"
    assert f["domain_mismatch"] == "unknown"


@pytest.mark.parametrize("bid", ["business_092", "business_095"])
def test_verified_shortener_is_promo_not_scam(store, bid):
    """Thrillophilia / Polaris: verified, decades old, link-shortener domain."""
    f = compute_business_features(store, bid)
    assert f["biz_risk"] == "shortener_promo"


@pytest.mark.parametrize(
    "bid", ["business_036", "business_062", "business_097"]
)
def test_known_impersonators(store, bid):
    f = compute_business_features(store, bid)
    assert f["biz_risk"] == "impersonation", f"{bid} -> {f}"


def test_legit_verified_business(store):
    f = compute_business_features(store, "business_001")
    assert f["biz_risk"] == "legit"
    assert f["domain_mismatch"] == "no"


def test_brand_twin_detection(store):
    """Fake Amazon shares a brand_name with the real verified Amazon."""
    f = compute_business_features(store, "business_036")
    assert f["brand_has_verified_twin"] is True


def test_no_impersonation_label_without_true_mismatch(store):
    """Sanity: nothing with domain_mismatch == 'unknown' may be impersonation."""
    for bid in store.business_accounts["business_id"]:
        f = compute_business_features(store, str(bid))
        if f["biz_risk"] == "impersonation":
            assert f["domain_mismatch"] == "yes", bid
