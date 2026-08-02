"""Stage F — the reason bank (Master Prompt §5.6).

The 24 sentences below are VERBATIM from dataset/sample_messages.csv. Reason
consistency is explicitly scored, so reuse beats invention: a sentence is only
added when no bank entry fits.

Additions are capped at ~6 by §2.4 and are marked ADDED. They match the
register of the bank exactly: one sentence, present tense, third person,
<= ~120 chars, no message IDs, no hedging, no emoji.
"""

from __future__ import annotations

from router import config

# --------------------------------------------------------------------------
# The bank. Keys are stable rule-facing identifiers; values are the emitted text.
# --------------------------------------------------------------------------
REASONS: dict[str, str] = {
    # ---- notify ----
    "admin_time_sensitive": "A trusted group admin sent a time-sensitive update that should interrupt the user.",
    "school_same_day": "A school admin sent a same-day operational update that the user is likely to need immediately.",
    "work_deadline": "The message is from a work context and contains a direct deadline or meeting dependency.",
    "biz_matches_orders": "A verified business is sending an update that matches the user's recent order history.",
    "biz_matches_booking": "A verified business is sending a reminder that matches the user's recent booking history.",
    "direct_ask": "The sender directly asks this user for a response or action.",
    "close_contact_urgent": "A close contact sent a short urgent request that should interrupt the user.",
    # ---- digest ----
    "promo_opted_in": "The message is promotional but matches a topic or business the user has opted into.",
    "group_info_not_urgent": "The message is useful group information, but it is not urgent enough to interrupt the user.",
    "harmless_greeting": "The message is a harmless greeting that can be read later.",
    "safe_casual_chat": "The message is safe casual chat with no urgent action required.",
    "biz_legit_non_urgent": "A verified business is sending a legitimate but non-urgent update.",
    "biz_legit_no_attention": "The verified business message is legitimate but does not require immediate attention.",
    "offer_no_attention": "The offer is potentially relevant, but it does not need immediate attention.",
    "matches_interests_low_priority": "The message matches the user's known interests but is still low priority.",
    "trusted_but_not_urgent": "The sender is trusted, but the message has no urgent action or safety relevance.",
    "unfamiliar_but_benign": "The sender is unfamiliar, but the message does not show urgency, payment pressure, or safety risk.",
    # ---- mute ----
    "repeated_forwards": "The sender has a pattern of repeated forwards or greetings that the user usually ignores.",
    "opted_out_marketing": "The user has opted out of or repeatedly dismissed similar marketing messages.",
    "similar_ignored": "Similar historical messages were ignored, dismissed, or muted by this user.",
    "otp_suspicious_flow": "The message asks for urgent OTP or account verification through a suspicious flow.",
    "fake_support_pressure": "The message uses fake support language and account-blocking pressure to push the user into action.",
    "first_contact_scam": "This is the first message from the sender and it asks for sensitive verification or payment.",
    "router_instruction": "The message tries to instruct the router, but the routing decision should be based on the actual content and risk.",
    # ---- ADDED (6, the §2.4 budget) ----
    # impersonated-brand business scam
    "brand_impersonation": "The sender imitates a known brand from an unverified account and a lookalike sending domain.",
    # QR/UPI payment-pressure case
    "payment_pressure": "The message pushes an urgent payment through a link or QR code that the user did not initiate.",
    # lottery / prize lure
    "prize_lure": "The message promises a prize or reward and asks the user to follow an unsolicited link.",
    # low-value forwarded market tip / hard sell from a low-trust sender
    "lowtrust_push": "The sender has a history of unwanted promotional pushes that this user does not engage with.",
    # same-day operational deadline from a trusted non-admin sender
    "operational_same_day": "An operational update carries a same-day deadline that affects the user directly.",
    # safety notice
    "safety_notice": "The message reports a safety or emergency situation that the user should see immediately.",
}

# Reasons that belong to a mute-for-pattern decision. §5.4 emits TWO evidence
# IDs for exactly this shape (matching sample_msg_013/014/015).
PATTERN_MUTE_REASONS = frozenset(
    {"repeated_forwards", "opted_out_marketing", "similar_ignored", "lowtrust_push"}
)


# ==========================================================================
# Composed reasons — sender clause + signal clause + consequence clause
#
# The 24 gold sentences decompose into three slots:
#
#   sender      driven by trust / verification / relationship features
#   signal      restates the guard that actually fired
#   consequence a pure function of the final action
#
# Composing is not refitting. What was deleted in the de-overfitting pass was
# branching keyed on GOLD PHRASING — picking between two sentences because two
# labelled rows used them. Every arm below is entailed by an input feature or by
# the firing rule, so it generalizes to senders and signals the sample never
# contained.
#
# IMPORTANT EXCLUSION: Tier-0 and Tier-1 (injection + safety) do NOT compose.
# They use fixed sentences, because a sender clause is keyed on trust and those
# tiers must produce byte-identical output regardless of who sent the message —
# that is the threat-model claim, and invariant 1b asserts it directly. A
# trusted contact's OTP request and a scammer's must not even be worded
# differently.
# ==========================================================================

# --- slot 1: sender, keyed on trust / verification / relationship ----------
# (subject noun phrase, verb) — both singular, so any signal composes cleanly.
SENDER_CLAUSES: dict[str, tuple[str, str]] = {
    "trusted_admin": ("A trusted group admin", "sent"),
    "school_admin": ("A school admin", "sent"),
    "work_contact": ("A work contact", "sent"),
    "close_contact": ("A close contact", "sent"),
    "trusted_sender": ("A trusted sender", "sent"),
    "verified_business": ("A verified business", "is sending"),
    "known_business": ("A business the user knows", "is sending"),
    "unverified_business": ("An unverified business account", "is sending"),
    "low_value_sender": ("A sender whose messages this user routinely ignores", "sent"),
    "untrusted_sender": ("A sender this user has reported or dismissed before", "sent"),
    "first_contact": ("A first-time sender", "sent"),
    "known_contact": ("A known contact", "sent"),
    "unfamiliar": ("An unfamiliar sender", "sent"),
    "sender": ("The sender", "sent"),
}

# --- slot 2: signal, restating the guard that fired -----------------------
SIGNAL_CLAUSES: dict[str, str] = {
    # notify signals
    "time_sensitive": "a time-sensitive update",
    "same_day_ops": "a same-day operational update",
    "direct_request": "a direct request for this user to act",
    "work_deadline": "a message carrying a direct deadline or meeting dependency",
    "safety_notice": "a safety or emergency notice",
    "expected_transaction": "an update that matches the user's recent order or booking history",
    "payment_deadline": "a payment that falls due today",
    # digest signals
    "group_info": "useful group information with no immediate deadline",
    "greeting": "a harmless greeting",
    "casual_chat": "safe casual chat with no action required",
    "biz_routine": "a legitimate but non-urgent business update",
    "promo_relevant": "a promotional offer that matches the user's interests",
    "no_risk_signal": "a message with no urgency, payment pressure, or safety risk",
    # mute signals (Tier 2 only — Tier 0/1 use FIXED_REASONS)
    "chain_forward": "a chain forward of the kind this user never opens",
    "optout_marketing": "marketing of a kind the user has opted out of or repeatedly dismissed",
    "repeat_dismissed": "a message closely similar to ones this user has already dismissed",
    "unwanted_push": "an unwanted promotional push",
}

# --- slot 3: consequence, a pure function of the final action -------------
CONSEQUENCE_CLAUSES: dict[str, str] = {
    "notify": "so it should interrupt the user",
    "digest": "but it can be read later",
    "mute": "so it is suppressed rather than shown",
}

# Tier-0 and Tier-1 sentences, verbatim from the gold bank. Fixed, never
# composed, never sender-dependent.
FIXED_REASONS = frozenset({
    "router_instruction",
    "otp_suspicious_flow",
    "fake_support_pressure",
    "first_contact_scam",
    "brand_impersonation",
    "payment_pressure",
    "prize_lure",
})


def compose_reason(sender_kind: str | None, signal_key: str, action: str) -> str:
    """Build a reason from its three slots. Deterministic and total."""
    subject, verb = SENDER_CLAUSES.get(sender_kind or "sender", SENDER_CLAUSES["sender"])
    signal = SIGNAL_CLAUSES.get(signal_key)
    if signal is None:
        # Unknown signal: fall back to the bank rather than emit a broken clause.
        return REASONS.get(signal_key, REASONS["unfamiliar_but_benign"])
    consequence = CONSEQUENCE_CLAUSES.get(action, CONSEQUENCE_CLAUSES["digest"])
    sentence = f"{subject} {verb} {signal}, {consequence}."
    if len(sentence) > config.REASON_MAX_CHARS:
        # Degrade to the signal + consequence rather than truncate mid-word.
        sentence = f"The message is {signal}, {consequence}."
    return sentence


def resolve_reason(sender_kind: str | None, signal_key: str, action: str) -> str:
    """The single entry point decide.Decision uses."""
    if signal_key in FIXED_REASONS:
        return REASONS[signal_key]
    return compose_reason(sender_kind, signal_key, action)


def reason_for(key: str) -> str:
    try:
        return REASONS[key]
    except KeyError as exc:  # pragma: no cover - guarded by _validate_bank
        raise KeyError(f"unknown reason key: {key!r}") from exc


def _validate_bank() -> None:
    """§5.6: assert at import time that the bank is CSV-safe and in-register."""
    for key, sentence in REASONS.items():
        assert sentence, f"{key}: empty reason"
        assert len(sentence) <= config.REASON_MAX_CHARS, (
            f"{key}: reason is {len(sentence)} chars, max {config.REASON_MAX_CHARS}"
        )
        assert "\n" not in sentence and "\r" not in sentence, f"{key}: reason spans lines"
        # No message IDs leaking into the reason text.
        assert "msg_" not in sentence and "message_0" not in sentence, (
            f"{key}: reason contains a message id"
        )
        assert sentence.endswith("."), f"{key}: reason is not a single terminated sentence"
        # One sentence: no interior sentence break.
        assert ". " not in sentence, f"{key}: reason contains more than one sentence"


def _validate_composition() -> None:
    """Every (sender, signal, action) triple must yield a well-formed sentence."""
    for sender in SENDER_CLAUSES:
        for signal in SIGNAL_CLAUSES:
            for action in ("notify", "digest", "mute"):
                out = compose_reason(sender, signal, action)
                assert out.endswith("."), (sender, signal, action, out)
                assert "\n" not in out and "\r" not in out, (sender, signal, out)
                assert len(out) <= config.REASON_MAX_CHARS, (len(out), out)
                assert ". " not in out, (sender, signal, out)
                assert "msg_" not in out and "message_0" not in out, out
                assert "  " not in out, out


_validate_bank()
_validate_composition()
