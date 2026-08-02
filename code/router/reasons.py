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


_validate_bank()
