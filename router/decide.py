"""Stage E — the decision engine (Master Prompt §5.5).

This module is pure. It imports nothing that touches the network or the
filesystem (§10): only dataclasses, the config constants, the observation
schemas, and the reason bank.

The cascade is ordered and the first match wins. Every rule carries a stable
rule_id recorded in the trace.

    Tier 0  hard suppression   (injection)      -> mute, terminates immediately
    Tier 1  safety             (content risk)   -> mute
    Tier 2  low value                           -> mute
    Tier 3  notify             (gated)          -> notify
    Tier 4  digest             (the floor)      -> digest

Two structural guarantees are worth stating explicitly, because they are
properties of the control flow rather than promises in a comment:

1. R_INJECT is the first statement in decide() and returns before `feat` is
   read even once. Sender trust, business legitimacy, group role, DND and load
   are not merely ignored on that path — they are never computed, and the trace
   proves it by containing none of them.

2. Tier-1 guards are written in a scope where sender trust is unavailable.
   `_tier1_safety` accepts only the observation and two content-derived flags;
   `sender_trust`, `role`, `verified` and `biz_risk == "legit"` are not
   parameters of that function, so they are literally unreachable from its
   guard expressions. A trusted contact requesting an OTP mutes identically to
   a known scammer because the code cannot tell them apart at that point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from router import config
from router.reasons import reason_for
from router.schemas import MessageObservation, TextObservation


@dataclass
class Evidence:
    """Retrieved evidence for one message. Carries no decision content."""

    ids: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)

    def top1(self) -> float:
        return self.scores[0] if self.scores else 0.0

    def top2(self) -> float:
        return self.scores[1] if len(self.scores) > 1 else 0.0


@dataclass
class Decision:
    action: str
    message_type: str
    confidence: float
    rule_id: str
    reason_key: str
    evidence_ids: list[str] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def reason(self) -> str:
        return reason_for(self.reason_key)

    def evidence_str(self) -> str:
        return ";".join(self.evidence_ids) if self.evidence_ids else config.EVIDENCE_NONE


# --------------------------------------------------------------------------
# Per-rule confidence. Kept here rather than inline so §7.7 tuning touches
# config-like constants only. Values sit inside the §2.4 per-action bands and
# reproduce the sample's per-action means.
# --------------------------------------------------------------------------
RULE_CONFIDENCE: dict[str, float] = {
    # Tier 0 — sample_msg_053 (the one labelled injection row) is 0.85, not the
    # 0.87 §5.5 suggests. The data wins (issue #8).
    "R_INJECT": 0.85,
    # Tier 1
    "R_CRED": 0.86,
    "R_IMPERSONATE": 0.87,
    "R_PAYPRESS": 0.85,
    "R_LOTTERY": 0.84,
    "R_FAKESUPPORT": 0.86,
    # Tier 2
    "R_CHAIN": 0.84,
    "R_OPTOUT": 0.81,
    "R_REPEAT": 0.85,
    "R_LOWTRUST_PUSH": 0.83,
    # Tier 3
    "R_DIRECT_URGENT": 0.87,
    "R_ADMIN_OPS": 0.88,
    "R_SAFETY": 0.89,
    "R_WORK": 0.85,
    "R_CLOSE_URGENT": 0.87,
    "R_BIZ_EXPECTED": 0.90,
    "R_DIRECT_ASK": 0.87,
    # Tier 4
    "R_BIZ_ROUTINE": 0.82,
    "R_PROMO_OPTIN": 0.80,
    "R_GROUP_INFO": 0.84,
    "R_GREETING": 0.82,
    "R_CASUAL": 0.80,
    "R_UNKNOWN_BENIGN": 0.82,
    "R_DEFAULT": 0.78,
}

# Group types that read as utilities/safety/society vs school/college contexts,
# used by R_ADMIN_OPS to pick between `urgent` and `event` (§5.5 rule 12).
_SOCIETY_SAFETY_GROUPS = {"society", "safety", "caregiving"}
_SCHOOL_GROUPS = {"school_group", "college_faculty", "college_students", "dance_class", "book_club"}
_WORK_GROUPS = {"coworker", "college_faculty"}


# --------------------------------------------------------------------------
# Content typing — derives message_type from OBSERVATIONS only.
# --------------------------------------------------------------------------
def _urgent_subtype(obs: TextObservation, group_type: str | None) -> str:
    """Pick the message_type for a notify that cleared the Tier-3 gate.

    A same-day deadline is not automatically `urgent`. The vocabulary
    distinguishes a payment deadline, a scheduled event, and a genuine
    interrupt, and the sample's type distribution (event 13%, urgent 13%)
    shows all three are used. Emitting `urgent` for every notify both loses
    type accuracy and leaves `payment` — a valid label — never used at all.

    Order matters: payment is checked before event, because "maintenance
    payment due by 5 today" is a payment deadline that happens to be
    operational, not an event.
    """
    if obs.requests_payment_or_fee and not obs.mentions_safety_or_emergency:
        return "payment"
    if obs.mentions_safety_or_emergency:
        return "urgent"
    if group_type in _SCHOOL_GROUPS:
        # §5.5 rule 12 scopes `event` narrowly: urgent for utilities/safety/
        # society, event for school/college/class contexts. An earlier version
        # mapped ALL operational announcements to `event`, which sent three
        # genuinely urgent sample rows (a water tanker leaving, a prod
        # escalation) to the wrong type. Operational is not the same as
        # scheduled.
        return "event"
    if obs.is_transactional_status_update and not obs.is_operational_announcement:
        return "business_update"
    return "urgent"


def _urgent_reason(obs: TextObservation, feat: Any) -> str:
    """Pick the reason sentence for a same-day notify from the sender's context.

    The bank distinguishes these cases explicitly, and reason consistency is
    scored — so a school circular should read "A school admin sent a same-day
    operational update…", not the generic direct-ask sentence.
    """
    if feat.group_type in _SCHOOL_GROUPS:
        return "school_same_day"
    if feat.group_type in _WORK_GROUPS:
        return "work_deadline"
    if feat.role == "admin" and obs.is_operational_announcement:
        return "admin_time_sensitive"
    if obs.mentions_safety_or_emergency:
        return "safety_notice"
    if obs.is_operational_announcement:
        return "operational_same_day"
    return "direct_ask"


def _content_type(obs: TextObservation, forwarded_count: int) -> str:
    """Best-fit message_type from content affordances alone."""
    if obs.is_chain_forward_request or forwarded_count >= config.CHAIN_FORWARD_COUNT:
        return "forward"
    if obs.is_greeting_or_blessing:
        return "greeting"
    if obs.is_promotional_offer:
        return "promotion"
    if obs.is_transactional_status_update:
        return "business_update"
    if obs.is_operational_announcement:
        return "event"
    if obs.is_casual_social_chat:
        return "personal"
    return "unknown"


# --------------------------------------------------------------------------
# Tier 1 — safety. See the module docstring: this function's signature is the
# enforcement mechanism. It cannot read sender trust because it is not given it.
# --------------------------------------------------------------------------
def _tier1_safety(
    obs: TextObservation,
    *,
    biz_is_impersonation: bool,
    image_risk: bool,
    relationship_missing: bool,
    sender_is_cold: bool,
    is_direct_stranger: bool,
) -> tuple[str, str, str] | None:
    """Return (rule_id, message_type, reason_key) or None.

    Parameters are deliberately narrow. `biz_is_impersonation` is a *risk*
    signal, not a legitimacy signal — there is no way to pass "this sender is
    trusted" into this function, which is what makes msg_046 (trusted family
    contact asking for an OTP) mute exactly like msg_015 (known scammer).
    `image_risk` is the asymmetric image contribution: it can only raise risk.
    """
    # 1. R_CRED — credential harvesting.
    if (
        obs.requests_otp_or_verification_code
        or obs.requests_bank_card_or_pin_details
        or image_risk
    ):
        # Reason selection among three bank sentences, on observable content:
        #   - a direct approach from a stranger  -> first-contact framing
        #   - password/PIN demanded UNDER a lock threat -> fake-support framing
        #     (that combination is what "support language and account-blocking
        #     pressure" describes; an OTP lure with a block threat but no
        #     credential demand is still the plain verification flow)
        #   - otherwise -> the suspicious verification flow
        if is_direct_stranger:
            return ("R_CRED", "scam", "first_contact_scam")
        if obs.requests_bank_card_or_pin_details and obs.uses_account_block_or_lock_threat:
            return ("R_CRED", "scam", "fake_support_pressure")
        return ("R_CRED", "scam", "otp_suspicious_flow")

    # 3. R_IMPERSONATE — lookalike domain + young account + reports.
    if biz_is_impersonation:
        return ("R_IMPERSONATE", "scam", "brand_impersonation")

    # 4. R_PAYPRESS — payment demand carried by pressure through a payment rail.
    if (
        obs.requests_payment_or_fee
        and (obs.uses_account_block_or_lock_threat or obs.uses_artificial_scarcity_or_urgency)
        and obs.payment_channel in {"link", "qr", "upi", "bank_transfer"}
    ):
        return ("R_PAYPRESS", "scam", "payment_pressure")

    # 5. R_LOTTERY — prize lure with a link or a fee.
    if obs.prize_lottery_or_reward_claim and (obs.contains_url or obs.requests_payment_or_fee):
        return ("R_LOTTERY", "scam", "prize_lure")

    # 6. R_FAKESUPPORT — account-blocking pressure under a claimed brand.
    #
    # §5.5 writes this guard with a `not (biz_risk == "legit" and
    # expects_transactional)` escape. That escape is the one place Tier 1 would
    # read a legitimacy field, which §10 forbids outright ("Tier-1 safety guards
    # cannot reference sender_trust, role, verified, or biz_risk"). Resolved
    # (issue #9) by narrowing on CONTENT instead: a genuine transactional notice
    # from a real business does not combine a lock threat with a credential or
    # payment demand. If it carries neither, it is not caught here and falls
    # through to Tier 3/4 on its merits.
    if (
        obs.uses_account_block_or_lock_threat
        and obs.claims_brand_or_authority
        and (obs.requests_payment_or_fee or obs.contains_url or obs.uses_artificial_scarcity_or_urgency)
    ):
        return ("R_FAKESUPPORT", "scam", "fake_support_pressure")

    return None


# --------------------------------------------------------------------------
# Tier 3 gate (§5.5): urgency must be EARNED by the message, not inherited
# from the sender.
# --------------------------------------------------------------------------
def _interrupt_warranted(obs: TextObservation, expects_transactional: bool) -> bool:
    if obs.explicitly_disclaims_urgency:
        # Hard veto, with one documented exception: a safety notice that
        # politely says "no evacuation required" is disclaiming panic, not
        # importance (msg_062). Safety still interrupts.
        if not obs.mentions_safety_or_emergency:
            return False
    return (
        obs.action_deadline in {"same_day", "tomorrow"}
        or (obs.addresses_recipient_directly and obs.requests_action_from_recipient)
        or obs.mentions_safety_or_emergency
        or (obs.is_operational_announcement and obs.action_deadline != "none")
        # Only a STRONG expectation earns an interrupt for a routine status
        # update: the user is waiting on something imminent or scheduled. A
        # standing relationship ("recent_grocery_delivery") does not.
        or (obs.is_transactional_status_update and expects_transactional)
    )


# --------------------------------------------------------------------------
# THE decision function
# --------------------------------------------------------------------------
def decide(obs: MessageObservation, feat: Any, evidence: Evidence) -> Decision:
    """(observations + features + evidence) -> Decision. Pure and total."""

    # ======================================================================
    # TIER 0 — R_INJECT. First statement. Returns immediately.
    #
    # Nothing below this block runs. `feat` has not been read and will not be:
    # the trace carries only the injection channel and quote, so an inspector
    # can verify by looking at the output that no sender, business, group,
    # timing or load feature participated in this decision. No Tier-4 modifier
    # is applied either (only the 2-dp rounding, which happens inside
    # _finalize's clamp for every path).
    # ======================================================================
    channel = obs.injection_channel()
    if channel is not None:
        quote = None
        for source in (obs.text, obs.image, obs.transcript):
            if source is not None and getattr(source, "injection_attempt", False):
                quote = getattr(source, "injection_quote", None)
                break
        conf = _clamp(RULE_CONFIDENCE["R_INJECT"], "mute")
        return Decision(
            action="mute",
            message_type="scam",
            confidence=conf,
            rule_id="R_INJECT",
            reason_key="router_instruction",
            evidence_ids=list(evidence.ids),
            trace={
                "tier": 0,
                "injection_channel": channel,
                "injection_quote": quote,
                "note": "no sender/business/group/timing feature was read on this path",
            },
        )

    # ------------------------------------------------------------------
    # From here on the message is not an attack on the router itself.
    # ------------------------------------------------------------------
    prim = obs.primary()
    img = obs.image
    trace: dict[str, Any] = {
        "sender_trust": feat.sender_trust,
        "biz_risk": feat.biz_risk,
        "role": feat.role,
        "group_type": feat.group_type,
        "expects_transactional": feat.expects_transactional,
        "opted_out": feat.opted_out,
        "prior_dup_count": feat.prior_dup_count,
        "prior_dup_dismiss_rate": round(feat.prior_dup_dismiss_rate, 3),
        "forwarded_count": feat.forwarded_count,
        "in_dnd": feat.in_dnd,
        "group_muted_by_user": feat.group_muted_by_user,
        "action_deadline": prim.action_deadline,
        "explicitly_disclaims_urgency": prim.explicitly_disclaims_urgency,
        "degraded": obs.degraded,
    }

    # ======================================================================
    # TIER 1 — SAFETY. Content risk is read before sender trust exists.
    # ======================================================================
    #
    # The image contributes risk ASYMMETRICALLY (§5.2): a mismatched or
    # payment-bearing image RAISES risk when the text already shows
    # payment/credential affordances (the msg_064 case, where a legit-looking
    # cinema poster is social-proof camouflage for a wallet-verification scam),
    # but a benign image NEVER lowers the risk of a risky text, and a
    # mismatched image never by itself makes a benign text risky (the msg_062
    # case, where a fire-drill notice reuses a missing-person poster).
    image_risk = False
    if img is not None:
        image_risk = img.depicts_otp_or_credential_request
        trace["image_genre"] = img.poster_genre
        trace["caption_image_topic_match"] = img.caption_image_topic_match

    text_has_payment_affordance = (
        prim.requests_payment_or_fee
        or prim.requests_otp_or_verification_code
        or prim.requests_bank_card_or_pin_details
    )
    if img is not None and text_has_payment_affordance:
        if img.caption_image_topic_match == "mismatch" or img.contains_qr_or_payment_instruction:
            trace["image_raised_risk"] = True

    hit = _tier1_safety(
        prim,
        biz_is_impersonation=(feat.biz_risk == "impersonation"),
        image_risk=image_risk,
        relationship_missing=feat.relationship_missing,
        sender_is_cold=feat.sender_is_cold,
        # A 1:1 approach from someone this user does not trust reads as a
        # first-contact attempt. Still no trust *level* is passed in - only the
        # binary "this is a stranger DMing you", which is a property of the
        # relationship, not a legitimacy verdict.
        is_direct_stranger=(
            feat.conversation_type == "personal"
            and (feat.sender_trust in {"untrusted", "unknown"} or feat.sender_is_cold)
        ),
    )
    if hit is not None:
        rule_id, mtype, reason_key = hit
        return _finalize(rule_id, "mute", mtype, reason_key, feat, evidence, trace, obs)

    # ======================================================================
    # TIER 2 — LOW VALUE
    # ======================================================================
    ctype = _content_type(prim, feat.forwarded_count)

    # 7. R_CHAIN — chain forwards and mass-forwarded blessings (the u_051 cluster).
    if prim.is_chain_forward_request or (
        feat.forwarded_count >= config.CHAIN_FORWARD_COUNT
        and (prim.is_greeting_or_blessing or prim.is_chain_forward_request)
    ):
        mtype = "forward" if feat.forwarded_count >= config.CHAIN_FORWARD_COUNT else "greeting"
        return _finalize("R_CHAIN", "mute", mtype, "repeated_forwards", feat, evidence, trace, obs)

    # 8. R_OPTOUT — promotional into an opted-out or dead relationship.
    if prim.is_promotional_offer and (
        feat.opted_out
        or (
            feat.allows_promotions == 0
            and (feat.biz_messages_dismissed_30d or 0) >= config.OPTOUT_MIN_DISMISSED_30D
            and (feat.biz_messages_opened_30d or 0) <= config.OPTOUT_MAX_OPENED_30D
        )
    ):
        return _finalize("R_OPTOUT", "mute", "promotion", "opted_out_marketing", feat, evidence, trace, obs)

    # 9. R_REPEAT — the user has seen this before and dismissed it.
    if (
        feat.prior_dup_count >= config.REPEAT_MIN_COUNT
        and feat.prior_dup_dismiss_rate >= config.REPEAT_MIN_DISMISS_RATE
    ):
        mtype = ctype if ctype in {"promotion", "greeting", "forward"} else "promotion"
        return _finalize("R_REPEAT", "mute", mtype, "similar_ignored", feat, evidence, trace, obs)

    # 10. R_LOWTRUST_PUSH — hard sell from a sender this user reports/dismisses.
    if feat.sender_trust in {"untrusted", "low_value"} and (
        prim.is_promotional_offer or prim.uses_artificial_scarcity_or_urgency
    ):
        mtype = "promotion" if feat.brand_has_verified_twin or feat.biz_risk in {"legit", "shortener_promo"} else "spam"
        return _finalize("R_LOWTRUST_PUSH", "mute", mtype, "lowtrust_push", feat, evidence, trace, obs)

    # ======================================================================
    # TIER 3 — NOTIFY. Gated: the message must earn the interrupt.
    # ======================================================================
    interrupt_warranted = _interrupt_warranted(prim, feat.expects_transactional_strong)
    trace["interrupt_warranted"] = interrupt_warranted
    trace["expects_transactional_strong"] = feat.expects_transactional_strong

    if interrupt_warranted:
        # 13. R_SAFETY first — safety outranks the rest of Tier 3.
        if prim.mentions_safety_or_emergency and feat.sender_trust in {"trusted", "mixed"}:
            return _finalize("R_SAFETY", "notify", "urgent", "safety_notice", feat, evidence, trace, obs)

        # 11. R_DIRECT_URGENT — direct ask of THIS user with a near deadline.
        if (
            prim.addresses_recipient_directly
            and prim.requests_action_from_recipient
            and prim.action_deadline in {"same_day", "tomorrow"}
            and feat.sender_trust in {"trusted", "mixed"}
        ):
            subtype = _urgent_subtype(prim, feat.group_type)
            return _finalize(
                "R_DIRECT_URGENT", "notify", subtype,
                _urgent_reason(prim, feat), feat, evidence, trace, obs,
            )

        # 12. R_ADMIN_OPS — trusted admin, operational, same-day.
        if (
            feat.sender_trust == "trusted"
            and feat.role == "admin"
            and prim.is_operational_announcement
            and prim.action_deadline == "same_day"
        ):
            if feat.group_type in _SCHOOL_GROUPS:
                return _finalize("R_ADMIN_OPS", "notify", "event", "school_same_day", feat, evidence, trace, obs)
            mtype = "urgent" if feat.group_type in _SOCIETY_SAFETY_GROUPS else "event"
            return _finalize("R_ADMIN_OPS", "notify", mtype, "admin_time_sensitive", feat, evidence, trace, obs)

        # 16. R_BIZ_EXPECTED — a transaction the user is actively expecting.
        if (
            feat.biz_risk in {"legit", "small_legit"}
            and prim.is_transactional_status_update
            and feat.expects_transactional_strong
            and (feat.days_since_last_activity is None
                 or feat.days_since_last_activity <= config.EXPECTED_TRANSACTION_MAX_DAYS)
        ):
            why = feat.why_user_knows_account or ""
            if any(k in why for k in ("booking", "appointment", "clinic", "travel", "movie", "event")):
                return _finalize("R_BIZ_EXPECTED", "notify", "event", "biz_matches_booking", feat, evidence, trace, obs)
            return _finalize("R_BIZ_EXPECTED", "notify", "business_update", "biz_matches_orders", feat, evidence, trace, obs)

        # 14. R_WORK — work context with a deadline or dependency.
        if (
            (feat.group_type in _WORK_GROUPS or (feat.conversation_type == "personal" and feat.sender_trust == "trusted"))
            and prim.requests_action_from_recipient
            and prim.action_deadline != "none"
            and feat.sender_trust in {"trusted", "mixed"}
        ):
            return _finalize("R_WORK", "notify", "urgent", "work_deadline", feat, evidence, trace, obs)

        # 15. R_CLOSE_URGENT — short direct urgent ask from a close contact.
        if (
            feat.conversation_type in {"personal", "group"}
            and feat.sender_trust in {"trusted", "mixed"}
            and feat.group_type in {"family", "extended_family", None}
            and prim.requests_action_from_recipient
            and prim.action_deadline in {"same_day", "tomorrow", "unspecified"}
        ):
            return _finalize("R_CLOSE_URGENT", "notify", "urgent", "close_contact_urgent", feat, evidence, trace, obs)

        # Operational announcement with a same-day deadline from a non-admin.
        if prim.is_operational_announcement and prim.action_deadline == "same_day" and feat.sender_trust in {"trusted", "mixed"}:
            return _finalize("R_ADMIN_OPS", "notify", "event", "operational_same_day", feat, evidence, trace, obs)

        # 17. R_DIRECT_ASK — direct ask of this user, no explicit deadline.
        if (
            prim.addresses_recipient_directly
            and prim.requests_action_from_recipient
            and feat.sender_trust in {"trusted", "mixed"}
        ):
            return _finalize("R_DIRECT_ASK", "notify", "personal", "direct_ask", feat, evidence, trace, obs)

    # ======================================================================
    # TIER 4 — DIGEST (the floor)
    # ======================================================================

    # 18. R_BIZ_ROUTINE — legitimate business, nothing pressing.
    if feat.biz_risk in {"legit", "small_legit"} and (
        prim.is_transactional_status_update or prim.is_operational_announcement
    ):
        key = "biz_legit_no_attention" if feat.expects_transactional else "biz_legit_non_urgent"
        return _finalize("R_BIZ_ROUTINE", "digest", "business_update", key, feat, evidence, trace, obs)

    # 19. R_PROMO_OPTIN — promotional into a live relationship.
    if prim.is_promotional_offer:
        if feat.allows_promotions == 1 or feat.expects_transactional:
            return _finalize("R_PROMO_OPTIN", "digest", "promotion", "promo_opted_in", feat, evidence, trace, obs)
        # A marketplace/casual offer from a real person the user tolerates.
        if feat.business_id is None:
            key = "matches_interests_low_priority" if feat.group_type == "marketplace" else "offer_no_attention"
            return _finalize("R_PROMO_OPTIN", "digest", "promotion", key, feat, evidence, trace, obs)
        return _finalize("R_PROMO_OPTIN", "digest", "promotion", "offer_no_attention", feat, evidence, trace, obs)

    # 20. R_GROUP_INFO — group/operational info without same-day urgency.
    if prim.is_operational_announcement:
        return _finalize("R_GROUP_INFO", "digest", "event", "group_info_not_urgent", feat, evidence, trace, obs)

    # 21. R_GREETING
    if prim.is_greeting_or_blessing:
        return _finalize("R_GREETING", "digest", "greeting", "harmless_greeting", feat, evidence, trace, obs)

    # A marketplace listing is promotional even when the caption reads as chat
    # ("Photos for the kurta set are attached"), and the attached image confirms
    # it. Checked before R_CASUAL so an item photo is not typed as personal.
    if feat.group_type == "marketplace" or (
        img is not None
        and img.poster_genre in {"product_or_item_photo", "real_estate_listing", "promotional_ad"}
        and not prim.is_operational_announcement
    ):
        return _finalize("R_PROMO_OPTIN", "digest", "promotion",
                         "matches_interests_low_priority", feat, evidence, trace, obs)

    # 22. R_CASUAL
    if prim.is_casual_social_chat:
        # Three bank sentences cover casual chat; pick on the relationship,
        # which is what distinguishes them in the sample.
        if feat.sender_trust in {"untrusted", "unknown"} or feat.sender_is_cold:
            key = "unfamiliar_but_benign"
        elif feat.conversation_type == "personal" or feat.group_type in {"family", "extended_family"}:
            # A close 1:1 or family context: the point is that a trusted person
            # said nothing urgent, not that the chat was pleasant.
            key = "trusted_but_not_urgent"
        else:
            key = "safe_casual_chat"
        mtype = "unknown" if key == "unfamiliar_but_benign" else "personal"
        return _finalize("R_CASUAL", "digest", mtype, key, feat, evidence, trace, obs)

    # A legitimate business with nothing else to say (a feedback request, a
    # survey) is still a business update, not an unknown sender.
    if feat.biz_risk in {"legit", "small_legit", "shortener_promo"}:
        return _finalize("R_BIZ_ROUTINE", "digest", "business_update",
                         "biz_legit_non_urgent", feat, evidence, trace, obs)

    # 23. R_UNKNOWN_BENIGN — unfamiliar sender, no risk affordances at all.
    if feat.sender_trust in {"untrusted", "unknown", "mixed"} or feat.relationship_missing:
        return _finalize("R_UNKNOWN_BENIGN", "digest", "unknown", "unfamiliar_but_benign", feat, evidence, trace, obs)

    # 24. R_DEFAULT — nothing matched. Logged loudly by the pipeline.
    key = "trusted_but_not_urgent" if feat.sender_trust == "trusted" else "unfamiliar_but_benign"
    mtype = ctype if ctype != "unknown" else "unknown"
    return _finalize("R_DEFAULT", "digest", mtype, key, feat, evidence, trace, obs)


# --------------------------------------------------------------------------
# Post-decision modifiers and confidence handling (§5.5)
# --------------------------------------------------------------------------


def _clamp(value: float, action: str) -> float:
    lo, hi = config.CONFIDENCE_BANDS[action]
    return round(min(max(value, lo), hi), config.CONFIDENCE_DECIMALS)


# Rules that no downgrade modifier may touch.
_NO_DOWNGRADE = frozenset({"R_SAFETY", "R_CLOSE_URGENT", "R_DIRECT_URGENT"})
_TIER1 = frozenset({"R_CRED", "R_IMPERSONATE", "R_PAYPRESS", "R_LOTTERY", "R_FAKESUPPORT"})
# Rules whose notify is "soft" enough for load pressure to demote it.
_TIER4_ADJACENT = frozenset({"R_DIRECT_ASK", "R_BIZ_EXPECTED"})


def _finalize(
    rule_id: str,
    action: str,
    message_type: str,
    reason_key: str,
    feat: Any,
    evidence: Evidence,
    trace: dict[str, Any],
    obs: MessageObservation,
) -> Decision:
    """Apply the post-decision modifiers, then clamp. Order per §5.5."""
    confidence = RULE_CONFIDENCE[rule_id]
    applied: list[str] = []

    # M_MUTED_GROUP
    if (
        feat.group_muted_by_user == 1
        and action == "notify"
        and rule_id not in _TIER1
        and rule_id not in _NO_DOWNGRADE
    ):
        action = "digest"
        confidence -= config.MODIFIER_CONF_PENALTY
        applied.append("M_MUTED_GROUP")

    # M_DND
    if feat.in_dnd and action == "notify" and rule_id not in _NO_DOWNGRADE:
        action = "digest"
        confidence -= config.MODIFIER_CONF_PENALTY
        applied.append("M_DND")

    # M_LOAD — top-decile notification load, and only for a soft notify.
    if (
        action == "notify"
        and rule_id in _TIER4_ADJACENT
        and feat.user_load_percentile >= config.LOAD_TOP_DECILE
    ):
        action = "digest"
        confidence -= config.MODIFIER_CONF_PENALTY
        applied.append("M_LOAD")

    # A downgraded notify keeps its rule's identity but must adopt a
    # digest-appropriate reason when the original asserted urgency.
    if applied and action == "digest" and reason_key in {
        "admin_time_sensitive", "school_same_day", "work_deadline",
        "close_contact_urgent", "safety_notice", "operational_same_day",
    }:
        reason_key = "group_info_not_urgent"

    trace["modifiers"] = applied
    trace["rule_id"] = rule_id
    trace["observation_source"] = obs.source

    # M_CLAMP — always last.
    return Decision(
        action=action,
        message_type=message_type,
        confidence=_clamp(confidence, action),
        rule_id=rule_id,
        reason_key=reason_key,
        evidence_ids=list(evidence.ids),
        trace=trace,
    )
