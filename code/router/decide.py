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
from router.reasons import reason_for, resolve_reason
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
    sender_kind: str | None = None

    @property
    def reason(self) -> str:
        # Tier 0/1 keys resolve to fixed sentences; everything else composes
        # sender + signal + consequence. See reasons.resolve_reason.
        return resolve_reason(self.sender_kind, self.reason_key, self.action)

    def evidence_str(self) -> str:
        return ";".join(self.evidence_ids) if self.evidence_ids else config.EVIDENCE_NONE


# --------------------------------------------------------------------------
# Confidence (§2.4)
#
# OVERFITTING REVIEW: this was 24 per-rule constants, each hand-placed inside a
# per-action band and then hard-clamped back into that band by M_CLAMP. Both the
# per-rule values and the clamp were calibrated against 30 exemplar rows, so the
# emitted confidence encoded the sample's accuracy rather than this system's.
#
# Replaced by THREE coarse values, one per outcome tier, taken from the sample's
# observed per-action means (notify 0.874, mute 0.836, digest 0.816). Confidence
# is now derived from the FINAL action after modifiers — so a notify downgraded
# by DND reports digest-level confidence rather than keeping a notify-level one —
# and nothing is clamped, because a constant cannot leave its own band.
#
# The cost is honest: confidence now carries no information beyond the action.
# That matches the sample, where the three bands barely overlap, and it is the
# defensible prior when per-rule reliability is unmeasurable on 30 rows.
# --------------------------------------------------------------------------
TIER_CONFIDENCE: dict[str, float] = {
    "notify": 0.87,   # Tier 3
    "mute": 0.84,     # Tiers 0-2
    "digest": 0.82,   # Tier 4
}

# SUGGESTION 3: flat bands are well-centred (ECE 0.030) but carry no
# discrimination, which is what the Brier regression measured. One structural
# step, keyed on CONTROL FLOW rather than on 24 tuned per-rule numbers:
#
#   +step  a Tier-0/Tier-1 decision — a deterministic content guard fired
#          (injection, credential request, impersonation), the highest-precision
#          path in the system
#   -step  a fallback/default path — R_DEFAULT or R_UNKNOWN_BENIGN, i.e. nothing
#          was positively recognised
#
# Two rule sets, one constant. Every emitted value still lands inside its
# action's observed band, which invariant 10 checks.
CONFIDENCE_STEP = 0.03
_HIGH_PRECISION_RULES = frozenset(
    {"R_INJECT", "R_CRED", "R_IMPERSONATE", "R_PAYPRESS", "R_LOTTERY", "R_FAKESUPPORT"}
)
_FALLBACK_RULES = frozenset({"R_DEFAULT", "R_UNKNOWN_BENIGN"})


def _confidence_for(action: str, rule_id: str) -> float:
    base = TIER_CONFIDENCE[action]
    if rule_id in _HIGH_PRECISION_RULES:
        base += CONFIDENCE_STEP
    elif rule_id in _FALLBACK_RULES:
        base -= CONFIDENCE_STEP
    lo, hi = config.CONFIDENCE_BANDS[action]
    return round(min(max(base, lo), hi), config.CONFIDENCE_DECIMALS)

# --------------------------------------------------------------------------
# Group classification (§5.5 rule 12)
#
# These were exact-string sets covering 9 of the 20 group_type values present,
# which meant 11 types fell silently through to a default nobody chose. They are
# now TOKEN matches with an explicit majority default, so an unseen group_type
# lands somewhere sane instead of vanishing.
#
# Order matters: `college_faculty` is both academic and work, and reads as work
# (a faculty member's deadline is a work deadline), so work tokens win.
# --------------------------------------------------------------------------
_WORK_TOKENS = ("cowork", "work", "office", "faculty", "team", "staff", "colleague")
_SCHOOL_TOKENS = ("school", "college", "class", "club", "student", "alumni",
                  "course", "tuition", "academy", "dance", "book")
_SOCIETY_TOKENS = ("society", "safety", "caregiv", "apartment", "resident",
                   "neighbour", "neighbor", "building", "tower", "community")


def _group_kind(group_type: str | None) -> str:
    """'work' | 'school' | 'society' | 'social'  — never a silent fall-through.

    'social' is the explicit majority default: most group types in a messaging
    app are social rather than institutional, and a social group is the
    conservative assumption because it earns no special urgency treatment.
    """
    if not group_type:
        return "social"
    g = str(group_type).strip().lower()
    if any(t in g for t in _WORK_TOKENS):
        return "work"
    if any(t in g for t in _SCHOOL_TOKENS):
        return "school"
    if any(t in g for t in _SOCIETY_TOKENS):
        return "society"
    return "social"


def _sender_kind(feat: Any) -> str:
    """Slot-1 sender clause key, derived from input schema fields.

    Keyed on trust / verification / relationship features — all inputs — so it
    generalizes to senders the sample never contained. Never consulted by
    Tier 0 or Tier 1, whose reasons are fixed and sender-independent.
    """
    if feat.business_id is not None:
        if feat.biz_risk == "impersonation":
            return "unverified_business"
        if feat.biz_risk in {"legit", "shortener_promo"} or feat.verified == 1:
            return "verified_business"
        if feat.relationship_missing:
            return "first_contact"
        return "known_business"

    trust = feat.sender_trust
    if trust == "trusted":
        kind = _group_kind(feat.group_type)
        if feat.role == "admin":
            return "school_admin" if kind == "school" else "trusted_admin"
        if kind == "work":
            return "work_contact"
        if kind == "social" and feat.conversation_type in {"personal", "group"}:
            return "close_contact"
        return "trusted_sender"
    if trust == "low_value":
        return "low_value_sender"
    if trust == "untrusted":
        return "untrusted_sender"
    if feat.sender_is_cold or feat.relationship_missing:
        return "first_contact"
    if trust == "unknown":
        return "unfamiliar"
    # `mixed` — history exists and is neither clean nor damning. That is a real
    # class (the family contact, the marketplace seller), not a fallback.
    return "known_contact"


# --------------------------------------------------------------------------
# Content typing — derives message_type from OBSERVATIONS only.
# --------------------------------------------------------------------------
def _urgent_subtype(obs: TextObservation, group_type: str | None = None) -> str:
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
    if obs.is_transactional_status_update and not obs.is_operational_announcement:
        return "business_update"
    # RECOMMENDATION 2, TESTED AND NOT ADOPTED. The prediction was that removing
    # group_type from type selection would drop split A and raise split B, the
    # inversion signature that vindicated reason composition. It did not invert:
    #
    #   group_type in type selection   A 0.938 | B 0.571
    #   removed (clean)                A 0.938 | B 0.500
    #   removed + operational->event   A 0.875 | B 0.429
    #
    # A was unchanged and B fell, so this branch is not a fitted selector — it
    # carries signal on unseen rows. Retained, deliberately NARROW: school and
    # college contexts only, one of four `_group_kind` values, not a per-type
    # mapping over 20 group values. Caveat: the effect is ONE row on a 14-row
    # holdout, so this is weak evidence for keeping, not proof.
    if group_type is not None and _group_kind(group_type) == "school":
        return "event"
    return "urgent"


# --------------------------------------------------------------------------
# Type vetoes — structure FORBIDS, it does not SELECT.
#
# The distinction that has held across this whole project: a structural guard
# generalizes, a structural selector guesses. `verified`, `forwarded_count` and
# `conversation_type` cannot tell you which of eleven types a message IS, but
# they can tell you which types it CANNOT be, and those exclusions are entailed
# by the schema for any input.
#
# So content selects the type and structure only vetoes illegal combinations,
# remapping to the nearest legal alternative.
# --------------------------------------------------------------------------

# Safety verdicts are exempt from the `verified` veto. A verified business
# account can be compromised or spoofed, and §2.3d-bis's whole point is that
# `biz_risk == "legit"` must not exempt a message from the OTP/payment rules.
# Letting "verified => not scam" reach Tier 0/1 would silently undo invariant 2b
# and the msg_046 property. The veto applies only to content-selected types.
_SAFETY_RULES = frozenset(
    {"R_INJECT", "R_CRED", "R_IMPERSONATE", "R_PAYPRESS", "R_LOTTERY", "R_FAKESUPPORT"}
)

# Forward is structurally certain at a high forward count, regardless of what
# the content layer thought (§2.3a: the u_051 chain-forward cluster).
FORWARD_CERTAIN_COUNT = 10


def _apply_type_vetoes(message_type: str, feat: Any, obs: TextObservation, rule_id: str) -> str:
    """Forbid schema-impossible (type, context) combinations. Never selects."""
    # --- veto: a verified business is not a scammer or a spammer ---
    # (content-selected types only; see _SAFETY_RULES above)
    if rule_id not in _SAFETY_RULES and feat.verified == 1 and message_type in {"scam", "spam"}:
        message_type = "promotion" if obs.is_promotional_offer else "business_update"

    # NOTE: an earlier draft also vetoed `spam` unless the sender was an
    # unverified business. That inverted the intent — "verified=0 business can
    # be spam" is a permission, not a requirement — and it pushed person-sent
    # hard-sells (msg_020, msg_073) to `unknown`, which is strictly less
    # informative. Removed. A person can send spam.

    # --- veto: nothing with forwarded_count == 0 is a forward ---
    if message_type == "forward" and feat.forwarded_count == 0:
        message_type = "greeting" if obs.is_greeting_or_blessing else "personal"

    # --- structural certainty: a heavily forwarded message IS a forward ---
    if feat.forwarded_count >= FORWARD_CERTAIN_COUNT and message_type in {
        "greeting", "personal", "unknown"
    }:
        message_type = "forward"

    # --- veto: a business conversation is not personal chat or a greeting ---
    if feat.conversation_type == "business" and message_type in {"personal", "greeting"}:
        message_type = "promotion" if obs.is_promotional_offer else "business_update"

    return message_type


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
        # OVERFITTING REVIEW: this previously split three ways
        # (first-contact / fake-support / verification-flow) on 1-2 labelled
        # rows each. Collapsed to the single most frequent reason for this rule
        # (11 of 12 firings), which is also the one entailed by the guard: the
        # rule fires precisely because a credential was requested.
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
        conf = _confidence_for("mute", "R_INJECT")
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
        return _finalize("R_OPTOUT", "mute", "promotion", "optout_marketing", feat, evidence, trace, obs)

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
            # OVERFITTING REVIEW: the reason previously branched five ways on
            # group type and role. Collapsed to the sentence entailed by the
            # guard itself — this rule fires only when the message addresses
            # this user directly AND asks them to act, which is exactly what
            # `direct_ask` states. (Majority over the fitted branching was
            # 7 admin_time_sensitive vs 6 direct_ask out of 21 — inside noise,
            # and the admin sentence is factually false for non-admin senders.)
            subtype = _urgent_subtype(prim, feat.group_type)
            return _finalize(
                "R_DIRECT_URGENT", "notify", subtype,
                "direct_request", feat, evidence, trace, obs,
            )

        # 12. R_ADMIN_OPS — trusted admin, operational, same-day.
        if (
            feat.sender_trust == "trusted"
            and feat.role == "admin"
            and prim.is_operational_announcement
            and prim.action_deadline == "same_day"
        ):
            # Type from CONTENT, not from which group it arrived in (rec 2).
            # The sender clause still names a school admin where that applies —
            # that is reason composition, which restates a guard, not type
            # selection among eleven classes.
            return _finalize("R_ADMIN_OPS", "notify", _urgent_subtype(prim, feat.group_type),
                             "same_day_ops", feat, evidence, trace, obs)

        # 16. R_BIZ_EXPECTED — a transaction the user is actively expecting.
        if (
            feat.biz_risk in {"legit", "small_legit"}
            and prim.is_transactional_status_update
            and feat.expects_transactional_strong
            and (feat.days_since_last_activity is None
                 or feat.days_since_last_activity <= config.EXPECTED_TRANSACTION_MAX_DAYS)
        ):
            # Collapsed to the majority type+reason (3 of 4 firings); the
            # booking variant keyed on a hand-listed keyword set.
            return _finalize("R_BIZ_EXPECTED", "notify", "business_update",
                             "expected_transaction", feat, evidence, trace, obs)

        # 14. R_WORK — work context with a deadline or dependency.
        if (
            (_group_kind(feat.group_type) == "work"
             or (feat.conversation_type == "personal" and feat.sender_trust == "trusted"))
            and prim.requests_action_from_recipient
            and prim.action_deadline != "none"
            and feat.sender_trust in {"trusted", "mixed"}
        ):
            return _finalize("R_WORK", "notify", "urgent", "work_deadline", feat, evidence, trace, obs)

        # 15. R_CLOSE_URGENT — short direct urgent ask from a close contact.
        if (
            feat.conversation_type in {"personal", "group"}
            and feat.sender_trust in {"trusted", "mixed"}
            and _group_kind(feat.group_type) == "social"
            and prim.requests_action_from_recipient
            and prim.action_deadline in {"same_day", "tomorrow", "unspecified"}
        ):
            return _finalize("R_CLOSE_URGENT", "notify", "urgent", "direct_request", feat, evidence, trace, obs)

        # Operational announcement with a same-day deadline from a non-admin.
        if prim.is_operational_announcement and prim.action_deadline == "same_day" and feat.sender_trust in {"trusted", "mixed"}:
            return _finalize("R_ADMIN_OPS", "notify", "event", "same_day_ops", feat, evidence, trace, obs)

        # 17. R_DIRECT_ASK — direct ask of this user, no explicit deadline.
        if (
            prim.addresses_recipient_directly
            and prim.requests_action_from_recipient
            and feat.sender_trust in {"trusted", "mixed"}
        ):
            # Type from content (+ the narrow school branch), not hardcoded
            # "personal" as before.
            return _finalize("R_DIRECT_ASK", "notify", _urgent_subtype(prim, feat.group_type),
                             "direct_request", feat, evidence, trace, obs)

    # ======================================================================
    # TIER 4 — DIGEST (the floor)
    # ======================================================================

    # 18. R_BIZ_ROUTINE — legitimate business, nothing pressing.
    if feat.biz_risk in {"legit", "small_legit"} and (
        prim.is_transactional_status_update or prim.is_operational_announcement
    ):
        # Collapsed to the majority reason (6 of 8 firings).
        return _finalize("R_BIZ_ROUTINE", "digest", "business_update",
                         "biz_routine", feat, evidence, trace, obs)

    # 19. R_PROMO_OPTIN — promotional into a live relationship.
    if prim.is_promotional_offer:
        # Collapsed to the majority reason (3 of 6 firings); the previous
        # three-way split keyed on marketplace membership and business_id.
        return _finalize("R_PROMO_OPTIN", "digest", "promotion", "promo_relevant",
                         feat, evidence, trace, obs)

    # 20. R_GROUP_INFO — group/operational info without same-day urgency.
    if prim.is_operational_announcement:
        return _finalize("R_GROUP_INFO", "digest", "event", "group_info", feat, evidence, trace, obs)

    # 21. R_GREETING
    if prim.is_greeting_or_blessing:
        return _finalize("R_GREETING", "digest", "greeting", "greeting", feat, evidence, trace, obs)

    # SUGGESTION 2 (A5, structural half only): an attached ITEM PHOTO is a
    # promotion signal keyed on schema fields (media_type + the image
    # observation's genre). The deleted half was the marketplace GROUP
    # membership test, which was the actual single-row fit.
    if img is not None and img.poster_genre in {
        "product_or_item_photo", "real_estate_listing", "promotional_ad"
    } and not prim.is_operational_announcement and not prim.mentions_safety_or_emergency:
        return _finalize("R_PROMO_OPTIN", "digest", "promotion", "promo_relevant",
                         feat, evidence, trace, obs)

    # 22. R_CASUAL
    if prim.is_casual_social_chat:
        # OVERFITTING REVIEW: previously a three-way reason split derived from
        # four labelled rows, plus a type split. Collapsed to the sentence that
        # restates the guard. (safe_casual_chat and trusted_but_not_urgent tied
        # at 3 firings each; the former is what the rule actually detects.)
        return _finalize("R_CASUAL", "digest", "personal", "casual_chat",
                         feat, evidence, trace, obs)

    # 23. R_UNKNOWN_BENIGN — unfamiliar sender, no risk affordances at all.
    if feat.sender_trust in {"untrusted", "unknown", "mixed"} or feat.relationship_missing:
        return _finalize("R_UNKNOWN_BENIGN", "digest", "unknown", "no_risk_signal", feat, evidence, trace, obs)

    # 24. R_DEFAULT — nothing matched. Logged loudly by the pipeline.
    # Single reason: the fallback makes no claim about the sender, because by
    # definition nothing about the message was recognised.
    mtype = ctype if ctype != "unknown" else "unknown"
    return _finalize("R_DEFAULT", "digest", mtype, "unfamiliar_but_benign",
                     feat, evidence, trace, obs)


# --------------------------------------------------------------------------
# Post-decision modifiers and confidence handling (§5.5)
# --------------------------------------------------------------------------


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
    """Apply the post-decision modifiers, then set confidence from the outcome."""
    applied: list[str] = []

    # M_MUTED_GROUP
    if (
        feat.group_muted_by_user == 1
        and action == "notify"
        and rule_id not in _TIER1
        and rule_id not in _NO_DOWNGRADE
    ):
        action = "digest"
        applied.append("M_MUTED_GROUP")

    # M_DND
    if feat.in_dnd and action == "notify" and rule_id not in _NO_DOWNGRADE:
        action = "digest"
        applied.append("M_DND")

    # M_LOAD — top-decile notification load, and only for a soft notify.
    if (
        action == "notify"
        and rule_id in _TIER4_ADJACENT
        and feat.user_load_percentile >= config.LOAD_TOP_DECILE
    ):
        action = "digest"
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

    # Structure vetoes illegal (type, context) combinations. Applied after the
    # modifiers so it sees the final action's context, and before the Decision
    # is built so nothing downstream can reintroduce an impossible type.
    message_type = _apply_type_vetoes(message_type, feat, obs.primary(), rule_id)

    # Slot 1 is computed only for composing tiers. Tier-1 safety reasons are
    # fixed sentences, so they never consult sender trust — the reason string
    # is as trust-independent as the action and the message_type.
    sender_kind = None if rule_id in _TIER1 else _sender_kind(feat)
    trace["sender_kind"] = sender_kind

    # Confidence follows the FINAL action, so a downgraded notify reports
    # digest-level confidence. No clamp: a constant cannot leave its own band.
    return Decision(
        action=action,
        message_type=message_type,
        confidence=_confidence_for(action, rule_id),
        rule_id=rule_id,
        reason_key=reason_key,
        evidence_ids=list(evidence.ids),
        trace=trace,
        sender_kind=sender_kind,
    )
