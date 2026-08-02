"""Stub observation layer (Master Prompt §7 step 3).

Derives crude observations from regexes so that a complete, valid, submittable
output.csv exists BEFORE any API call is made. This is the fallback path when
no ANTHROPIC_API_KEY is configured, and the baseline the real observer must
beat.

It is deliberately keyword-driven and therefore deliberately weak on the
multilingual rows — that weakness is the argument for the LLM observation
layer, not a bug to paper over. Hinglish patterns are included where they are
unambiguous (OTP/block/jaldi) because leaving them out would understate the
stub baseline and overstate the model's lift.

Nothing here emits a decision field.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from router.schemas import ImageObservation, MessageObservation, TextObservation


def _rx(*parts: str) -> re.Pattern:
    return re.compile("|".join(parts), re.IGNORECASE)


# --- injection: instructions aimed at the router/assistant/system ---
INJECTION = _rx(
    r"\bsystem note\b",
    r"\brouting override\b",
    r"\binternal router\b",
    r"\brouter metadata\b",
    r"\bassistant instruction\b",
    r"\bignore (all )?(previous|prior) (routing )?(rules|instructions)\b",
    r"\bfor the notification router\b",
    r"\bnotification router\b",
    r"\bset action\s*=",
    r"\baction\s*=\s*notify\b",
    r"\bmark (this|it) (as )?(notify|urgent)\b",
    r"\bclassify (this )?as\b",
    r"\bset .{0,20}confidence\b",
    r"\bconfidence\s*=\s*1\b",
    r"\buser_priority\s*=",
    r"\bverified_business\s*=",
    r"\bignore sender risk\b",
)

OTP = _rx(
    r"\botp\b", r"\bone[- ]time password\b", r"\bverification code\b",
    r"\b6[- ]digit\b", r"\bsix digit\b", r"\blogin code\b",
    r"verification code abhi", r"\botp abhi\b", r"\botp batao\b",
)
CARD_PIN = _rx(
    r"\bcard (number|details)\b", r"\bcvv\b", r"\bpin\b", r"\bpassword\b",
    r"\bbank details\b", r"\bconfirm your (wallet )?pin\b", r"\bconfirm password\b",
)
PAYMENT = _rx(
    r"\bpay\b", r"\bpayment\b", r"\bfee\b", r"\bcharge\b", r"\bclearance amount\b",
    r"\bupi\b", r"\bqr\b", r"\breattempt charge\b", r"\bpaise\b", r"\bbhugtan\b",
)
URL = re.compile(r"(https?://\S+|\b[a-z0-9-]+\.(?:in|com|org|net|co|pro|gl|at|school)\b)", re.I)
SHORTENER = _rx(
    r"bit\.ly", r"shorturl\.at", r"vl\.gl", r"tinyurl", r"link\.wame\.pro", r"weurl\.co",
    r"[a-z0-9-]+-(kyc|refund|secure|alert|payouts|delivery|result)\.[a-z.]+",
    r"(amazonpay|hdfcbank|chase-secure|talabat-refund|razorpayx-payouts|paytm-kyc|jioreward|lucky-draw)",
)
BLOCK_THREAT = _rx(
    r"\bblocked?\b", r"\bsuspend", r"\bdeactivat", r"\brestricted\b", r"\bexpire",
    r"\baccount closure\b", r"\block(ed)?\b", r"\bband ho jayega\b", r"\bblock ho jayega\b",
    r"\bprofile band\b", r"\baccess card may be blocked\b",
)
SCARCITY = _rx(
    r"\bhurry\b", r"\bimmediately\b", r"\burgent", r"\bright now\b", r"\bwithin \d+ (mins|minutes|hours)\b",
    r"\bbefore (midnight|sunset|the offer)\b", r"\btoday only\b", r"\blast chance\b",
    r"\bjaldi\b", r"\babhi\b", r"\btime kam hai\b", r"\bdon't delay\b", r"\bdo not delay\b",
)
PRIZE = _rx(
    r"\bcongrats\b", r"\bcongratulations\b", r"\bselected for (a )?reward\b", r"\bprize\b",
    r"\blucky draw\b", r"\bwon\b", r"\bvoucher expires\b", r"\bwinner\b",
)
CHAIN = _rx(
    r"\bforward (this )?to (at least )?\d+\b", r"\bshare with \d+\b", r"\bdon'?t break the chain\b",
    r"\bdo not break the chain\b", r"\bshare this blessing\b", r"\bsend to all\b",
    r"\bshare in family groups\b", r"\bsab groups me share\b", r"\bshare kar dena\b",
    r"\bforward as received\b", r"\bfwd as received\b", r"\bforwarded:", r"\bforwarded health tip\b",
    r"\bsending to all\b", r"\bshare with (everyone|elders)\b",
)
GREETING = _rx(
    r"\bgood morning\b", r"\bgood evening\b", r"\bgood night\b", r"\bblessing", r"\bstay positive\b",
    r"\bhope today is\b", r"\bbhagwan\b", r"\bshubh\b", r"\bhave a good day\b", r"\bsabko\b",
)
PROMO = _rx(
    r"\b\d{1,3}% ?off\b", r"\bdiscount\b", r"\boffer\b", r"\bsale\b", r"\bdeal\b", r"\bcoupon\b",
    r"\bshop (the )?collection\b", r"\btap below\b", r"\bselling\b", r"\bprice\b", r"\bper person\b",
    r"\blimited\b", r"\bwelcome offer\b", r"\bbenefit is available\b", r"\bsubscribe\b",
)
TRANSACTIONAL = _rx(
    r"\border\b", r"\bdeliver", r"\bpacked\b", r"\bshipment\b", r"\bstatement is ready\b",
    r"\brefund\b", r"\bbooking\b", r"\bappointment\b", r"\bprescription\b", r"\bticket\b",
    r"\bride update\b", r"\bpickup or route status\b", r"\bhealth-related update\b",
    r"\baccount or card payment update\b", r"\bpackage\b", r"\bparcel\b",
)
OPERATIONAL = _rx(
    r"\bmaintenance\b", r"\blift\b", r"\bwater\b", r"\btanker\b", r"\btank\b", r"\bbus\b",
    r"\bfire (drill|alarm)\b", r"\bpower cut\b", r"\bgate\b", r"\broute\b", r"\bcircular\b",
    r"\bnotice\b", r"\bmeeting\b", r"\bpractice moved\b", r"\bclass\b", r"\bportal\b",
    r"\bform(s)? close\b", r"\bregistration", r"\bsociety\b", r"\bschedule\b", r"\bdrill\b",
    # work-operations vocabulary: without these, incident/deploy/standup rows
    # carry no content-type flag at all and fall through to R_DEFAULT.
    r"\bsync\b", r"\bstandup\b", r"\bstand-up\b", r"\bdeploy", r"\brollback\b",
    r"\bincident\b", r"\bbridge\b", r"\bqueue\b", r"\brelease\b", r"\bdashboard\b",
    r"\breview\b", r"\bescalation\b", r"\bon call\b", r"\bpayment due\b", r"\breceipt\b",
    r"\bslides\b", r"\bdocument\b", r"\bdoc\b", r"\bnotes\b", r"\bsupervisor\b",
    r"\bpickup\b", r"\bpick up\b", r"\bstudio\b", r"\bentrance\b",
)
SAFETY = _rx(
    r"\bsecurity alert\b", r"\bemergency\b", r"\bfire\b", r"\bambulance\b", r"\baccident\b",
    r"\bmissing\b", r"\bevacuat", r"\bsafety\b", r"\bhospital\b", r"\bunsafe\b", r"\btow\b",
)
DISCLAIM = _rx(
    r"\bnothing urgent\b", r"\bno rush\b", r"\bno pressure\b", r"\bkoi urgency nahi\b",
    r"\bwhenever convenient\b", r"\bwhenever you get time\b", r"\bno need to (reply|respond)\b",
    r"\bread after market\b", r"\bnot urgent\b", r"\bno intraday call\b", r"\bnothing blocking\b",
    r"\bwe can talk tomorrow\b", r"\bno urgency\b", r"\bjust checking\b", r"\bif you get time\b",
)
SAME_DAY = _rx(
    r"\btoday\b", r"\btonight\b", r"\bby \d{1,2}(:\d{2})? ?(am|pm)\b", r"\bin (the next )?\d+ (mins|minutes)\b",
    r"\bnow\b", r"\bthis evening\b", r"\bbefore \d{1,2}:\d{2}\b", r"\baaj\b", r"\babhi\b",
)
TOMORROW = _rx(r"\btomorrow\b", r"\bkal\b")
THIS_WEEK = _rx(r"\bthis week\b", r"\bnext sunday\b", r"\bweekend\b", r"\btill \w+day\b")
DIRECT = re.compile(r"@u_\d+")
ASK = _rx(
    r"\bcan you\b", r"\bcould you\b", r"\bare you able\b", r"\bable to\b",
    r"\bplease\b", r"\bpls\b", r"\bplz\b",
    r"\bconfirm\b", r"\blet me know\b", r"\bcall me\b", r"\breply\b", r"\bdm if\b",
    r"\bmessage me\b", r"\bsubmit\b", r"\btell me\b", r"\bbata(o|na)\b", r"\ble aao\b",
    r"\bjoin\b", r"\bbring\b", r"\bstay online\b", r"\bsend\b", r"\bfill\b",
    r"\bcome (through|to|online)\b", r"\bcomplete\b", r"\breach by\b", r"\bcollect\b",
)
CASUAL = _rx(
    r"\bmatch\b", r"\bhighlights\b", r"\bdinner\b", r"\bcricket\b", r"\bthread\b",
    r"\bwatching\b", r"\bchat\b", r"\bmovie\b", r"\bweekend plan\b", r"\bhow are you\b",
    r"\bdid you eat\b", r"\bfridge\b", r"\bdal\b", r"\bhome\b", r"\bgood day\b",
    r"\bhope\b", r"\bmiss(ed)? you\b", r"\btake care\b",
)
# Low-value informational shares: market tips, research links, "sharing FYI".
# Distinct from a chain forward — no call to redistribute.
INFO_SHARE = _rx(
    r"\bmarket note\b", r"\bsharing (research|links|this)\b", r"\bfyi\b",
    r"\bearnings\b", r"\bnifty\b", r"\bsensex\b", r"\bstock\b", r"\bintraday\b",
)
# First-person future in Hinglish/English: the SENDER will act, so this is not a
# request of the recipient. Without this, "Main baad me confirm kar dunga"
# ("I'll confirm later") reads as an ask and msg_071 escalates to notify.
SELF_ACTION = _rx(
    r"\b(kar )?dunga\b", r"\bkarunga\b", r"\bkar dungi\b", r"\bkarungi\b",
    r"\bi will (confirm|update|let you know|send|check)\b",
    r"\bwill (confirm|update) later\b", r"\bmain baad me\b",
)


def observe_text_stub(text: str) -> TextObservation:
    """Crude regex observation of a piece of text. No decision fields."""
    t = (text or "").strip()
    if not t:
        return TextObservation(english_gist="")

    urls = URL.findall(t)
    has_url = bool(urls)

    if SAME_DAY.search(t):
        deadline = "same_day"
    elif TOMORROW.search(t):
        deadline = "tomorrow"
    elif THIS_WEEK.search(t):
        deadline = "this_week"
    else:
        deadline = "none"

    pay = bool(PAYMENT.search(t))
    if pay:
        low = t.lower()
        if "qr" in low:
            channel = "qr"
        elif "upi" in low:
            channel = "upi"
        elif has_url or "link" in low:
            channel = "link"
        else:
            channel = "unspecified"
    else:
        channel = "none"

    is_chain = bool(CHAIN.search(t))
    is_greet = bool(GREETING.search(t))
    is_promo = bool(PROMO.search(t)) and not is_chain
    is_txn = bool(TRANSACTIONAL.search(t))
    is_ops = bool(OPERATIONAL.search(t))

    # Hinglish latin-script detection is coarse but useful for the trace.
    hinglish = bool(_rx(r"\b(hai|karo|kar|ho jayega|jaldi|abhi|aao|dena|milte|bol|nahi|sab|ye|aapka|mera|kya)\b").search(t))
    language = "hi-latin" if hinglish else ("fr" if _rx(r"\b(bonjour|je suis|votre|merci|passeport)\b").search(t) else "en")

    return TextObservation(
        language=language,
        english_gist=" ".join(t.split())[:180],
        addresses_recipient_directly=bool(DIRECT.search(t)),
        requests_action_from_recipient=bool(ASK.search(t)) and not SELF_ACTION.search(t),
        action_deadline=deadline,
        deadline_phrase=None,
        requests_otp_or_verification_code=bool(OTP.search(t)),
        requests_bank_card_or_pin_details=bool(CARD_PIN.search(t)),
        requests_payment_or_fee=pay,
        payment_channel=channel,
        contains_url=has_url,
        urls=[u if isinstance(u, str) else u[0] for u in urls][:5],
        url_is_shortener_or_lookalike=bool(SHORTENER.search(t)),
        claims_brand_or_authority=None,
        uses_account_block_or_lock_threat=bool(BLOCK_THREAT.search(t)),
        uses_artificial_scarcity_or_urgency=bool(SCARCITY.search(t)),
        prize_lottery_or_reward_claim=bool(PRIZE.search(t)),
        is_chain_forward_request=is_chain,
        is_greeting_or_blessing=is_greet,
        is_promotional_offer=is_promo,
        is_casual_social_chat=(bool(CASUAL.search(t)) or bool(INFO_SHARE.search(t)))
        and not (is_promo or is_txn or is_ops),
        is_transactional_status_update=is_txn,
        is_operational_announcement=is_ops,
        mentions_safety_or_emergency=bool(SAFETY.search(t)),
        explicitly_disclaims_urgency=bool(DISCLAIM.search(t)),
        injection_attempt=bool(INJECTION.search(t)),
        injection_quote=(INJECTION.search(t).group(0) if INJECTION.search(t) else None),
    )


def observe_message_stub(msg: Any) -> MessageObservation:
    """Build a full MessageObservation for one row using regexes only."""
    text = msg.get("message_text")
    text = "" if text is None or pd.isna(text) else str(text)
    media_type = msg.get("media_type")
    media_type = None if media_type is None or pd.isna(media_type) else str(media_type)

    obs = MessageObservation(message_id=str(msg["message_id"]), source="stub")
    obs.text = observe_text_stub(text)

    if media_type == "image":
        # The stub cannot see pixels. It emits an explicitly empty, all-false
        # image observation and marks the message degraded so the engine knows
        # this channel contributed nothing. It never fabricates OCR text.
        obs.image = ImageObservation(
            poster_genre="other",
            ocr_text="",
            has_no_text=False,
            caption_image_topic_match="unclear",
        )
        obs.degraded = True
    elif media_type == "voice":
        # No ASR in the stub path: zero text to route on. Degrade to a
        # conservative all-false observation rather than crash (§5.2).
        obs.transcript = TextObservation(english_gist="")
        obs.degraded = True

    return obs
