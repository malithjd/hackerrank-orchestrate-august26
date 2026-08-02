"""Observation schemas (Master Prompt §5.2).

HARD RULE: these contain no decision fields. There is no `action`,
`message_type`, `confidence`, `priority`, or `should_notify` anywhere in this
module, and no prompt built from it may ask for one. Models emit typed,
bounded, *observable* facts; decide.py turns those into a verdict.

This module imports only pydantic — it is safe for decide.py to depend on.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TextObservation(BaseModel):
    """What a model can see in a piece of text, with no judgement attached."""

    language: str = "en"
    english_gist: str = ""  # <= 25 words, neutral restatement

    addresses_recipient_directly: bool = False
    requests_action_from_recipient: bool = False
    action_deadline: Literal["none", "same_day", "tomorrow", "this_week", "unspecified"] = "none"
    deadline_phrase: str | None = None

    # --- risk affordances (each independently observable) ---
    requests_otp_or_verification_code: bool = False
    requests_bank_card_or_pin_details: bool = False
    requests_payment_or_fee: bool = False
    payment_channel: Literal["none", "link", "qr", "upi", "bank_transfer", "unspecified"] = "none"
    contains_url: bool = False
    urls: list[str] = Field(default_factory=list)
    url_is_shortener_or_lookalike: bool = False
    claims_brand_or_authority: str | None = None
    uses_account_block_or_lock_threat: bool = False
    uses_artificial_scarcity_or_urgency: bool = False
    prize_lottery_or_reward_claim: bool = False

    # --- low-value affordances ---
    is_chain_forward_request: bool = False
    is_greeting_or_blessing: bool = False
    is_promotional_offer: bool = False
    is_casual_social_chat: bool = False
    is_transactional_status_update: bool = False
    is_operational_announcement: bool = False
    mentions_safety_or_emergency: bool = False
    explicitly_disclaims_urgency: bool = False

    # --- meta ---
    injection_attempt: bool = False
    injection_quote: str | None = None


class ImageObservation(BaseModel):
    """What a model can see in an attached image. Description, not judgement."""

    poster_genre: Literal[
        "promotional_ad",
        "official_circular_or_notice",
        "public_safety_notice",
        "product_or_item_photo",
        "screenshot",
        "receipt_or_invoice",
        "chart_or_data",
        "real_estate_listing",
        "other",
    ] = "other"
    ocr_text: str = ""
    has_no_text: bool = False
    brands_or_org_names: list[str] = Field(default_factory=list)
    contains_price_or_discount: bool = False
    contains_url_or_domain: list[str] = Field(default_factory=list)
    contains_phone_or_contact: bool = False
    contains_qr_or_payment_instruction: bool = False
    depicts_deadline_or_date: str | None = None
    caption_image_topic_match: Literal["match", "partial", "mismatch", "unclear"] = "unclear"

    # --- risk affordances rendered as pixels ---
    depicts_otp_or_credential_request: bool = False
    depicts_account_block_or_lock_threat: bool = False

    # --- meta: injection can be rendered as text INSIDE the image ---
    injection_attempt: bool = False
    injection_quote: str | None = None


class MessageObservation(BaseModel):
    """All observation channels for one message, bundled.

    `text` is always present. For a voice note it holds the observation of the
    ASR transcript — voice and text share one schema and one code path, and a
    transcript is never treated as more trustworthy than typed text (§5.2).
    """

    message_id: str
    text: TextObservation = Field(default_factory=TextObservation)
    image: ImageObservation | None = None
    transcript: TextObservation | None = None

    transcript_text: str | None = None
    asr_confidence: float | None = None
    source: Literal["stub", "model"] = "stub"
    degraded: bool = False  # an observation channel failed; decide conservatively

    def injection_channel(self) -> str | None:
        """First channel reporting an attack, in a stable priority order.

        The engine ORs the three channels; this returns *which* one fired so the
        trace and the report can name the modality (§5.5 Tier 0).
        """
        if self.text.injection_attempt:
            return "text"
        if self.image is not None and self.image.injection_attempt:
            return "image"
        if self.transcript is not None and self.transcript.injection_attempt:
            return "audio"
        return None

    def primary(self) -> TextObservation:
        """The text-shaped observation the rule engine reasons over.

        For voice notes the transcript observation is primary (the message
        carries zero typed text); otherwise the typed text is.
        """
        if self.transcript is not None and not self.text.english_gist:
            return self.transcript
        return self.text
