"""Observation orchestration (Master Prompt §5.2, §6).

Combines the three channels into one MessageObservation, cached per message.

Degradation is layered and explicit, because the channels have different
requirements:

  - ASR is LOCAL (faster-whisper) and needs no API key. It therefore runs
    whenever the package is importable, even with no credentials configured.
  - Text and image observation need the Anthropic API. Without a key they fall
    back to the regex stub.

That means an un-credentialled run still gets real transcripts for the 8 voice
notes — which otherwise carry zero routable content — while the text channel
degrades to regexes. Each fallback is recorded on the observation so the report
can state honestly which channel produced what.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd

from router import config
from router.cache import JsonCache, cache_key
from router.loaders import ContextStore
from router.observe_stub import observe_text_stub
from router.schemas import ImageObservation, MessageObservation, TextObservation

log = logging.getLogger(__name__)


def _asr_available() -> bool:
    try:
        import faster_whisper  # noqa: F401

        return True
    except ImportError:
        return False


class Observer:
    """Builds MessageObservations, caching every model call."""

    def __init__(self, store: ContextStore, use_cache: bool = True, with_media: bool = True):
        self.store = store
        self.cache = JsonCache(enabled=use_cache)
        self.use_cache = use_cache
        self.with_media = with_media

        # Also load a root .env here so the eval scripts and any direct
        # Observer use get the same credentials run.py does.
        from router.env import load_dotenv

        load_dotenv()

        self.client = None
        if os.environ.get("ANTHROPIC_API_KEY"):
            try:
                import anthropic

                self.client = anthropic.Anthropic(max_retries=config.MAX_RETRIES)
            except ImportError as exc:
                log.warning("anthropic SDK unavailable (%s); using the regex stub", exc)

        self.asr = with_media and _asr_available()
        if with_media and not self.asr:
            log.warning("faster-whisper unavailable; voice notes will carry no transcript")

        self.stats = {"text_model": 0, "text_stub": 0, "image_model": 0,
                      "image_skipped": 0, "asr": 0, "asr_failed": 0, "errors": 0}

    # ------------------------------------------------------------------
    def _observe_text(self, message_id: str, text: str, channel: str) -> TextObservation:
        """Model observation with cache; regex stub on absence or failure."""
        if not text.strip():
            return TextObservation(english_gist="")

        if self.client is None:
            self.stats["text_stub"] += 1
            return observe_text_stub(text)

        from router.observe_text import build_text_request, observe_text_model

        key = cache_key(channel, build_text_request(text))
        cached = self.cache.get(message_id, key)
        if cached is not None:
            return TextObservation.model_validate(cached)

        try:
            obs = observe_text_model(self.client, text)
            self.stats["text_model"] += 1
        except Exception as exc:
            # §10: a failed call yields a conservative observation, never a crash.
            log.error("text observation failed for %s: %s — falling back to stub", message_id, exc)
            self.stats["errors"] += 1
            self.stats["text_stub"] += 1
            return observe_text_stub(text)

        self.cache.put(message_id, key, obs.model_dump())
        return obs

    # ------------------------------------------------------------------
    def _observe_image(self, message_id: str, media_id: str, caption: str) -> ImageObservation | None:
        path = self.store.image_path(media_id)
        if path is None or not path.exists():
            log.warning("image %s missing for %s", media_id, message_id)
            return None

        if self.client is None:
            # The stub cannot see pixels. Emit an explicitly empty observation
            # rather than fabricating OCR text.
            self.stats["image_skipped"] += 1
            return ImageObservation(poster_genre="other", ocr_text="", caption_image_topic_match="unclear")

        from router.observe_image import build_image_request, observe_image_model

        # The request embeds the whole base64 image; key on the file bytes'
        # identity via the request payload minus the data blob for readability.
        req = build_image_request(path, caption)
        key = cache_key("image", {"media_id": media_id, "caption": caption,
                                  "system": req["system"], "size": path.stat().st_size})
        cached = self.cache.get(message_id, key)
        if cached is not None:
            return ImageObservation.model_validate(cached)

        try:
            obs = observe_image_model(self.client, path, caption)
            self.stats["image_model"] += 1
        except Exception as exc:
            log.error("image observation failed for %s: %s", message_id, exc)
            self.stats["errors"] += 1
            return ImageObservation(poster_genre="other", ocr_text="", caption_image_topic_match="unclear")

        self.cache.put(message_id, key, obs.model_dump())
        return obs

    # ------------------------------------------------------------------
    def observe(self, msg: Any) -> MessageObservation:
        message_id = str(msg["message_id"])
        text = msg.get("message_text")
        text = "" if text is None or pd.isna(text) else str(text)
        media_type = msg.get("media_type")
        media_type = None if media_type is None or pd.isna(media_type) else str(media_type)
        media_id = msg.get("media_id")
        media_id = None if media_id is None or pd.isna(media_id) else str(media_id)

        obs = MessageObservation(
            message_id=message_id,
            source="model" if self.client is not None else "stub",
        )

        # --- text channel ---
        obs.text = self._observe_text(message_id, text, "text")

        # --- image channel ---
        if media_type == "image" and media_id and self.with_media:
            obs.image = self._observe_image(message_id, media_id, text)
            if obs.image is None or (self.client is None):
                obs.degraded = True

        # --- audio channel: local, runs without an API key ---
        if media_type == "voice" and media_id:
            if not self.asr:
                obs.transcript = TextObservation(english_gist="")
                obs.degraded = True
            else:
                from router.observe_audio import transcribe

                path = self.store.voice_path(media_id)
                transcript, asr_conf = transcribe(media_id, path, use_cache=self.use_cache)
                obs.transcript_text = transcript
                obs.asr_confidence = asr_conf
                if not transcript:
                    self.stats["asr_failed"] += 1
                    obs.transcript = TextObservation(english_gist="")
                    obs.degraded = True
                else:
                    self.stats["asr"] += 1
                    # Same code path, same schema, same injection detection as
                    # typed text. A transcript is not more trustworthy.
                    obs.transcript = self._observe_text(message_id, transcript, "transcript")

        return obs


    # ------------------------------------------------------------------
    def prewarm(self, messages, workers: int = config.OBSERVE_WORKERS) -> None:
        """Observe every message in a small thread pool to fill the cache (§6).

        Observation is the only slow, network-bound stage; the decision pass is
        pure CPU. Running the pool here and letting the sequential pipeline read
        cached results keeps the pipeline itself simple and deterministic —
        ordering effects cannot leak into the decisions, because the decisions
        are made afterwards, in order.
        """
        if self.client is None and not self.asr:
            return

        rows = [m for _, m in messages.iterrows()]
        if not rows:
            return

        log.info("prewarming %d observations with %d workers", len(rows), workers)
        errors = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.observe, m): str(m["message_id"]) for m in rows}
            for i, fut in enumerate(as_completed(futures), 1):
                mid = futures[fut]
                try:
                    fut.result()
                except Exception as exc:  # pragma: no cover - defensive
                    errors += 1
                    log.error("prewarm failed for %s: %s", mid, exc)
                if i % 25 == 0:
                    log.info("  observed %d/%d", i, len(rows))
        log.info(
            "prewarm complete: %s (%d errors)",
            ", ".join(f"{k}={v}" for k, v in self.stats.items() if v),
            errors,
        )


def build_model_observer(store: ContextStore, use_cache: bool = True, with_media: bool = True):
    observer = Observer(store, use_cache=use_cache, with_media=with_media)
    return observer.observe


def build_observer_object(store: ContextStore, use_cache: bool = True, with_media: bool = True) -> Observer:
    return Observer(store, use_cache=use_cache, with_media=with_media)
