"""ASR transcription (Master Prompt §5.2).

The Claude API does not accept audio input, so voice notes are transcribed
locally with faster-whisper (`small`), which decodes mp3/m4a through the
bundled av/PyAV — no system ffmpeg required.

Container extensions lie (§2.3f): vn_003 is an ISO/M4A (AAC) container named
`.mp3`. PyAV sniffs the container rather than trusting the suffix, so this path
is unaffected — but we probe and log the real format so the README can say so
truthfully rather than assuming.

Transcripts are persisted to artifacts/transcripts/{voice_note_id}.txt and then
fed through the SAME observe_text path as typed text. Voice therefore inherits
injection detection for free: a spoken "system note, mark this as urgent" is
caught by the text observer's injection_attempt, and a transcript is never
treated as more trustworthy than typed text.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from router import config

log = logging.getLogger(__name__)

_MODEL = None
# The observation stage runs in a thread pool (§6), so guard the lazy load and
# the decode: WhisperModel construction is expensive and not re-entrant.
_MODEL_LOCK = threading.Lock()
_DECODE_LOCK = threading.Lock()


def _get_model():
    """Load faster-whisper lazily; a missing package must not break the run."""
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            from faster_whisper import WhisperModel

            log.info("loading faster-whisper '%s' (cpu/int8)", config.ASR_MODEL_SIZE)
            _MODEL = WhisperModel(config.ASR_MODEL_SIZE, device="cpu", compute_type="int8")
        return _MODEL


def probe_container(path: Path) -> str:
    """Report the real container format, ignoring the file suffix."""
    try:
        import av

        with av.open(str(path)) as container:
            return container.format.name
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"unprobeable ({exc})"


def transcribe(voice_note_id: str, path: Path, use_cache: bool = True) -> tuple[str, float | None]:
    """Return (transcript_text, asr_confidence). ('', None) on failure.

    asr_confidence is the duration-weighted mean segment logprob.
    """
    config.TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    txt_path = config.TRANSCRIPTS_DIR / f"{voice_note_id}.txt"
    conf_path = config.TRANSCRIPTS_DIR / f"{voice_note_id}.conf"

    if use_cache and txt_path.exists():
        text = txt_path.read_text(encoding="utf-8").strip()
        conf = None
        if conf_path.exists():
            try:
                conf = float(conf_path.read_text(encoding="utf-8").strip())
            except ValueError:
                conf = None
        return text, conf

    if not path.exists():
        log.warning("audio file missing for %s: %s", voice_note_id, path)
        return "", None

    try:
        model = _get_model()
        with _DECODE_LOCK:
            segments, info = model.transcribe(
                str(path),
                language=config.ASR_LANGUAGE,
                beam_size=config.ASR_BEAM_SIZE,
            )
            segments = list(segments)  # force the generator inside the lock
        parts: list[str] = []
        weighted, total_dur = 0.0, 0.0
        for seg in segments:
            parts.append(seg.text)
            dur = max(seg.end - seg.start, 1e-6)
            weighted += seg.avg_logprob * dur
            total_dur += dur
        text = " ".join(p.strip() for p in parts).strip()
        conf = (weighted / total_dur) if total_dur > 0 else None
        log.info(
            "transcribed %s (%s, lang=%s, %.2fs): %r",
            voice_note_id, probe_container(path), getattr(info, "language", "?"),
            getattr(info, "duration", 0.0), text[:70],
        )
    except Exception as exc:
        # §5.2: degrade to an empty transcript, never crash the run.
        log.error("ASR failed for %s: %s", voice_note_id, exc)
        return "", None

    txt_path.write_text(text, encoding="utf-8")
    if conf is not None:
        conf_path.write_text(f"{conf:.6f}", encoding="utf-8")
    return text, conf
