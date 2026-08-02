"""Every magic number in the system lives here (Master Prompt §10).

Nothing in this module imports anything that touches the network.
Paths are resolved from the repo root; no absolute paths are hardcoded.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
#
# The submitted code/ directory is zipped WITHOUT dataset/, so it will be
# unpacked next to whatever dataset the grader supplies. Nothing here may
# assume a fixed depth or a hardcoded absolute path: we walk upward from this
# file looking for a directory that actually contains dataset/messages.csv.
#
#   <repo_root>/            <- ROOT (found, not assumed)
#     dataset/
#     code/                 <- CODE_DIR
#       router/config.py    <- this file
#
# Overridable with ROUTER_DATASET=/path/to/dataset for an out-of-tree corpus.
# --------------------------------------------------------------------------
import os

CODE_DIR = Path(__file__).resolve().parents[1]


def _find_root(start: Path) -> Path:
    """Nearest ancestor containing dataset/messages.csv; else code/'s parent."""
    for candidate in (start, *start.parents):
        if (candidate / "dataset" / "messages.csv").exists():
            return candidate
    # Fall back to the conventional layout rather than raising at import time,
    # so `--help` and unit tests still work without a dataset present.
    return CODE_DIR.parent


_env_dataset = os.environ.get("ROUTER_DATASET")
if _env_dataset:
    DATASET = Path(_env_dataset).expanduser().resolve()
    ROOT = DATASET.parent
else:
    ROOT = _find_root(CODE_DIR)
    DATASET = ROOT / "dataset"

MEDIA_IMAGES = DATASET / "media" / "images"
MEDIA_AUDIO = DATASET / "media" / "audio"

ARTIFACTS = ROOT / "artifacts"
OBSERVATIONS_DIR = ARTIFACTS / "observations"
TRANSCRIPTS_DIR = ARTIFACTS / "transcripts"
TRACE_PATH = ARTIFACTS / "trace.jsonl"

EVALS = CODE_DIR / "evals"
OUTPUT_CSV = DATASET / "output.csv"

# --------------------------------------------------------------------------
# Model configuration (§5.2)
# --------------------------------------------------------------------------
MODEL_ID = "claude-opus-5"
MAX_TOKENS = 4000
THINKING = {"type": "adaptive"}
OUTPUT_CONFIG = {"effort": "medium"}
MAX_RETRIES = 4
OBSERVE_WORKERS = 5

# Bump when a prompt template changes; participates in the cache key so that
# edited prompts invalidate stale observations automatically.
PROMPT_VERSION = "v1"

# ASR (§5.2)
ASR_MODEL_SIZE = "small"
ASR_BEAM_SIZE = 5
ASR_LANGUAGE = None  # auto-detect: Hinglish and English both appear

# --------------------------------------------------------------------------
# Vocabularies (§0)
# --------------------------------------------------------------------------
ACTIONS = ("notify", "digest", "mute")
MESSAGE_TYPES = (
    "personal",
    "urgent",
    "event",
    "payment",
    "business_update",
    "promotion",
    "greeting",
    "forward",
    "spam",
    "scam",
    "unknown",
)

# --------------------------------------------------------------------------
# Confidence bands (§2.4) — verified against sample_messages.csv:
#   notify min .85 max .91 mean .874
#   mute   min .81 max .87 mean .836
#   digest min .78 max .84 mean .816
# Never emit 0.95 or 1.0.
# --------------------------------------------------------------------------
# These are the OBSERVED bands in sample_messages.csv, kept as a reference for
# the eval harness and for output validation. They are no longer used to clamp:
# decide.TIER_CONFIDENCE emits one constant per action, which sits inside its
# band by construction.
CONFIDENCE_BANDS = {
    "notify": (0.85, 0.91),
    "mute": (0.81, 0.87),
    "digest": (0.78, 0.84),
}
CONFIDENCE_DECIMALS = 2

# --------------------------------------------------------------------------
# Sender trust thresholds (§5.3)
# --------------------------------------------------------------------------
TRUST_MIN_N = 3
TRUST_OPEN_RATE = 0.85
UNTRUSTED_REPORT_RATE = 0.30
LOW_VALUE_MEAN_FORWARD = 5.0
LOW_VALUE_DISMISS_RATE = 0.85
# Shrink small-n rates toward the global mean: (k*rate + m*prior) / (k + m).
# m=2 is enough to stop u_053 (n=3) and u_044 (n=2) from reading as extremes.
TRUST_SHRINKAGE_M = 2.0

# --------------------------------------------------------------------------
# Business legitimacy thresholds (§5.3)
# --------------------------------------------------------------------------
IMPERSONATION_DOMAIN_AGE_DAYS = 60
IMPERSONATION_ACCOUNT_AGE_DAYS = 90
IMPERSONATION_MIN_REPORTS = 15
SMALL_LEGIT_MIN_ACCOUNT_AGE_DAYS = 180
SMALL_LEGIT_MAX_REPORTS = 2

# --------------------------------------------------------------------------
# Repetition / opt-out thresholds (§5.3, §5.5)
# --------------------------------------------------------------------------
DUP_FUZZ_THRESHOLD = 88  # rapidfuzz token_set_ratio
REPEAT_MIN_COUNT = 2
REPEAT_MIN_DISMISS_RATE = 0.60
OPTOUT_MIN_DISMISSED_30D = 5
OPTOUT_MAX_OPENED_30D = 2
CHAIN_FORWARD_COUNT = 5

# Recency window for "the user still expects this transaction" (§5.5 R_BIZ_EXPECTED)
EXPECTED_TRANSACTION_MAX_DAYS = 30

# --------------------------------------------------------------------------
# Retrieval (§5.4)
# --------------------------------------------------------------------------
RETRIEVAL_WEIGHTS = {
    "tfidf": 0.45,
    "fuzz": 0.25,
    "same_axis": 0.15,
    "same_risk": 0.10,
    "recency": 0.05,
}
TFIDF_ANALYZER = "char_wb"
TFIDF_NGRAM_RANGE = (3, 5)
# OVERFITTING REVIEW: these were 0.30 / 0.28, two separate cutoffs tuned to
# reproduce the sample's exact 28-of-30 citation rate and 3-of-30 two-ID rate.
# Replaced by ONE widened cutoff: cite when there is any reasonable lexical
# match, otherwise `none`. A looser threshold cites more often and more wrongly,
# but it is not fitted to a particular corpus's citation frequency.
EVIDENCE_MIN_SCORE = 0.25
EVIDENCE_NONE = "none"

# --------------------------------------------------------------------------
# Post-decision modifiers (§5.5)
# --------------------------------------------------------------------------
# MODIFIER_CONF_PENALTY removed: confidence now follows the final action
# (see decide.TIER_CONFIDENCE), so a downgrade already changes the value.
LOAD_TOP_DECILE = 0.90

# --------------------------------------------------------------------------
# Validation (§5.7)
# --------------------------------------------------------------------------
REASON_MAX_CHARS = 160

# OVERFITTING REVIEW: EXPECTED_MESSAGE_COUNT = 110 and R_DEFAULT_BUDGET = 5 were
# both calibrated to this corpus's size. Removed. Row-count validation now
# compares output against len(messages), which is data-driven, and the
# R_DEFAULT check is a proportional sanity bound rather than an absolute count.
R_DEFAULT_MAX_FRACTION = 0.25
