"""Stage D — evidence retrieval (Master Prompt §5.4).

The search space is tiny (median 10, max 32 history rows per user), so this is
exact scoring over the user's own history. No vector DB.

Hard constraint from §2.4, enforced here and re-checked in validate.py:
evidence must come from THAT USER'S OWN history. All 31 IDs cited by the
sample set satisfy this.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

from router import config
from router.decide import Evidence
from router.loaders import ContextStore
from router.schemas import MessageObservation


class EvidenceRetriever:
    """TF-IDF + fuzzy + axis/risk/recency scoring over one user's history."""

    def __init__(self, store: ContextStore):
        self.store = store
        hist = store.message_history
        corpus = hist["message_text"].fillna("").astype(str).tolist()
        # Fitted once on the WHOLE history corpus so char n-grams generalize
        # across Hinglish/French as well as English (§5.4).
        self.vectorizer = TfidfVectorizer(
            analyzer=config.TFIDF_ANALYZER,
            ngram_range=config.TFIDF_NGRAM_RANGE,
            min_df=1,
        )
        self.matrix = self.vectorizer.fit_transform(corpus)
        self.row_of = {str(mid): i for i, mid in enumerate(hist["message_id"])}
        self.hist = hist
        span = hist["created_at"]
        self.t_min = span.min()
        self.t_max = span.max()

    # ------------------------------------------------------------------
    def _recency(self, ts) -> float:
        if pd.isna(ts) or self.t_max == self.t_min:
            return 0.5
        return float((ts - self.t_min) / (self.t_max - self.t_min))

    @staticmethod
    def _risk_signature(text: str) -> set[str]:
        """Cheap lexical risk fingerprint, used only for the same_risk bonus."""
        low = (text or "").lower()
        sig = set()
        if any(k in low for k in ("otp", "verification code", "6 digit", "one time password")):
            sig.add("otp")
        if any(k in low for k in ("http", ".in", ".com", "link", "click")):
            sig.add("link")
        if any(k in low for k in ("pay", "fee", "upi", "qr", "wallet", "refund")):
            sig.add("payment")
        if any(k in low for k in ("forward", "fwd", "share with", "blessing", "good morning")):
            sig.add("forward")
        if any(k in low for k in ("blocked", "suspend", "expire", "deactivat")):
            sig.add("threat")
        return sig

    # ------------------------------------------------------------------
    def retrieve(
        self,
        msg: pd.Series,
        obs: MessageObservation,
        query_text: str,
        decision_hint: str | None = None,
    ) -> Evidence:
        """Score the user's history and return the selected evidence IDs."""
        user_id = str(msg["user_id"])
        cands = self.store.history_for_user(user_id)
        if cands.empty:
            return Evidence(ids=[], scores=[])

        query_text = (query_text or "").strip()
        if not query_text:
            # A voice note whose ASR failed. Fall back to axis-only scoring
            # rather than citing nothing at all.
            query_text = ""

        idx = [self.row_of[str(m)] for m in cands["message_id"] if str(m) in self.row_of]
        if not idx:
            return Evidence(ids=[], scores=[])

        # --- TF-IDF cosine ---
        if query_text:
            qv = self.vectorizer.transform([query_text])
            sub = self.matrix[idx]
            cos = (sub @ qv.T).toarray().ravel()
            denom = (np.sqrt(sub.multiply(sub).sum(axis=1)).A.ravel() * np.sqrt((qv.multiply(qv)).sum()))
            with np.errstate(divide="ignore", invalid="ignore"):
                cos = np.where(denom > 0, cos / np.maximum(denom, 1e-12), 0.0)
        else:
            cos = np.zeros(len(idx))

        q_sig = self._risk_signature(query_text)
        w = config.RETRIEVAL_WEIGHTS

        g_id = msg.get("group_id")
        b_id = msg.get("business_id")
        s_id = msg.get("sender_user_id")

        scored: list[tuple[float, str]] = []
        for pos, (_, cand) in enumerate(cands.iterrows()):
            cand_text = "" if pd.isna(cand.get("message_text")) else str(cand["message_text"])

            fz = fuzz.token_set_ratio(query_text, cand_text) / 100.0 if query_text else 0.0

            same_axis = 0.0
            if s_id is not None and not pd.isna(s_id) and str(cand.get("sender_user_id")) == str(s_id):
                same_axis = 1.0
            elif g_id is not None and not pd.isna(g_id) and str(cand.get("group_id")) == str(g_id):
                same_axis = 1.0
            elif b_id is not None and not pd.isna(b_id) and str(cand.get("business_id")) == str(b_id):
                same_axis = 1.0

            c_sig = self._risk_signature(cand_text)
            same_risk = 1.0 if (q_sig and c_sig and (q_sig & c_sig)) else 0.0

            rec = self._recency(cand.get("created_at"))

            score = (
                w["tfidf"] * float(cos[pos] if pos < len(cos) else 0.0)
                + w["fuzz"] * fz
                + w["same_axis"] * same_axis
                + w["same_risk"] * same_risk
                + w["recency"] * rec
            )
            scored.append((score, str(cand["message_id"])))

        scored.sort(key=lambda t: (-t[0], t[1]))  # deterministic tie-break by ID
        top = scored[: max(3, 1)]
        top1_score, top1_id = top[0]
        top2_score, top2_id = top[1] if len(top) > 1 else (0.0, None)

        # --- selection policy (§5.4) ---
        if top1_score < config.EVIDENCE_TOP1_THRESHOLD:
            return Evidence(ids=[], scores=[s for s, _ in top])

        ids = [top1_id]
        # Two IDs for a pattern-mute, matching sample_msg_013/014/015.
        if (
            decision_hint == "pattern_mute"
            and top2_id is not None
            and top2_score >= config.EVIDENCE_TOP2_THRESHOLD
        ):
            ids.append(top2_id)

        return Evidence(ids=ids, scores=[s for s, _ in top])
