"""Stage A — load, join, assert (Master Prompt §5.1).

Builds one ContextStore exposing typed lookups. All CSVs are read with pandas
because message_text contains embedded newlines (§2.1: `wc -l` lies).

Assertions here are the tripwire for a dataset that does not look like the one
this system was designed against. They fail loudly rather than silently
producing 110 wrong rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from router import config

log = logging.getLogger(__name__)


def _read(name: str) -> pd.DataFrame:
    path = config.DATASET / name
    if not path.exists():
        raise FileNotFoundError(f"Required dataset file missing: {path}")
    return pd.read_csv(path)


@dataclass
class ContextStore:
    """Every table plus the precomputed aggregates the feature layer needs."""

    messages: pd.DataFrame
    sample_messages: pd.DataFrame
    message_history: pd.DataFrame
    message_events: pd.DataFrame
    users: pd.DataFrame
    groups: pd.DataFrame
    group_members: pd.DataFrame
    business_accounts: pd.DataFrame
    user_business_history: pd.DataFrame
    daily_notification_summary: pd.DataFrame
    images: pd.DataFrame
    voice_notes: pd.DataFrame

    # Derived / precomputed
    history_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    sender_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    global_rates: dict[str, float] = field(default_factory=dict)
    user_load: dict[str, dict[str, float]] = field(default_factory=dict)

    # Fast lookup indexes
    _users_by_id: dict[str, Any] = field(default_factory=dict)
    _groups_by_id: dict[str, Any] = field(default_factory=dict)
    _business_by_id: dict[str, Any] = field(default_factory=dict)
    _member_by_key: dict[tuple, Any] = field(default_factory=dict)
    _ubh_by_key: dict[tuple, Any] = field(default_factory=dict)
    _history_by_user: dict[str, pd.DataFrame] = field(default_factory=dict)
    _image_path: dict[str, Path] = field(default_factory=dict)
    _voice_path: dict[str, Path] = field(default_factory=dict)

    # ---------------- typed lookups ----------------

    def user(self, user_id: str) -> dict | None:
        return self._users_by_id.get(user_id)

    def group(self, group_id: str | None) -> dict | None:
        if group_id is None or pd.isna(group_id):
            return None
        return self._groups_by_id.get(group_id)

    def business(self, business_id: str | None) -> dict | None:
        if business_id is None or pd.isna(business_id):
            return None
        return self._business_by_id.get(business_id)

    def membership(self, group_id: str | None, user_id: str) -> dict | None:
        if group_id is None or pd.isna(group_id):
            return None
        return self._member_by_key.get((group_id, user_id))

    def user_business(self, user_id: str, business_id: str | None) -> dict | None:
        if business_id is None or pd.isna(business_id):
            return None
        return self._ubh_by_key.get((user_id, business_id))

    def history_for_user(self, user_id: str) -> pd.DataFrame:
        return self._history_by_user.get(user_id, self.message_history.iloc[0:0])

    def image_path(self, media_id: str) -> Path | None:
        return self._image_path.get(media_id)

    def voice_path(self, media_id: str) -> Path | None:
        return self._voice_path.get(media_id)


def _compute_sender_stats(hist_events: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Raw per-sender reaction aggregates. Shrinkage is applied in features.py."""
    with_sender = hist_events[hist_events["sender_user_id"].notna()]
    grouped = with_sender.groupby("sender_user_id")
    stats: dict[str, dict[str, float]] = {}
    for sender, g in grouped:
        stats[str(sender)] = {
            "n": float(len(g)),
            "open_rate": float(g["message_opened"].mean()),
            "reply_rate": float(g["message_replied"].mean()),
            "dismiss_rate": float(g["notification_dismissed"].mean()),
            "mute_rate": float(g["muted_after_message"].mean()),
            "report_rate": float(g["message_reported"].mean()),
            "mean_forwarded_count": float(g["forwarded_count"].mean()),
        }
    return stats


def _compute_global_rates(hist_events: pd.DataFrame) -> dict[str, float]:
    """Priors that small-n senders are shrunk toward (§5.3)."""
    return {
        "open_rate": float(hist_events["message_opened"].mean()),
        "reply_rate": float(hist_events["message_replied"].mean()),
        "dismiss_rate": float(hist_events["notification_dismissed"].mean()),
        "mute_rate": float(hist_events["muted_after_message"].mean()),
        "report_rate": float(hist_events["message_reported"].mean()),
    }


def _compute_user_load(daily: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per-user 14-day notification load (§5.3 timing/load)."""
    out: dict[str, dict[str, float]] = {}
    for user_id, g in daily.groupby("user_id"):
        sent = float(g["notifications_sent"].mean())
        dismissed = float(g["notifications_dismissed"].mean())
        out[str(user_id)] = {
            "notifications_sent_mean_14d": sent,
            "notifications_dismissed_mean_14d": dismissed,
            "dismiss_rate_14d": (dismissed / sent) if sent > 0 else 0.0,
        }
    return out


def load_context(strict: bool = True) -> ContextStore:
    """Load every table, run §5.1 assertions, precompute aggregates."""
    messages = _read("messages.csv")
    sample_messages = _read("sample_messages.csv")
    message_history = _read("message_history.csv")
    message_events = _read("message_events.csv")
    users = _read("users.csv")
    groups = _read("groups.csv")
    group_members = _read("group_members.csv")
    business_accounts = _read("business_accounts.csv")
    user_business_history = _read("user_business_history.csv")
    daily = _read("daily_notification_summary.csv")
    images = _read("images.csv")
    voice_notes = _read("voice_notes.csv")

    # ---- §5.1 assertion: messages.message_id unique, 110 rows ----
    assert messages["message_id"].is_unique, "messages.csv has duplicate message_id"
    if len(messages) != config.EXPECTED_MESSAGE_COUNT:
        log.warning(
            "messages.csv has %d rows, expected %d",
            len(messages),
            config.EXPECTED_MESSAGE_COUNT,
        )

    # ---- parse datetimes ----
    for df in (messages, sample_messages, message_history):
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    if "last_activity_at" in user_business_history:
        user_business_history["last_activity_at"] = pd.to_datetime(
            user_business_history["last_activity_at"], errors="coerce"
        )

    # ---- §5.1 assertion: history ⋈ events is 1:1 and complete ----
    joined = message_history.merge(
        message_events,
        on=["message_id", "user_id"],
        how="outer",
        indicator=True,
        suffixes=("", "_ev"),
    )
    unmatched = joined[joined["_merge"] != "both"]
    if len(unmatched):
        raise AssertionError(
            f"message_history ⋈ message_events is not 1:1: "
            f"{len(unmatched)} unmatched rows"
        )
    assert len(joined) == len(message_history), (
        f"history⋈events produced {len(joined)} rows from "
        f"{len(message_history)} history rows — join is not 1:1"
    )
    hist_events = joined.drop(columns=["_merge"])

    # ---- §5.1 assertion: every user_id ∈ users ----
    known_users = set(users["user_id"])
    missing_users = set(messages["user_id"]) - known_users
    if missing_users:
        raise AssertionError(f"messages.csv references unknown users: {missing_users}")

    # ---- §5.1 assertion: every (group_id, user_id) ∈ group_members ----
    member_keys = set(zip(group_members["group_id"], group_members["user_id"]))
    grp = messages[messages["group_id"].notna()]
    missing_members = {
        (g, u) for g, u in zip(grp["group_id"], grp["user_id"])
    } - member_keys
    if missing_members:
        raise AssertionError(
            f"group messages whose recipient is not in group_members: {missing_members}"
        )

    # ---- §5.1 assertion: every media_id resolves to a file on disk ----
    image_path: dict[str, Path] = {}
    for _, r in images.iterrows():
        image_path[str(r["image_id"])] = config.DATASET / str(r["file_path"])
    voice_path: dict[str, Path] = {}
    for _, r in voice_notes.iterrows():
        voice_path[str(r["voice_note_id"])] = config.DATASET / str(r["file_path"])

    unresolved: list[str] = []
    for _, r in messages[messages["media_id"].notna()].iterrows():
        mid = str(r["media_id"])
        table = image_path if r["media_type"] == "image" else voice_path
        p = table.get(mid)
        if p is None or not p.exists():
            unresolved.append(f"{r['message_id']}:{mid}")
    if unresolved:
        msg = f"media_ids that do not resolve to a file: {unresolved}"
        if strict:
            raise AssertionError(msg)
        log.warning(msg)

    # ---- §5.1: log (don't crash on) missing (user, business) pairs — 9 expected ----
    ubh_keys = set(
        zip(user_business_history["user_id"], user_business_history["business_id"])
    )
    biz_msgs = messages[messages["business_id"].notna()]
    pairs = {(u, b) for u, b in zip(biz_msgs["user_id"], biz_msgs["business_id"])}
    cold_pairs = pairs - ubh_keys
    log.info(
        "cold (user,business) pairs with no user_business_history row: %d of %d",
        len(cold_pairs),
        len(pairs),
    )

    store = ContextStore(
        messages=messages,
        sample_messages=sample_messages,
        message_history=message_history,
        message_events=message_events,
        users=users,
        groups=groups,
        group_members=group_members,
        business_accounts=business_accounts,
        user_business_history=user_business_history,
        daily_notification_summary=daily,
        images=images,
        voice_notes=voice_notes,
        history_events=hist_events,
    )

    # ---- precompute aggregates once ----
    store.sender_stats = _compute_sender_stats(hist_events)
    store.global_rates = _compute_global_rates(hist_events)
    store.user_load = _compute_user_load(daily)

    store._users_by_id = {str(r["user_id"]): r.to_dict() for _, r in users.iterrows()}
    store._groups_by_id = {str(r["group_id"]): r.to_dict() for _, r in groups.iterrows()}
    store._business_by_id = {
        str(r["business_id"]): r.to_dict() for _, r in business_accounts.iterrows()
    }
    store._member_by_key = {
        (str(r["group_id"]), str(r["user_id"])): r.to_dict()
        for _, r in group_members.iterrows()
    }
    store._ubh_by_key = {
        (str(r["user_id"]), str(r["business_id"])): r.to_dict()
        for _, r in user_business_history.iterrows()
    }
    store._history_by_user = {
        str(uid): g.copy() for uid, g in message_history.groupby("user_id")
    }
    store._image_path = image_path
    store._voice_path = voice_path

    return store
