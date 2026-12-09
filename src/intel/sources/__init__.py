"""Built-in source lanes: RSS/Atom, Hacker News, GitHub, Telegram channels, YouTube.

Each lane is built on the standard library and is a ``SourceAdapter`` that yields ``IntelItem``s
whose ``source`` and ``source_kind`` are the lane name.

    config = load_config()                      # configs/sources.json, else the example
    results = collect(store, config, since_hours=24)
    # {"rss": {"new": 4, "updated": 9, "seen": 13, "feed_errors": []},
    #  "github": {"error": "..."}, ...}       enabled lanes only
    # A lane with operator-facing remarks for the run log adds "notes": [str, ...].
"""

from __future__ import annotations

import copy
import json
import logging
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from ..schema import utcnow
from ..store import ItemStore
from .common import LaneAdapter, canonical_url
from .github import GitHubAdapter
from .hackernews import HackerNewsAdapter
from .http import Fetch, HttpClient, HttpSettings, ValidatorStore, guarded_fetch
from .rss import RSSAdapter
from .telegram import TelegramAdapter
from .youtube import YouTubeAdapter, channel_ref, playlist_id

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs" / "sources.json"
EXAMPLE_CONFIG_PATH = ROOT / "configs" / "sources.example.json"
STATE_FILE_NAME = "sources-http.json"

LANES: dict[str, type[LaneAdapter]] = {
    "rss": RSSAdapter,
    "hackernews": HackerNewsAdapter,
    "github": GitHubAdapter,
    "telegram": TelegramAdapter,
    "youtube": YouTubeAdapter,
}

DEFAULTS: dict[str, dict[str, Any]] = {
    "http": {
        "user_agent": HttpSettings.user_agent,
        "timeout_seconds": HttpSettings.timeout_seconds,
        "max_bytes": HttpSettings.max_bytes,
        "retries": HttpSettings.retries,
        "backoff_seconds": HttpSettings.backoff_seconds,
        "max_retry_wait_seconds": HttpSettings.max_retry_wait_seconds,
    },
    "rss": {"enabled": True, "feeds": []},
    "hackernews": {"enabled": True, "min_score": 150, "max_items": 30, "top_comments": 3},
    "github": {"enabled": True, "repos": []},
    "telegram": {"enabled": False, "channels": []},
    "youtube": {
        "enabled": False,
        "channels": [],
        "playlists": [],
        "include_shorts": False,
        "max_new_saves_per_run": 25,
        "max_transcripts_per_run": 10,
        "transcript_pause_seconds": 5.0,
        "transcript_max_attempts": 3,
        "pending_days": 3,
        "text_max_chars": 40_000,
        "sub_langs": "en.*",
        "ytdlp_timeout_seconds": 120.0,
    },
}
_REQUIRED = (
    ("rss", "feeds", "url"),
    ("github", "repos", "repo"),
    ("telegram", "channels", "channel"),
    ("youtube", "channels", "channel"),
    ("youtube", "playlists", "playlist"),
)
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_CHANNEL_RE = re.compile(r"^[A-Za-z0-9_]{4,64}$")
_NUMERIC_BOUNDS = {
    "http": {
        "timeout_seconds": (0.001, 300.0),
        "max_bytes": (1, 100_000_000),
        "retries": (0, 10),
        "backoff_seconds": (0.0, 300.0),
        "max_retry_wait_seconds": (0.0, 300.0),
    },
    "hackernews": {"min_score": (0, 2_147_483_647), "max_items": (1, 1000), "top_comments": (0, 100)},
    "youtube": {
        "max_new_saves_per_run": (1, 1000),
        "max_transcripts_per_run": (0, 1000),
        "transcript_pause_seconds": (0.0, 600.0),
        "transcript_max_attempts": (1, 100),
        "pending_days": (0.0, 365.0),
        "text_max_chars": (1000, 1_000_000),
        "ytdlp_timeout_seconds": (1.0, 3600.0),
    },
}


class SourcesConfigError(ValueError):
    pass


def _validate_number(key: str, value: Any, minimum: int | float, maximum: int | float) -> None:
    integer = type(minimum) is int
    types = (int,) if integer else (int, float)
    if type(value) not in types or not minimum <= value <= maximum:
        kind = "integer" if integer else "number"
        raise SourcesConfigError(f"{key} must be a {kind} between {minimum} and {maximum}")


def normalize_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Merge defaults and validate. Keys starting with ``_`` are comments. Unknown keys raise,
    so a typo cannot silently switch a lane to its defaults."""
    if not isinstance(raw, dict):
        raise SourcesConfigError("sources config must be a JSON object")
    unknown = [k for k in raw if not k.startswith("_") and k not in DEFAULTS]
    if unknown:
        raise SourcesConfigError(f"unknown sources config key(s): {', '.join(sorted(unknown))}")
    config: dict[str, Any] = {}
    for section, defaults in DEFAULTS.items():
        given = raw.get(section, {})
        if not isinstance(given, dict):
            raise SourcesConfigError(f"'{section}' must be an object")
        bad = [k for k in given if not k.startswith("_") and k not in defaults]
        if bad:
            raise SourcesConfigError(f"unknown key(s) in '{section}': {', '.join(sorted(bad))}")
        config[section] = {**copy.deepcopy(defaults),
                           **{k: v for k, v in given.items() if not k.startswith("_")}}
    if not isinstance(config["http"]["user_agent"], str) or not config["http"]["user_agent"].strip():
        raise SourcesConfigError("http.user_agent must be a non-empty string")
    for section, bounds in _NUMERIC_BOUNDS.items():
        for key, (minimum, maximum) in bounds.items():
            _validate_number(f"{section}.{key}", config[section][key], minimum, maximum)
    for section, list_key, field in _REQUIRED:
        entries = config[section][list_key]
        if not isinstance(entries, list) or not all(
            isinstance(e, dict) and isinstance(e.get(field), str) and e[field] for e in entries
        ):
            raise SourcesConfigError(f"every '{section}.{list_key}' entry needs a '{field}' string")
    for entry in config["rss"]["feeds"]:
        if urlsplit(entry["url"].strip()).scheme.lower() not in ("http", "https"):
            raise SourcesConfigError(f"rss feed url must start with http:// or https://, got {entry['url']!r}")
    for entry in config["github"]["repos"]:
        if not _REPO_RE.match(entry["repo"]):
            raise SourcesConfigError(f"github repo must be owner/name, got {entry['repo']!r}")
    for entry in config["telegram"]["channels"]:
        if not _CHANNEL_RE.match(entry["channel"]):
            raise SourcesConfigError(f"telegram channel must be a public username, got {entry['channel']!r}")
        _validate_number("telegram.channels[].max_items", entry.get("max_items", 20), 1, 1000)
    youtube = config["youtube"]
    try:
        for entry in youtube["channels"]:
            channel_ref(entry["channel"])
        for entry in youtube["playlists"]:
            playlist_id(entry["playlist"])
    except ValueError as exc:
        raise SourcesConfigError(f"youtube: {exc}") from None
    if not isinstance(youtube["sub_langs"], str) or not youtube["sub_langs"].strip():
        raise SourcesConfigError("youtube.sub_langs must be a non-empty string such as 'en.*'")
    if not isinstance(youtube["include_shorts"], bool):
        raise SourcesConfigError("youtube.include_shorts must be true or false")
    return config


def load_config(path: Optional[Path] = None) -> dict[str, Any]:
    """Read ``path``, else ``configs/sources.json``, else the committed example."""
    if path is None:
        path = CONFIG_PATH if CONFIG_PATH.exists() else EXAMPLE_CONFIG_PATH
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SourcesConfigError(f"{path}: invalid JSON: {exc}") from exc
    return normalize_config(raw)


def enabled_lanes(config: dict[str, Any]) -> set[str]:
    return {lane for lane in LANES if config[lane]["enabled"]}


def default_state_path(store: ItemStore) -> Optional[Path]:
    """Validators live next to the item database; an in-memory store keeps none."""
    if str(store.db_path) == ":memory:":
        return None
    return store.db_path.parent / STATE_FILE_NAME


def collect(
    store: ItemStore,
    config: dict[str, Any],
    *,
    since_hours: float,
    fetch: Fetch = guarded_fetch,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = utcnow,
    state_path: Optional[Path] = None,
) -> dict[str, dict[str, Any]]:
    """Run every enabled lane into ``store``. One lane failing never stops the others.

    Returns lane -> ``{"new", "updated", "seen", "feed_errors"}`` (``feed_errors`` lists units
    that failed while others in the lane worked) or ``{"error": str}`` when the whole lane failed.
    Conditional-GET validators are saved per lane only after its items are stored.
    """
    config = normalize_config(config)
    validators = ValidatorStore(state_path if state_path is not None else default_state_path(store))
    started = now()
    since = started - timedelta(hours=since_hours)
    client = HttpClient(
        HttpSettings(**config["http"]),
        fetch=fetch, sleep=sleep, now=now, validators=validators, since=since,
    )
    results: dict[str, dict[str, Any]] = {}
    for lane, adapter_cls in LANES.items():
        if not config[lane]["enabled"]:
            continue
        adapter = adapter_cls(store, config[lane], client, since=since, now=started)
        try:
            new, updated = adapter.collect()
        except Exception as exc:  # noqa: BLE001 - recorded on the run by SourceAdapter.collect
            validators.discard()
            results[lane] = {"error": str(exc)[:300]}
            continue
        validators.commit()
        results[lane] = {"new": new, "updated": updated, "seen": adapter.seen,
                         "feed_errors": adapter.errors}
        if getattr(adapter, "notes", None):
            results[lane]["notes"] = adapter.notes
    return results


__all__ = [
    "LANES", "SourcesConfigError", "canonical_url", "collect", "enabled_lanes",
    "load_config", "normalize_config",
]
