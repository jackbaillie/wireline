"""YouTube lane: followed channels and saved playlists, with transcripts.

Channels are polled through YouTube's public channel feed (no API key). A handle or channel URL
is resolved to its ``UC…`` channel id once and cached. Playlists are listed with yt-dlp when it
is installed (the whole playlist), else through the playlist feed, which shows only the first 15
videos. Videos from a followed channel are ``source_kind="youtube"``; videos in a playlist are
deliberate saves, ``source_kind="youtube_save"``, and get the same treatment as other saves.

A newly listed video waits in a queue until its transcript is fetched (yt-dlp captions, at most
``max_transcripts_per_run`` per run, paced), so it is scored and briefed with the transcript in
hand. A video with no captions, or whose fetch keeps failing, goes in with its title and
description. Rate limiting (HTTP 429) stops fetching for the run; the queue waits for the next
run. Without yt-dlp, videos go in at once and are updated if a transcript lands within
``pending_days``.

State lives next to the item database, in ``youtube/``: ``channels.json`` (resolved ids),
``queue.json`` (waiting videos) and ``transcripts/<video_id>.json`` (full transcripts).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlsplit

from ..schema import IntelItem, make_item_id
from .common import LaneAdapter, Unit, make_item, parse_date
from .ytdlp import INSTALL_HINT, VIDEO_ID_RE, WATCH_URL, RateLimited, Transcript, YtDlp

logger = logging.getLogger(__name__)

FEED_URL = "https://www.youtube.com/feeds/videos.xml?{key}={value}"
SAVE_KIND = "youtube_save"
STATE_DIR_NAME = "youtube"
COOKIES_ENV = "YOUTUBE_COOKIES_FILE"
FEED_LIMIT = 15
_FEED_ACCEPT = "application/atom+xml, application/xml;q=0.9, */*;q=0.5"
# Skips the EU cookie-consent interstitial, which has no channel id in it.
_PAGE_HEADERS = {"Cookie": "SOCS=CAI", "Accept-Language": "en"}

_NS = {
    "a": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
    "media": "http://search.yahoo.com/mrss/",
}
_CHANNEL_ID_RE = re.compile(r"^UC[A-Za-z0-9_-]{22}$")
_HANDLE_RE = re.compile(r"^@[\w.-]{3,100}$")
_PLAYLIST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{12,64}$")
_PAGE_ID_RES = (
    re.compile(r'<link rel="canonical" href="https://www\.youtube\.com/channel/(UC[A-Za-z0-9_-]{22})"'),
    re.compile(r'"externalId":"(UC[A-Za-z0-9_-]{22})"'),
    re.compile(r'<meta itemprop="(?:channelId|identifier)" content="(UC[A-Za-z0-9_-]{22})"'),
)


def channel_ref(value: str) -> tuple[str, str]:
    """A configured channel -> ``("id", "UC…")`` or ``("page", url)`` for a handle or a
    /c/ or /user/ URL that still has to be resolved. Raises ValueError otherwise."""
    v = value.strip()
    if _CHANNEL_ID_RE.match(v):
        return "id", v
    if _HANDLE_RE.match(v):
        return "page", f"https://www.youtube.com/{v}"
    parts = urlsplit(v if "://" in v else f"https://{v}")
    host = (parts.hostname or "").lower()
    segments = [s for s in parts.path.split("/") if s]
    if host == "youtube.com" or host.endswith(".youtube.com"):
        if len(segments) >= 2 and segments[0] == "channel" and _CHANNEL_ID_RE.match(segments[1]):
            return "id", segments[1]
        if segments and _HANDLE_RE.match(segments[0]):
            return "page", f"https://www.youtube.com/{segments[0]}"
        if len(segments) >= 2 and segments[0] in ("c", "user"):
            return "page", f"https://www.youtube.com/{segments[0]}/{segments[1]}"
    raise ValueError(f"not a YouTube channel id, @handle or channel URL: {value!r}")


def playlist_id(value: str) -> str:
    """A playlist URL (any URL with ``list=``) or a bare playlist id -> the id."""
    v = value.strip()
    if "list=" in v:
        v = (parse_qs(urlsplit(v).query).get("list") or [""])[0]
    if not _PLAYLIST_ID_RE.match(v):
        raise ValueError(f"not a YouTube playlist URL or id: {value!r}")
    return v


def channel_id_from_page(page: str) -> Optional[str]:
    for pattern in _PAGE_ID_RES:
        match = pattern.search(page)
        if match:
            return match.group(1)
    return None


def parse_video_feed(body: bytes) -> list[dict[str, Any]]:
    """A YouTube channel or playlist feed -> video dicts in feed order."""
    data = body.lstrip(b"\xef\xbb\xbf").lstrip()
    if b"<!ENTITY" in data:
        raise ValueError("feed declares XML entities; refused")
    root = ET.fromstring(data)
    videos = []
    for entry in root.findall("a:entry", _NS):
        video_id = (entry.findtext("yt:videoId", "", _NS) or "").strip()
        if not VIDEO_ID_RE.match(video_id):
            continue
        link = entry.find("a:link", _NS)
        videos.append({
            "video_id": video_id,
            "title": (entry.findtext("a:title", "", _NS) or "").strip(),
            "link": link.get("href", "") if link is not None else "",
            "channel": (entry.findtext("a:author/a:name", "", _NS) or "").strip(),
            "channel_id": (entry.findtext("yt:channelId", "", _NS) or "").strip(),
            "published": parse_date(entry.findtext("a:published", "", _NS)),
            "description": (entry.findtext("media:group/media:description", "", _NS) or "").strip(),
        })
    return videos


def _upload_date(value: Any) -> Optional[datetime]:
    text = str(value or "")
    return parse_date(f"{text[:4]}-{text[4:6]}-{text[6:8]}") if re.fullmatch(r"\d{8}", text) else None


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Optional[Path], default: Any) -> Any:
    if path is None or not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("youtube: unreadable state file %s, starting it afresh", path)
        return default


class YouTubeAdapter(LaneAdapter):
    name = "youtube"

    def __init__(self, store, config, client, *, since, now) -> None:
        super().__init__(store, config, client, since=since, now=now)
        memory = str(store.db_path) == ":memory:"
        self.state_dir: Optional[Path] = None if memory else store.db_path.parent / STATE_DIR_NAME
        #: operator-facing lines for the collect log (missing yt-dlp, rate limiting...)
        self.notes: list[str] = []
        cookies = os.environ.get(COOKIES_ENV, "").strip()
        if cookies:
            cookies = os.path.expanduser(cookies)
            if not os.path.isfile(cookies):
                self.notes.append(f"{COOKIES_ENV} points to a missing file ({cookies}); fetching without cookies")
                cookies = ""
        self.ytdlp = YtDlp(
            cookies=cookies or None,
            timeout=config["ytdlp_timeout_seconds"],
            sub_langs=config["sub_langs"],
        )
        self._channels: dict[str, str] = _read_json(self._path("channels.json"), {})
        self._queue: dict[str, dict[str, Any]] = _read_json(self._path("queue.json"), {})
        self._transcripts: dict[str, dict[str, Any]] = {}  # this run's, for an in-memory store
        self._saves_queued = 0
        self._saves_deferred: set[str] = set()
        self._rate_limited = False

    def _path(self, name: str) -> Optional[Path]:
        return self.state_dir / name if self.state_dir is not None else None

    # --- listing -------------------------------------------------------------------------

    def units(self) -> list[Unit]:
        # Playlists first: a video both saved and uploaded by a followed channel is a save.
        units: list[Unit] = [
            (f"playlist {p.get('name') or p['playlist']}", lambda p=p: self._playlist(p))
            for p in self.config["playlists"] if p.get("enabled", True)
        ]
        units += [
            (f"channel {c.get('name') or c['channel']}", lambda c=c: self._channel(c))
            for c in self.config["channels"] if c.get("enabled", True)
        ]
        return units

    def _playlist(self, entry: dict[str, Any]) -> list[IntelItem]:
        pid = playlist_id(entry["playlist"])
        label = entry.get("name") or pid
        videos = None
        if self.ytdlp.available and not self._rate_limited:
            try:
                videos = self.ytdlp.playlist(pid)
            except RateLimited:
                self._rate_limited = True
                self.notes.append(f"playlist {label}: YouTube rate limited yt-dlp; read the feed instead")
            except Exception as exc:  # noqa: BLE001 - the feed is the fallback
                self.notes.append(f"playlist {label}: yt-dlp listing failed ({exc}); read the feed instead")
        if videos is None:
            resp = self.client.get(FEED_URL.format(key="playlist_id", value=pid), accept=_FEED_ACCEPT)
            videos = parse_video_feed(resp.body)
            if len(videos) >= FEED_LIMIT:
                self.notes.append(
                    f"playlist {label}: the feed shows only its first {FEED_LIMIT} videos; install "
                    "yt-dlp to see the whole playlist, or set it to add new videos to the top"
                )
        for video in videos:
            self._enqueue(video, kind="save", origin=label)
        return []

    def _channel(self, entry: dict[str, Any]) -> list[IntelItem]:
        cid = self._channel_id(entry["channel"])
        resp = self.client.get(FEED_URL.format(key="channel_id", value=cid), accept=_FEED_ACCEPT)
        for video in parse_video_feed(resp.body):
            if video["published"] is None or video["published"] < self.since:
                continue
            if "/shorts/" in video["link"] and not self.config["include_shorts"]:
                continue
            self._enqueue(video, kind="channel", origin=entry.get("name") or video["channel"])
        return []

    def _channel_id(self, value: str) -> str:
        kind, ref = channel_ref(value)
        if kind == "id":
            return ref
        if ref in self._channels:
            return self._channels[ref]
        resp = self.client.get(ref, accept="text/html", headers=_PAGE_HEADERS)
        cid = channel_id_from_page(resp.text())
        if cid is None:
            raise ValueError(f"no channel id found on {ref}; configure the UC… channel id instead")
        self._channels[ref] = cid
        return cid

    def _enqueue(self, video: dict[str, Any], *, kind: str, origin: str) -> None:
        video_id = video["video_id"]
        queued = self._queue.get(video_id)
        if queued is not None:
            if kind == "save" and queued["kind"] != "save":
                queued.update(kind="save", origin=origin, emitted=False)
            return
        existing = self.store.get_item(make_item_id(self.name, video_id))
        if existing is not None and (kind == "channel" or existing.source_kind == SAVE_KIND):
            return
        if kind == "save":
            # Playlists are re-listed every run, so a capped save is only deferred. Channel
            # uploads are bounded by the collect window and would be lost if skipped.
            if self._saves_queued >= self.config["max_new_saves_per_run"]:
                self._saves_deferred.add(video_id)
                return
            self._saves_queued += 1
        published = video.get("published")
        self._queue[video_id] = {
            "video_id": video_id,
            "title": video.get("title") or "",
            "channel": video.get("channel") or "",
            "channel_id": video.get("channel_id") or "",
            "description": video.get("description") or "",
            "duration": video.get("duration"),
            "published": published.isoformat() if published else None,
            "kind": kind,
            "origin": origin,
            "queued_at": self.now.isoformat(),
            "attempts": 0,
            "emitted": False,
        }

    # --- transcripts and emission --------------------------------------------------------

    def fetch(self) -> list[IntelItem]:
        super().fetch()  # lists every unit into the queue; raises LaneFailed if all failed
        if self._saves_deferred:
            self.notes.append(
                f"{len(self._saves_deferred)} playlist video(s) over max_new_saves_per_run "
                "wait for the next run"
            )
        items = self._drain()
        self.seen = len(items)
        return items

    def collect(self) -> tuple[int, int]:
        try:
            result = super().collect()
        finally:
            if self.state_dir is not None:
                _write_json(self.state_dir / "channels.json", self._channels)
        # The queue is saved only once its items are stored, so a failed run re-emits them.
        if self.state_dir is not None:
            _write_json(self.state_dir / "queue.json", self._queue)
        return result

    def _cached_transcript(self, video_id: str) -> Optional[dict[str, Any]]:
        if video_id in self._transcripts:
            return self._transcripts[video_id]
        return _read_json(self._path(f"transcripts/{video_id}.json"), None)

    def _store_transcript(self, entry: dict[str, Any], t: Transcript) -> dict[str, Any]:
        record = {
            "video_id": entry["video_id"],
            "title": entry["title"],
            "fetched_at": self.now.isoformat(),
            "language": t.language,
            "auto": t.auto,
            "chars": len(t.text),
            "text": t.text,
        }
        self._transcripts[entry["video_id"]] = record
        if self.state_dir is not None:
            _write_json(self.state_dir / "transcripts" / f"{entry['video_id']}.json", record)
        return record

    def _drain(self) -> list[IntelItem]:
        cfg = self.config
        if self._queue and not self.ytdlp.available:
            self.notes.append(INSTALL_HINT)
        expiry = self.now - timedelta(days=cfg["pending_days"])
        fetched = 0
        items: list[IntelItem] = []
        # Saves first, then oldest in the queue.
        for entry in sorted(self._queue.values(), key=lambda e: (e["kind"] != "save", e["queued_at"])):
            video_id = entry["video_id"]
            record = self._cached_transcript(video_id)
            if record is not None:
                items.append(self._item(entry, "ok", record))
                del self._queue[video_id]
                continue
            can_fetch = self.ytdlp.available and not self._rate_limited
            if can_fetch and fetched < cfg["max_transcripts_per_run"]:
                if fetched and cfg["transcript_pause_seconds"]:
                    time.sleep(cfg["transcript_pause_seconds"])
                fetched += 1
                t = self.ytdlp.transcript(video_id)
                self._absorb_info(entry, t.info)
                if t.status == "ok":
                    items.append(self._item(entry, "ok", self._store_transcript(entry, t)))
                    del self._queue[video_id]
                    continue
                if t.status == "none":
                    items.append(self._item(entry, "none"))
                    del self._queue[video_id]
                    continue
                if t.status == "rate_limited":
                    self._rate_limited = True
                    self.notes.append(
                        f"YouTube rate limited transcript fetching ({t.error}); stopped for this run, "
                        "the rest wait for the next run. See docs/youtube.md"
                    )
                else:
                    entry["attempts"] += 1
                    entry["last_error"] = t.error
                    if entry["attempts"] >= cfg["transcript_max_attempts"]:
                        logger.warning("youtube %s: transcript failed %d times: %s",
                                       video_id, entry["attempts"], t.error)
                        items.append(self._item(entry, "failed"))
                        del self._queue[video_id]
                        continue
            if not self.ytdlp.available and not entry["emitted"]:
                items.append(self._item(entry, "pending"))
                entry["emitted"] = True
            if parse_date(entry["queued_at"]) < expiry:
                if not entry["emitted"]:
                    items.append(self._item(entry, "failed"))
                del self._queue[video_id]
        waiting = sum(1 for e in self._queue.values() if not e["emitted"])
        if waiting and self.ytdlp.available:
            self.notes.append(f"{waiting} video(s) wait for a transcript")
        return items

    @staticmethod
    def _absorb_info(entry: dict[str, Any], info: dict[str, Any]) -> None:
        """Fill what a flat playlist listing lacks from yt-dlp's video metadata."""
        if not info:
            return
        for key, info_key in (("title", "title"), ("description", "description"),
                              ("channel", "channel"), ("channel_id", "channel_id"),
                              ("duration", "duration")):
            if not entry.get(key) and info.get(info_key):
                entry[key] = info[info_key]
        if not entry.get("published"):
            published = _upload_date(info.get("upload_date"))
            entry["published"] = published.isoformat() if published else None

    def _item(self, entry: dict[str, Any], status: str,
              record: Optional[dict[str, Any]] = None) -> IntelItem:
        """``status``: ok (with ``record``), none (no captions), pending (no yt-dlp), failed."""
        video_id = entry["video_id"]
        url = WATCH_URL.format(video_id=video_id)
        parts = [entry.get("description") or ""]
        transcript: dict[str, Any] = {"status": status}
        if record is not None:
            parts.append(f"Transcript:\n{record['text']}")
            transcript.update(language=record["language"], auto=record["auto"], chars=record["chars"])
        text = "\n\n".join(p for p in parts if p.strip())
        limit = self.config["text_max_chars"]
        if len(text) > limit:
            text = text[: limit - 1].rstrip() + "…"
            transcript["truncated"] = True
        save = entry["kind"] == "save"
        item = make_item(
            self.name,
            native_id=video_id,
            title=entry.get("title") or video_id,
            url=url,
            captured_at=self.now,
            author=entry.get("channel"),
            published_at=parse_date(entry.get("published")),
            text=text,
            metadata={
                "channel": entry.get("channel") or "",
                "channel_id": entry.get("channel_id") or "",
                "duration": entry.get("duration"),
                ("playlist" if save else "followed_channel"): entry.get("origin") or "",
                "transcript": transcript,
            },
            markup=False,
        )
        if save:
            item.source_kind = SAVE_KIND
        return item
