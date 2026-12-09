"""yt-dlp wrapper for the YouTube lane: video captions and complete playlist listings.

yt-dlp is an optional external program found on ``PATH``; without it the lane still ingests
videos from the RSS feeds, only without transcripts. Captions are fetched with
``--skip-download``: no video or audio is ever downloaded. Each call runs in a temporary
directory that is removed afterwards; the lane keeps only the plain-text transcript.

A rate-limit answer from YouTube (HTTP 429, or the "confirm you're not a bot" check) comes back
as ``status="rate_limited"`` / ``RateLimited`` so the caller can stop for the run instead of
retrying.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

WATCH_URL = "https://www.youtube.com/watch?v={video_id}"
PLAYLIST_URL = "https://www.youtube.com/playlist?list={playlist_id}"
INSTALL_HINT = (
    "yt-dlp is not installed, so YouTube videos arrive without transcripts; install it "
    "(`pipx install yt-dlp` or `python3 -m pip install --user yt-dlp`) and put it on PATH"
)

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_TIMING_RE = re.compile(r"^(?:\d+:)?\d{1,2}:\d{2}[.,]\d{3}\s+-->")
_TAG_RE = re.compile(r"<[^>]*>")
_RATE_LIMIT_RE = re.compile(
    r"HTTP Error 429|Too Many Requests|confirm you.?re not a bot", re.IGNORECASE
)
# Flat playlist entries for videos the viewer can no longer open.
_GONE_TITLES = frozenset({"[Private video]", "[Deleted video]"})


class RateLimited(Exception):
    """YouTube refused the request as rate limited; stop asking until the next run."""


@dataclass
class Transcript:
    #: ok | none (the video has no captions in the requested languages) | error | rate_limited
    status: str
    text: str = ""
    language: str = ""
    auto: bool = False
    #: yt-dlp's video metadata (title, description, upload_date, channel...), when it got that far
    info: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def vtt_to_text(vtt: str) -> str:
    """WebVTT -> plain prose: cue text only (no header, STYLE/NOTE blocks, cue ids or timings),
    inline tags removed, entities decoded, and the rolling repeats of auto captions collapsed."""
    lines: list[str] = []
    for block in re.split(r"\r?\n\s*\r?\n", vtt):
        rows = [row.strip() for row in block.strip().splitlines()]
        timing = next((i for i, row in enumerate(rows) if _TIMING_RE.match(row)), None)
        if timing is None:
            continue  # header, STYLE, NOTE or REGION block
        for row in rows[timing + 1:]:
            text = " ".join(html.unescape(_TAG_RE.sub("", row)).split())
            if text and (not lines or text != lines[-1]):
                lines.append(text)
    return " ".join(lines)


def parse_flat_playlist(raw: str) -> list[dict[str, Any]]:
    """``yt-dlp --flat-playlist -J`` output -> video dicts in playlist order. Private and deleted
    entries are dropped. Flat listings carry no description or upload date."""
    data = json.loads(raw)
    videos = []
    for entry in data.get("entries") or []:
        video_id = str(entry.get("id") or "")
        title = entry.get("title") or ""
        if not VIDEO_ID_RE.match(video_id) or title in _GONE_TITLES:
            continue
        videos.append({
            "video_id": video_id,
            "title": title,
            "channel": entry.get("channel") or entry.get("uploader") or "",
            "channel_id": entry.get("channel_id") or "",
            "published": None,
            "description": entry.get("description") or "",
            "duration": entry.get("duration"),
        })
    return videos


def _last_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


def _pick_vtt(folder: Path, video_id: str, info: dict[str, Any]) -> Optional[tuple[Path, str, bool]]:
    """Prefer captions the uploader wrote, then the original-language auto track, then the
    shortest language code. Returns (path, language, auto)."""
    manual = set(info.get("subtitles") or {})
    found = []
    for path in folder.glob(f"{video_id}.*.vtt"):
        lang = path.name[len(video_id) + 1:-len(".vtt")]
        found.append((lang not in manual, not lang.endswith("-orig"), len(lang), lang, path))
    if not found:
        return None
    auto, _, _, lang, path = min(found)
    return path, lang, auto


class YtDlp:
    def __init__(
        self,
        *,
        binary: Optional[str] = None,
        cookies: Optional[str] = None,
        timeout: float = 120,
        sub_langs: str = "en.*",
        run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    ) -> None:
        self.binary = binary if binary is not None else shutil.which("yt-dlp")
        self.cookies = cookies
        self.timeout = timeout
        self.sub_langs = sub_langs
        self._run = run

    @property
    def available(self) -> bool:
        return bool(self.binary)

    def _call(self, args: list[str]) -> subprocess.CompletedProcess:
        cmd = [str(self.binary), "--no-warnings", "--no-progress"]
        if self.cookies:
            cmd += ["--cookies", self.cookies]
        return self._run(cmd + args, capture_output=True, text=True, timeout=self.timeout)

    def transcript(self, video_id: str) -> Transcript:
        with tempfile.TemporaryDirectory(prefix="wireline-yt-") as tmp:
            folder = Path(tmp)
            try:
                proc = self._call([
                    "--skip-download", "--ignore-no-formats-error", "--no-playlist",
                    "--write-subs", "--write-auto-subs",
                    "--sub-langs", self.sub_langs, "--sub-format", "vtt",
                    "--write-info-json",
                    "--output", str(folder / "%(id)s.%(ext)s"),
                    WATCH_URL.format(video_id=video_id),
                ])
            except subprocess.TimeoutExpired:
                return Transcript("error", error=f"yt-dlp timed out after {self.timeout:.0f}s")
            info_path = folder / f"{video_id}.info.json"
            try:
                info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
            except (OSError, json.JSONDecodeError):
                info = {}
            picked = _pick_vtt(folder, video_id, info)
            if picked is not None:
                path, lang, auto = picked
                text = vtt_to_text(path.read_text(encoding="utf-8", errors="replace"))
                if text:
                    return Transcript("ok", text=text, language=lang, auto=auto, info=info)
        output = f"{proc.stderr or ''}\n{proc.stdout or ''}"
        if _RATE_LIMIT_RE.search(output):
            return Transcript("rate_limited", info=info, error=_last_line(proc.stderr) or "HTTP 429")
        if proc.returncode != 0:
            return Transcript("error", info=info,
                              error=_last_line(proc.stderr) or f"yt-dlp exited {proc.returncode}")
        return Transcript("none", info=info, error="no captions in the requested languages")

    def playlist(self, playlist_id: str) -> list[dict[str, Any]]:
        """Every video in the playlist, in playlist order. Raises ``RateLimited`` or ``RuntimeError``."""
        try:
            proc = self._call(["--flat-playlist", "-J", PLAYLIST_URL.format(playlist_id=playlist_id)])
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"yt-dlp timed out after {self.timeout:.0f}s") from exc
        if _RATE_LIMIT_RE.search(proc.stderr or ""):
            raise RateLimited(_last_line(proc.stderr))
        if proc.returncode != 0:
            raise RuntimeError(_last_line(proc.stderr) or f"yt-dlp exited {proc.returncode}")
        return parse_flat_playlist(proc.stdout)
