"""A saved X post's photos as ONE local image a vision-capable brief can read.

The brief's model CLI attaches exactly one image file per query, so a multi-photo tweet is tiled into
one grid with ffmpeg (no Pillow in the service runtime). Downloads are public pbs.twimg.com GETs,
size/time-bounded, written to a caller-owned temp dir. Every failure degrades: a failed tile falls
back to the first photo, and no downloadable photo means the caller's text-only brief.

Photos come from ``enrichment.media`` (the post's own) then ``enrichment.quoted_media`` (the
quoted post's, captured since the X lookup expands ``referenced_tweets.id.attachments.media_keys``),
then the same for any other posts of the story, at most four in total.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from .schema import IntelItem

PHOTO_LIMIT = 4  # X allows at most four photos per tweet
MAX_PHOTO_BYTES = 5_000_000
FETCH_TIMEOUT = 15
COMPOSE_TIMEOUT = 30
_UA = "wireline/0.1 (+https://github.com)"
# Only X's public photo CDN is fetched. ``name=medium`` caps the long side at 1200px and
# ``format=jpg`` gives one decodable format whatever the upload was.
_PHOTO_URL_RE = re.compile(
    r"^https://pbs\.twimg\.com/media/([A-Za-z0-9_-]+)(?:\.(?:jpe?g|png|webp))?(?:\?.*)?$"
)
_FFMPEG_FALLBACK = Path.home() / ".local" / "bin"


@dataclass(frozen=True)
class PreparedPhotos:
    """``image`` is the single file to attach (``None`` → text-only); ``note`` is the run-log line."""

    image: Optional[Path]
    attached: int
    total: int
    note: str


def photo_urls(item: IntelItem, members: Sequence[IntelItem] = ()) -> list[str]:
    """Medium-size JPEG URLs: the post's own photos, then its quoted post's, then each story
    member's, de-duplicated and capped at four."""
    out: list[str] = []
    for source in (item, *members):
        enrichment = source.enrichment or {}
        for media in [*(enrichment.get("media") or []), *(enrichment.get("quoted_media") or [])]:
            if not isinstance(media, dict) or media.get("type") != "photo":
                continue
            match = _PHOTO_URL_RE.match(str(media.get("url") or ""))
            if not match:
                continue
            url = f"https://pbs.twimg.com/media/{match.group(1)}?format=jpg&name=medium"
            if url not in out:
                out.append(url)
            if len(out) == PHOTO_LIMIT:
                return out
    return out


def fetch_photo(url: str) -> bytes:
    """One bounded public GET; raises on HTTP errors, oversize bodies, and non-JPEG bytes."""
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
        data = resp.read(MAX_PHOTO_BYTES + 1)
    if len(data) > MAX_PHOTO_BYTES:
        raise ValueError(f"photo exceeds {MAX_PHOTO_BYTES} bytes")
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("photo is not a JPEG")
    return data


def jpeg_size(data: bytes) -> Optional[tuple[int, int]]:
    """``(width, height)`` from the first JPEG frame header, else ``None``."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height = int.from_bytes(data[i + 5 : i + 7], "big")
            width = int.from_bytes(data[i + 7 : i + 9], "big")
            return (width, height) if width and height else None
        i += 2 + length
    return None


def find_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg") or shutil.which("ffmpeg", path=str(_FFMPEG_FALLBACK))


def tile_argv(
    ffmpeg: str, photos: list[Path], sizes: list[tuple[int, int]], out: Path
) -> list[str]:
    """ffmpeg argv tiling ``photos`` into equal cells: one column for wide shots, else two."""
    widest = max(w for w, _ in sizes)
    tallest = max(h for _, h in sizes)
    cell_w, cell_h = widest + widest % 2, tallest + tallest % 2  # even cells for yuvj420p
    cols = 1 if cell_w >= 2 * cell_h else 2
    cells = []
    layout = []
    for index in range(len(photos)):
        cells.append(
            f"[{index}:v]scale={cell_w}:{cell_h}:force_original_aspect_ratio=decrease,"
            f"pad={cell_w}:{cell_h}:(ow-iw)/2:(oh-ih)/2:white,setsar=1[p{index}]"
        )
        layout.append(f"{(index % cols) * cell_w}_{(index // cols) * cell_h}")
    stack = "".join(f"[p{index}]" for index in range(len(photos))) + (
        f"xstack=inputs={len(photos)}:layout={'|'.join(layout)}:fill=white"
    )
    graph = ";".join(cells + [stack])
    argv = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for photo in photos:
        argv += ["-i", str(photo)]
    return argv + ["-filter_complex", graph, "-frames:v", "1", "-q:v", "2", str(out)]


def prepare_photos(
    item: IntelItem,
    workdir: Path,
    *,
    members: Sequence[IntelItem] = (),
    fetch: Callable[[str], bytes] = fetch_photo,
    run: Callable = subprocess.run,
    ffmpeg: Optional[str] = None,
) -> PreparedPhotos:
    """Download the story's photos into ``workdir`` and return the one image to attach."""
    urls = photo_urls(item, members)
    if not urls:
        return PreparedPhotos(None, 0, 0, "")
    started = time.monotonic()
    photos: list[Path] = []
    sizes: list[Optional[tuple[int, int]]] = []
    errors: list[str] = []
    total_bytes = 0
    for index, url in enumerate(urls):
        try:
            data = fetch(url)
        except Exception as exc:  # any download failure only drops this photo
            errors.append(f"photo {index + 1}: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        path = workdir / f"photo-{index + 1}.jpg"
        path.write_bytes(data)
        photos.append(path)
        sizes.append(jpeg_size(data))
        total_bytes += len(data)
    elapsed = time.monotonic() - started
    fetched = f"{len(photos)}/{len(urls)} photos, {total_bytes // 1024} KB in {elapsed:.1f}s"
    failures = f"; {'; '.join(errors)}" if errors else ""
    if not photos:
        return PreparedPhotos(None, 0, len(urls), f"text-only: no photo downloaded{failures}")
    if len(photos) == 1:
        return PreparedPhotos(photos[0], 1, len(urls), f"attached {fetched}{failures}")
    tile_error = ""
    binary = ffmpeg or find_ffmpeg()
    known_sizes = [size for size in sizes if size]
    if not binary:
        tile_error = "ffmpeg not found"
    elif len(known_sizes) != len(photos):
        tile_error = "unreadable JPEG header"
    else:
        grid = workdir / "photos-grid.jpg"
        try:
            result = run(
                tile_argv(binary, photos, known_sizes, grid),
                capture_output=True,
                text=True,
                timeout=COMPOSE_TIMEOUT,
            )
        except Exception as exc:
            tile_error = f"{type(exc).__name__}: {str(exc)[:120]}"
        else:
            if getattr(result, "returncode", 1) != 0 or not grid.is_file():
                stderr = (getattr(result, "stderr", "") or "").strip()
                tile_error = f"ffmpeg exit {getattr(result, 'returncode', '?')}: {stderr[:120]}"
            else:
                return PreparedPhotos(
                    grid, len(photos), len(urls), f"attached tiled {fetched}{failures}"
                )
    return PreparedPhotos(
        photos[0],
        1,
        len(urls),
        f"attached first photo only ({tile_error}); {fetched}{failures}",
    )
