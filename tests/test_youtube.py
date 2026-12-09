"""YouTube lane on synthetic fixtures: feed and playlist parsing, captions to text, the transcript
queue, rate limiting and the no-yt-dlp path. No network, no yt-dlp needed.

    PYTHONPATH=src python3 -m unittest tests.test_youtube
"""

import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import intel.sources as sources
import intel.sources.youtube as youtube
from intel.sources import SourcesConfigError, collect, normalize_config
from intel.sources.http import Response
from intel.sources.youtube import channel_ref, parse_video_feed, playlist_id
from intel.sources.ytdlp import (
    RateLimited, Transcript, YtDlp, parse_flat_playlist, vtt_to_text,
)
from intel.store import ItemStore

FIX = Path(__file__).resolve().parent / "fixtures" / "sources"
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
CHANNEL_ID = "UCaaaaaaaaaaaaaaaaaaaaaa"
PLAYLIST_ID = "PLexampleexampleexample01"
CHANNEL_FEED = f"https://www.youtube.com/feeds/videos.xml?channel_id={CHANNEL_ID}"
PLAYLIST_FEED = f"https://www.youtube.com/feeds/videos.xml?playlist_id={PLAYLIST_ID}"
CAPTIONS = "welcome to the talk today we cover parsers & tests thanks for watching"


def fixture(name: str) -> bytes:
    return (FIX / name).read_bytes()


class FakeWeb:
    def __init__(self, routes):
        self.routes = routes
        self.requests = []

    def __call__(self, url, *, headers, timeout, max_bytes):
        self.requests.append(url)
        return self.routes.get(url, Response(404))


class FakeYtDlp:
    """Stands in for the yt-dlp wrapper: scripted transcripts and playlist listings."""

    def __init__(self, transcripts=None, playlist=None):
        self.available = True
        self.transcripts = transcripts or {}
        self.listing = playlist
        self.calls = []

    def transcript(self, video_id):
        self.calls.append(video_id)
        result = self.transcripts.get(video_id, Transcript("none"))
        return result(video_id) if callable(result) else result

    def playlist(self, pid):
        if isinstance(self.listing, Exception):
            raise self.listing
        return parse_flat_playlist(self.listing)


def config(**lane):
    raw = {name: {"enabled": False} for name in sources.LANES}
    raw["youtube"] = {"enabled": True, "transcript_pause_seconds": 0, **lane}
    raw["http"] = {"backoff_seconds": 1, "retries": 0}
    return raw


class YouTubeLaneCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.store = ItemStore(self.dir / "intel.sqlite3")
        env = mock.patch.dict("os.environ", {"YOUTUBE_COOKIES_FILE": ""})
        env.start()
        self.addCleanup(env.stop)

    def run_lane(self, cfg, web, ytdlp, *, now=NOW):
        with mock.patch.object(youtube, "YtDlp", lambda **kw: ytdlp):
            result = collect(self.store, cfg, since_hours=48, fetch=web, sleep=lambda s: None,
                             now=lambda: now, state_path=self.dir / "http.json")
        return result["youtube"]

    def items(self):
        rows = self.store._conn.execute(
            "SELECT id FROM items WHERE source = 'youtube' ORDER BY native_id").fetchall()
        return {item.native_id: item for item in (self.store.get_item(r["id"]) for r in rows)}

    def queue(self):
        return json.loads((self.dir / "youtube" / "queue.json").read_text())


class ParsingTests(unittest.TestCase):
    def test_channel_feed(self):
        videos = parse_video_feed(fixture("youtube_channel.xml"))
        self.assertEqual([v["video_id"] for v in videos], ["vid00000001", "short000002", "old00000003"])
        first = videos[0]
        self.assertEqual(first["title"], "Building a parser & testing it")
        self.assertEqual(first["channel"], "Example Channel")
        self.assertEqual(first["channel_id"], CHANNEL_ID)
        self.assertEqual(first["published"], datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc))
        self.assertEqual(first["description"], "We write a small parser.\nLinks below.")
        self.assertIn("/shorts/", videos[1]["link"])

    def test_flat_playlist_drops_unavailable_videos(self):
        videos = parse_flat_playlist(fixture("youtube_flat_playlist.json").decode())
        self.assertEqual([v["video_id"] for v in videos], ["save0000001", "save0000002"])
        self.assertEqual(videos[0]["duration"], 1800)
        self.assertEqual(videos[0]["description"], "")
        self.assertEqual(videos[1]["channel"], "Third Channel")

    def test_vtt_to_text(self):
        self.assertEqual(vtt_to_text(fixture("youtube_captions.vtt").decode()), CAPTIONS)

    def test_channel_and_playlist_references(self):
        self.assertEqual(channel_ref(CHANNEL_ID), ("id", CHANNEL_ID))
        self.assertEqual(channel_ref(f"https://www.youtube.com/channel/{CHANNEL_ID}/videos"),
                         ("id", CHANNEL_ID))
        self.assertEqual(channel_ref("@example"), ("page", "https://www.youtube.com/@example"))
        self.assertEqual(channel_ref("youtube.com/@example/videos"),
                         ("page", "https://www.youtube.com/@example"))
        self.assertEqual(channel_ref("https://www.youtube.com/user/oldname"),
                         ("page", "https://www.youtube.com/user/oldname"))
        self.assertEqual(
            playlist_id(f"https://www.youtube.com/watch?v=vid00000001&list={PLAYLIST_ID}"), PLAYLIST_ID)
        self.assertEqual(playlist_id(PLAYLIST_ID), PLAYLIST_ID)
        for bad in ("example", "https://vimeo.com/@x", "https://www.youtube.com/watch?v=x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                channel_ref(bad) if "watch" not in bad else playlist_id(bad)

    def test_config_validation(self):
        normalize_config({"youtube": {"channels": [{"channel": "@example"}],
                                      "playlists": [{"playlist": PLAYLIST_ID}]}})
        for raw in (
            {"youtube": {"channels": [{"channel": "not a channel"}]}},
            {"youtube": {"playlists": [{"url": PLAYLIST_ID}]}},
            {"youtube": {"max_transcripts_per_run": -1}},
            {"youtube": {"sub_langs": ""}},
            {"youtube": {"include_shorts": "yes"}},
        ):
            with self.subTest(raw=raw), self.assertRaises(SourcesConfigError):
                normalize_config(raw)


class ChannelLaneTests(YouTubeLaneCase):
    def test_new_uploads_with_transcripts(self):
        web = FakeWeb({CHANNEL_FEED: Response(200, fixture("youtube_channel.xml"))})
        ytdlp = FakeYtDlp({"vid00000001": Transcript("ok", text=CAPTIONS, language="en")})
        result = self.run_lane(config(channels=[{"channel": CHANNEL_ID}]), web, ytdlp)
        self.assertEqual((result["new"], result["seen"]), (1, 1))
        # The Short and the upload older than the window are skipped.
        self.assertEqual(ytdlp.calls, ["vid00000001"])
        item = self.items()["vid00000001"]
        self.assertEqual(item.source_kind, "youtube")
        self.assertEqual(item.url, "https://www.youtube.com/watch?v=vid00000001")
        self.assertEqual(item.author, "Example Channel")
        self.assertEqual(item.text,
                         f"We write a small parser.\nLinks below.\n\nTranscript:\n{CAPTIONS}")
        meta = item.enrichment["metadata"]
        self.assertEqual(meta["transcript"]["status"], "ok")
        stored = json.loads((self.dir / "youtube" / "transcripts" / "vid00000001.json").read_text())
        self.assertEqual(stored["text"], CAPTIONS)

        again = self.run_lane(config(channels=[{"channel": CHANNEL_ID}]), web, ytdlp)
        self.assertEqual((again["new"], again["seen"]), (0, 0))
        self.assertEqual(ytdlp.calls, ["vid00000001"])

    def test_text_is_capped(self):
        web = FakeWeb({CHANNEL_FEED: Response(200, fixture("youtube_channel.xml"))})
        ytdlp = FakeYtDlp({"vid00000001": Transcript("ok", text="word " * 1000)})
        self.run_lane(config(channels=[{"channel": CHANNEL_ID}], text_max_chars=1000), web, ytdlp)
        item = self.items()["vid00000001"]
        self.assertEqual(len(item.text), 1000)
        self.assertTrue(item.enrichment["metadata"]["transcript"]["truncated"])

    def test_handle_is_resolved_once(self):
        page = (b'<html><link rel="canonical" href="https://www.youtube.com/channel/'
                + CHANNEL_ID.encode() + b'"></html>')
        handle_url = "https://www.youtube.com/@example"
        web = FakeWeb({handle_url: Response(200, page),
                       CHANNEL_FEED: Response(200, fixture("youtube_channel.xml"))})
        cfg = config(channels=[{"channel": "@example"}])
        self.run_lane(cfg, web, FakeYtDlp())
        self.run_lane(cfg, web, FakeYtDlp())
        self.assertEqual(web.requests.count(handle_url), 1)
        self.assertEqual(web.requests.count(CHANNEL_FEED), 2)

    def test_failing_transcript_is_retried_then_ingested_without_it(self):
        web = FakeWeb({CHANNEL_FEED: Response(200, fixture("youtube_channel.xml"))})
        ytdlp = FakeYtDlp({"vid00000001": Transcript("error", error="network down")})
        cfg = config(channels=[{"channel": CHANNEL_ID}], transcript_max_attempts=2)
        first = self.run_lane(cfg, web, ytdlp)
        self.assertEqual(first["seen"], 0)
        self.assertEqual(self.queue()["vid00000001"]["attempts"], 1)
        second = self.run_lane(cfg, web, ytdlp)
        self.assertEqual(second["new"], 1)
        item = self.items()["vid00000001"]
        self.assertEqual(item.enrichment["metadata"]["transcript"]["status"], "failed")
        self.assertEqual(item.text, "We write a small parser.\nLinks below.")
        self.assertEqual(self.queue(), {})


class PlaylistLaneTests(YouTubeLaneCase):
    def test_rate_limit_stops_fetching_until_next_run(self):
        calls = []

        def limited(video_id):
            calls.append(video_id)
            return Transcript("rate_limited", error="HTTP Error 429: Too Many Requests")

        cfg = config(playlists=[{"playlist": f"https://www.youtube.com/playlist?list={PLAYLIST_ID}"}])
        listing = fixture("youtube_flat_playlist.json").decode()
        ytdlp = FakeYtDlp({"save0000001": limited, "save0000002": limited}, playlist=listing)
        first = self.run_lane(cfg, FakeWeb({}), ytdlp)
        self.assertEqual(len(calls), 1)  # no second request after the 429
        self.assertEqual(first["seen"], 0)
        self.assertTrue(any("rate limited" in note for note in first["notes"]))
        self.assertEqual(set(self.queue()), {"save0000001", "save0000002"})

        info = {"description": "Conference talk.", "upload_date": "20240301"}
        ytdlp.transcripts = {
            "save0000001": Transcript("ok", text=CAPTIONS, language="en", info=info),
            "save0000002": Transcript("none"),
        }
        second = self.run_lane(cfg, FakeWeb({}), ytdlp)
        self.assertEqual(second["new"], 2)
        items = self.items()
        self.assertEqual({i.source_kind for i in items.values()}, {"youtube_save"})
        saved = items["save0000001"]
        self.assertEqual(saved.text, f"Conference talk.\n\nTranscript:\n{CAPTIONS}")
        self.assertEqual(saved.published_at, datetime(2024, 3, 1, tzinfo=timezone.utc))
        self.assertEqual(saved.enrichment["metadata"]["playlist"], PLAYLIST_ID)
        self.assertEqual(items["save0000002"].enrichment["metadata"]["transcript"]["status"], "none")
        self.assertEqual(self.queue(), {})

    def test_save_cap_defers_saves_and_never_drops_channel_uploads(self):
        web = FakeWeb({CHANNEL_FEED: Response(200, fixture("youtube_channel.xml"))})
        ytdlp = FakeYtDlp(playlist=fixture("youtube_flat_playlist.json").decode())
        cfg = config(channels=[{"channel": CHANNEL_ID}], playlists=[{"playlist": PLAYLIST_ID}],
                     max_new_saves_per_run=1)
        first = self.run_lane(cfg, web, ytdlp)
        self.assertEqual(set(self.items()), {"save0000001", "vid00000001"})
        self.assertTrue(any("max_new_saves_per_run" in note for note in first["notes"]))
        second = self.run_lane(cfg, web, ytdlp)
        self.assertEqual(second["new"], 1)
        self.assertEqual(self.items()["save0000002"].source_kind, "youtube_save")

    def test_saving_a_followed_channel_video_makes_it_a_save(self):
        web = FakeWeb({CHANNEL_FEED: Response(200, fixture("youtube_channel.xml"))})
        ytdlp = FakeYtDlp({"vid00000001": Transcript("ok", text=CAPTIONS)})
        self.run_lane(config(channels=[{"channel": CHANNEL_ID}]), web, ytdlp)
        ytdlp.listing = json.dumps({"entries": [{"id": "vid00000001", "title": "Building"}]})
        result = self.run_lane(config(channels=[{"channel": CHANNEL_ID}],
                                      playlists=[{"playlist": PLAYLIST_ID}]), web, ytdlp)
        self.assertEqual(result["updated"], 1)
        self.assertEqual(self.items()["vid00000001"].source_kind, "youtube_save")
        self.assertEqual(ytdlp.calls, ["vid00000001"])  # the cached transcript is reused

    def test_without_ytdlp_videos_arrive_from_the_feed_with_transcript_pending(self):
        cfg = config(playlists=[{"playlist": PLAYLIST_ID}])
        web = FakeWeb({PLAYLIST_FEED: Response(200, fixture("youtube_playlist.xml"))})
        with mock.patch("shutil.which", return_value=None):
            missing = YtDlp()
        self.assertFalse(missing.available)
        result = self.run_lane(cfg, web, missing)
        self.assertEqual(result["new"], 1)  # a 2024 video still counts: saves ignore the window
        self.assertTrue(any("yt-dlp is not installed" in note for note in result["notes"]))
        item = self.items()["save0000001"]
        self.assertEqual(item.source_kind, "youtube_save")
        self.assertEqual(item.text, "Conference talk.")
        self.assertEqual(item.enrichment["metadata"]["transcript"]["status"], "pending")

        # Not emitted twice; once yt-dlp shows up the transcript is added to the same item.
        self.assertEqual(self.run_lane(cfg, web, missing)["seen"], 0)
        later = self.run_lane(cfg, web, FakeYtDlp({"save0000001": Transcript("ok", text=CAPTIONS)},
                                                  playlist=fixture("youtube_flat_playlist.json").decode()))
        self.assertEqual(later["updated"], 1)
        self.assertIn(CAPTIONS, self.items()["save0000001"].text)


def fake_run(files=None, stderr="", returncode=0, stdout=""):
    """A subprocess.run stand-in that writes yt-dlp's output files into the --output folder."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if "--output" in cmd:
            folder = Path(cmd[cmd.index("--output") + 1]).parent
            for name, body in (files or {}).items():
                (folder / name).write_text(body)
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    run.calls = calls
    return run


class YtDlpWrapperTests(unittest.TestCase):
    def test_prefers_uploaded_captions_and_reads_metadata(self):
        info = {"subtitles": {"en": []}, "description": "About parsers.", "upload_date": "20261119"}
        run = fake_run({
            "vid00000001.en.vtt": fixture("youtube_captions.vtt").decode(),
            "vid00000001.en-orig.vtt": "WEBVTT\n\n00:00.000 --> 00:01.000\nauto words\n",
            "vid00000001.info.json": json.dumps(info),
        })
        result = YtDlp(binary="yt-dlp", cookies="/tmp/c.txt", run=run).transcript("vid00000001")
        self.assertEqual((result.status, result.text, result.language, result.auto),
                         ("ok", CAPTIONS, "en", False))
        self.assertEqual(result.info["description"], "About parsers.")
        cmd = run.calls[0]
        self.assertIn("--skip-download", cmd)
        self.assertEqual(cmd[cmd.index("--cookies") + 1], "/tmp/c.txt")

    def test_auto_captions_prefer_the_original_track(self):
        run = fake_run({
            "vid00000001.en.vtt": "WEBVTT\n\n00:00.000 --> 00:01.000\ntranslated\n",
            "vid00000001.en-orig.vtt": "WEBVTT\n\n00:00.000 --> 00:01.000\noriginal\n",
        })
        result = YtDlp(binary="yt-dlp", run=run).transcript("vid00000001")
        self.assertEqual((result.text, result.language, result.auto), ("original", "en-orig", True))

    def test_rate_limit_and_errors(self):
        limited = fake_run(stderr="ERROR: Unable to download subtitles: HTTP Error 429: Too Many Requests",
                           returncode=1)
        self.assertEqual(YtDlp(binary="yt-dlp", run=limited).transcript("vid00000001").status,
                         "rate_limited")
        broken = fake_run(stderr="ERROR: Video unavailable", returncode=1)
        result = YtDlp(binary="yt-dlp", run=broken).transcript("vid00000001")
        self.assertEqual((result.status, result.error), ("error", "ERROR: Video unavailable"))
        self.assertEqual(YtDlp(binary="yt-dlp", run=fake_run()).transcript("vid00000001").status, "none")

    def test_playlist_listing(self):
        listing = fixture("youtube_flat_playlist.json").decode()
        videos = YtDlp(binary="yt-dlp", run=fake_run(stdout=listing)).playlist(PLAYLIST_ID)
        self.assertEqual(len(videos), 2)
        with self.assertRaises(RateLimited):
            YtDlp(binary="yt-dlp", run=fake_run(stderr="HTTP Error 429", returncode=1)).playlist(PLAYLIST_ID)


if __name__ == "__main__":
    unittest.main()
