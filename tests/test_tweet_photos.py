"""Bookmark photo selection, bounded download, and ffmpeg tiling with injected I/O (no network)."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intel import tweet_photos as tp
from intel.schema import IntelItem


def _bookmark(media):
    item = IntelItem(
        source="x-bookmark", source_kind="x_bookmark", native_id="1", title="t", url="u"
    )
    item.enrichment["media"] = media
    return item


def _photo(key):
    return {"type": "photo", "url": f"https://pbs.twimg.com/media/{key}.jpg", "key": key}


def _jpeg(width, height):
    """Smallest byte string carrying a baseline JPEG frame header."""
    return (
        b"\xff\xd8\xff\xc0\x00\x11\x08"
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + b"\x03"
        + b"\x00" * 9
    )


class PhotoSelectionTests(unittest.TestCase):
    def test_selects_photos_only_normalized_deduplicated_and_capped_at_four(self):
        item = _bookmark(
            [
                {"type": "video", "url": None, "key": "v"},
                _photo("A1"),
                {"type": "animated_gif", "url": "https://pbs.twimg.com/media/G.jpg"},
                {"type": "photo", "url": "https://example.com/media/X.jpg"},
                {"type": "photo", "url": "https://pbs.twimg.com/media/B2.png"},
                _photo("A1"),
                _photo("C3"),
                _photo("D4"),
                _photo("E5"),
            ]
        )

        self.assertEqual(
            tp.photo_urls(item),
            [
                f"https://pbs.twimg.com/media/{key}?format=jpg&name=medium"
                for key in ("A1", "B2", "C3", "D4")
            ],
        )

    def test_no_media_means_no_photos(self):
        item = IntelItem(
            source="x-bookmark", source_kind="x_bookmark", native_id="1", title="t", url="u"
        )
        self.assertEqual(tp.photo_urls(item), [])
        self.assertEqual(tp.prepare_photos(item, Path(tempfile.mkdtemp())).image, None)

    def test_jpeg_size_reads_frame_header_and_rejects_garbage(self):
        self.assertEqual(tp.jpeg_size(_jpeg(721, 1200)), (721, 1200))
        self.assertIsNone(tp.jpeg_size(b"<html>not a photo</html>"))


class TileLayoutTests(unittest.TestCase):
    def _positions(self, sizes):
        argv = tp.tile_argv(
            "ffmpeg", [Path(f"p{i}.jpg") for i in range(len(sizes))], sizes, Path("o.jpg")
        )
        graph = argv[argv.index("-filter_complex") + 1]
        return graph.split("layout=")[1].split(":")[0].split("|")

    def test_wide_screenshots_stack_in_one_column(self):
        self.assertEqual(self._positions([(1200, 199), (1200, 339)]), ["0_0", "0_340"])

    def test_portraits_tile_two_by_two_in_even_cells(self):
        self.assertEqual(
            self._positions([(721, 1200), (748, 1200), (708, 1200)]),
            ["0_0", "748_0", "0_1200"],
        )

    @unittest.skipUnless(tp.find_ffmpeg(), "ffmpeg not installed")
    def test_real_ffmpeg_accepts_the_filtergraph(self):
        workdir = Path(tempfile.mkdtemp())
        sources = []
        for index, color in enumerate(("red", "blue", "green")):
            path = workdir / f"src-{index}.jpg"
            subprocess.run(
                [tp.find_ffmpeg(), "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                 f"color={color}:s=60x90", "-frames:v", "1", str(path)],
                check=True, timeout=30,
            )
            sources.append(path.read_bytes())
        item = _bookmark([_photo("A1"), _photo("B2"), _photo("C3")])
        fetched = iter(sources)

        prepared = tp.prepare_photos(item, workdir, fetch=lambda url: next(fetched))

        self.assertEqual(prepared.attached, 3, prepared.note)
        self.assertEqual(tp.jpeg_size(prepared.image.read_bytes()), (120, 180))


class PreparePhotosTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.item = _bookmark([_photo("A1"), _photo("B2")])

    def test_multiple_photos_are_tiled_into_one_attachment(self):
        calls = []

        def run(argv, **kwargs):
            calls.append(argv)
            Path(argv[-1]).write_bytes(b"grid")
            return mock.Mock(returncode=0, stderr="")

        prepared = tp.prepare_photos(
            self.item, self.dir, fetch=lambda url: _jpeg(800, 600), run=run, ffmpeg="ffmpeg"
        )

        self.assertEqual(prepared.image, self.dir / "photos-grid.jpg")
        self.assertEqual((prepared.attached, prepared.total), (2, 2))
        self.assertIn("attached tiled 2/2 photos", prepared.note)
        self.assertEqual(calls[0].count("-i"), 2)

    def test_failed_tile_falls_back_to_the_first_photo(self):
        prepared = tp.prepare_photos(
            self.item,
            self.dir,
            fetch=lambda url: _jpeg(800, 600),
            run=lambda argv, **kw: mock.Mock(returncode=1, stderr="bad filter"),
            ffmpeg="ffmpeg",
        )

        self.assertEqual(prepared.image, self.dir / "photo-1.jpg")
        self.assertEqual((prepared.attached, prepared.total), (1, 2))
        self.assertIn("first photo only (ffmpeg exit 1: bad filter)", prepared.note)

    def test_missing_ffmpeg_falls_back_to_the_first_photo(self):
        with mock.patch.object(tp, "find_ffmpeg", return_value=None):
            prepared = tp.prepare_photos(
                self.item, self.dir, fetch=lambda url: _jpeg(800, 600)
            )
        self.assertEqual(prepared.image, self.dir / "photo-1.jpg")
        self.assertIn("ffmpeg not found", prepared.note)

    def test_partial_download_attaches_what_arrived_and_names_the_failure(self):
        def fetch(url):
            if "A1" in url:
                raise TimeoutError("timed out")
            return _jpeg(800, 600)

        prepared = tp.prepare_photos(self.item, self.dir, fetch=fetch)

        self.assertEqual(prepared.image, self.dir / "photo-2.jpg")
        self.assertEqual((prepared.attached, prepared.total), (1, 2))
        self.assertIn("1/2 photos", prepared.note)
        self.assertIn("photo 1: TimeoutError", prepared.note)

    def test_no_downloadable_photo_means_text_only(self):
        def fetch(url):
            raise ValueError("photo is not a JPEG")

        prepared = tp.prepare_photos(self.item, self.dir, fetch=fetch)

        self.assertIsNone(prepared.image)
        self.assertIn("text-only: no photo downloaded", prepared.note)


if __name__ == "__main__":
    unittest.main()
