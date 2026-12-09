"""Tests for schema.plain_text — markup-bearing source text -> plain prose.

Guards the collect timeout case (a large item that is mostly inline SVG) AND the
no-op guard that keeps transcripts/tweets/markdown byte-for-byte untouched.

    PYTHONPATH=src python3 -m unittest tests.test_schema_plain_text -v
"""

import unittest

from intel.schema import plain_text


def _plain(raw: str) -> str:
    """``plain_text`` on a non-empty string always yields a string — narrow it for the checker."""
    out = plain_text(raw)
    assert out is not None
    return out


class PlainTextPassthroughTests(unittest.TestCase):
    """Text with no markup MUST come back identical — no whitespace reflow, no unescaping."""

    def test_none_and_empty_unchanged(self):
        self.assertIsNone(plain_text(None))
        self.assertEqual(plain_text(""), "")
        self.assertEqual(plain_text("   \n  "), "   \n  ")

    def test_bare_less_than_is_not_markup(self):
        tweet = "the trick is if a < b then swap; also 3<4 and x <- y"
        self.assertEqual(plain_text(tweet), tweet)

    def test_multiline_transcript_keeps_double_spaces_and_blank_lines(self):
        transcript = (
            "so  what we did here\n"
            "\n"
            "\n"
            "was  measure the latency   \n"
            "and it was fine\n"
        )
        self.assertEqual(plain_text(transcript), transcript)

    def test_plain_ampersand_entity_text_not_unescaped(self):
        # No tag opener anywhere -> the fast path must not touch entity-looking prose.
        s = "we shipped A &amp; B"
        self.assertEqual(plain_text(s), s)

    def test_prompt_xml_prose_is_not_markup(self):
        # Real stored bodies (saved tweets, GitHub READMEs): the author's own pseudo-tags.
        for prose in (
            "<phase_1 name=\"excavate\">\ndo  the thing\n</phase_1>",
            "run: attest --out <file-path of downloaded artifact>",
            "<global_constraints>\nno  network\n</global_constraints>",
            "mail  <someone@example.com> for access",
        ):
            self.assertEqual(plain_text(prose), prose)

    def test_unknown_tag_names_survive_a_real_html_body(self):
        # An <article_plan> must not be eaten as the HTML <article> element.
        out = plain_text("<p>lead</p><article_plan>keep  me</article_plan>")
        assert out is not None
        self.assertIn("<article_plan>", out)
        self.assertIn("</article_plan>", out)
        self.assertNotIn("<p>", out)


class PlainTextStrippingTests(unittest.TestCase):
    def test_svg_block_removed_wholesale(self):
        raw = (
            "<p>Intro paragraph.</p>\n"
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">\n'
            '  <g><path d="M0 0 L10 10 Z"/>\n'
            "  <text>SECRET_LABEL</text></g>\n"
            "</svg>\n"
            "<p>Outro paragraph.</p>"
        )
        out = _plain(raw)
        self.assertNotIn("SECRET_LABEL", out)
        self.assertNotIn("M0 0 L10 10 Z", out)
        self.assertNotIn("viewBox", out)
        self.assertIn("Intro paragraph.", out)
        self.assertIn("Outro paragraph.", out)

    def test_script_and_style_contents_removed(self):
        raw = (
            "<div>Body copy.</div>"
            "<script>var leak = 1; alert('nope');</script>"
            "<style>.cls { color: #fff }</style>"
        )
        out = _plain(raw)
        self.assertIn("Body copy.", out)
        for gone in ("var leak", "alert", "color: #fff", ".cls"):
            self.assertNotIn(gone, out)

    def test_entities_unescaped(self):
        out = _plain("<p>path&#x2F;to&#x2F;file &amp; a &quot;quote&quot;</p>")
        self.assertEqual(out, 'path/to/file & a "quote"')

    def test_paragraph_and_br_boundaries_become_newlines(self):
        out = _plain("<p>first</p><p>second</p>")
        self.assertEqual(out, "first\nsecond")
        # The failure mode this guards: "firstsecond" as one joined word.
        self.assertNotIn("firstsecond", out)
        self.assertEqual(_plain("line one<br>line two<br/>line three"),
                         "line one\nline two\nline three")

    def test_inline_tag_becomes_a_space_not_a_join(self):
        out = _plain("a<b>c")
        self.assertNotIn("ac", out)
        self.assertEqual(out, "a c")

    def test_blank_line_runs_collapsed_to_one(self):
        out = _plain("<p>a</p>\n\n\n\n<p>b</p>")
        self.assertEqual(out, "a\n\nb")

    def test_html_comment_contents_removed(self):
        out = _plain("<p>visible</p><!-- tracking pixel id=99 -->")
        self.assertEqual(out, "visible")


class PlainTextRobustnessTests(unittest.TestCase):
    def test_unclosed_svg_drops_to_end_of_string(self):
        out = _plain('<p>lead</p><svg viewBox="0 0 1 1"><path d="M0 0 L1 1')
        self.assertEqual(out, "lead")

    def test_unclosed_paragraph_does_not_raise(self):
        self.assertEqual(_plain("<p>text"), "text")

    def test_truncated_tag_opener_does_not_raise(self):
        for bad in ("<svg", "</", "<!", "<p", "<div class=\"x", "<<<>>>", "<a href='x'>y</a"):
            self.assertIsInstance(_plain(bad), str)

    def test_self_closing_svg_leaves_following_prose(self):
        out = _plain("<p>before</p><svg/><p>after</p>")
        self.assertIn("before", out)
        self.assertIn("after", out)


class PlainTextFixpointTests(unittest.TestCase):
    """Plain-text conversion may run again over stored text, so a second pass MUST be a no-op."""

    def test_escaped_script_in_prose_is_not_unescaped_into_a_tag(self):
        # The feed escaped the tag because it MEANS the word. Unescape it to a live <script>
        # and the next pass eats the rest of the article.
        out = _plain("<p>uses the &lt;script type=&quot;text/babel&quot;&gt; trick</p>"
                     "<p>and here is the rest of the article</p>")
        self.assertIn("script", out)
        self.assertIn("the rest of the article", out)
        self.assertEqual(_plain(out), out)

    def test_second_pass_is_a_noop(self):
        for raw in (
            "<p>a</p><svg><path d='M0 0'/></svg><p>b</p>",
            "<div>x &amp;lt;p&amp;gt; y</div>",
            "<p>&lt;style&gt; is a tag name</p><p>keep this</p>",
            "a<b>c</b> &#x2F; d<br>e",
        ):
            once = _plain(raw)
            self.assertEqual(_plain(once), once, f"not a fixpoint: {raw!r}")


class PlainTextRealisticSizeTests(unittest.TestCase):
    def test_mostly_svg_body_shrinks_by_over_90_percent(self):
        # ~24k of prose wrapped in inline SVG bulk.
        prose = "<p>Nitro Enclaves attest to KMS via a signed document.</p>\n" * 300
        blob = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600">'
            + '<path d="M0 0 L800 600 Z" stroke-width="1.5" fill="none"/>' * 400
            + "<text>diagram label</text></svg>\n"
        ) * 13
        raw = prose + blob
        out = _plain(raw)
        self.assertLess(len(out), len(raw) * 0.10)
        self.assertIn("Nitro Enclaves attest to KMS", out)
        self.assertNotIn("stroke-width", out)
        self.assertNotIn("diagram label", out)


if __name__ == "__main__":
    unittest.main()
