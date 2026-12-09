"""Controlled vocabularies: general-purpose defaults, per-section override and strict validation."""

import json
import tempfile
import unittest
from pathlib import Path

from intel import vocabulary as voc


def _topic(slug, *, pushes=True, mirror=True):
    return {"slug": slug, "description": f"{slug} news", "pushes": pushes, "mirror_urgent": mirror}


class VocabularyLoaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "vocabulary.json"

    def load(self, data):
        self.path.write_text(json.dumps(data) if not isinstance(data, str) else data,
                             encoding="utf-8")
        return voc.load_vocabulary(self.path)

    def test_missing_file_means_the_general_purpose_defaults(self):
        loaded = voc.load_vocabulary(self.path)
        self.assertEqual(loaded, voc.Vocabulary(
            tags=voc.DEFAULT_TAGS,
            result_domains=voc.DEFAULT_RESULT_DOMAINS,
            library_shelves=voc.DEFAULT_LIBRARY_SHELVES,
            filing_categories=voc.DEFAULT_FILING_CATEGORIES,
            telegram_topics=voc.DEFAULT_TELEGRAM_TOPICS,
        ))
        self.assertIn("general", {d.slug for d in loaded.result_domains})
        self.assertIn(voc.GENERAL_TOPIC, {t.slug for t in loaded.telegram_topics})
        shelves = {s.slug for s in loaded.library_shelves}
        self.assertTrue(all(c.shelf in shelves for c in loaded.filing_categories))
        self.assertEqual(self.load({"_comment": "only a note"}), loaded)

    def test_a_section_replaces_its_default_wholesale_and_others_stay(self):
        loaded = self.load({
            "tags": [{"slug": "gardening", "description": "plants and soil"}],
            "telegram_topics": [_topic("general"), _topic("garden", pushes=False)],
        })
        self.assertEqual(loaded.tags, (voc.Tag("gardening", "plants and soil"),))
        self.assertEqual([t.slug for t in loaded.telegram_topics], ["general", "garden"])
        self.assertEqual(loaded.telegram_topics[1],
                         voc.TelegramTopic("garden", "garden news", False, True))
        self.assertEqual(loaded.result_domains, voc.DEFAULT_RESULT_DOMAINS)
        self.assertEqual(loaded.library_shelves, voc.DEFAULT_LIBRARY_SHELVES)
        self.assertEqual(loaded.filing_categories, voc.DEFAULT_FILING_CATEGORIES)

    def test_filing_categories_must_name_a_configured_shelf(self):
        shelves = [{"slug": "notes", "title": "Notes"}]
        loaded = self.load({
            "library_shelves": shelves,
            "filing_categories": [{"name": "Anything", "shelf": "notes", "description": "d"}],
        })
        self.assertEqual(loaded.filing_categories, (voc.FilingCategory("Anything", "notes", "d"),))
        # Default categories are checked against replaced shelves too, so a half edit fails loudly.
        with self.assertRaisesRegex(ValueError, "default filing_categories.*not a library_shelves"):
            self.load({"library_shelves": shelves})

    def test_validation_errors_name_the_problem(self):
        domains = [{"slug": "ai", "title": "AI", "description": "d"}]
        cases = {
            "not json": ("{", "cannot read vocabulary"),
            "not an object": ([], "expected a JSON object"),
            "unknown section": ({"colours": []}, "unknown sections"),
            "empty section": ({"tags": []}, "non-empty JSON array"),
            "entry not an object": ({"tags": ["ai"]}, "must be an object"),
            "missing general domain": ({"result_domains": domains}, "'general' domain"),
            "missing general topic": ({"telegram_topics": [_topic("tech")]}, "'general' topic"),
            "reserved urgent topic": ({"telegram_topics": [_topic("general"), _topic("urgent")]},
                                      "'urgent' is a reserved topic"),
            "reserved errors topic": ({"telegram_topics": [_topic("general"), _topic("errors")]},
                                      "'errors' is a reserved topic"),
            "reserved all shelf": ({"library_shelves": [{"slug": "all", "title": "All"}]},
                                   "'all' is reserved"),
            "duplicate slug": ({"tags": [{"slug": "ai", "description": "a"},
                                         {"slug": "ai", "description": "b"}]}, "duplicate value"),
            "invalid tag slug": ({"tags": [{"slug": "AI_Tools", "description": "d"}]},
                                 "invalid slug"),
            "extra key": ({"tags": [{"slug": "ai", "description": "d", "extra": 1}]},
                          "keys must be exactly"),
            "outer whitespace": ({"tags": [{"slug": "ai", "description": " d"}]},
                                 "without outer whitespace"),
            "flag not boolean": ({"telegram_topics": [{**_topic("general"), "pushes": "yes"}]},
                                 "'pushes' must be true or false"),
        }
        for name, (data, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self.load(data)


class LoadedVocabularyTests(unittest.TestCase):
    def test_consumers_render_from_the_one_loaded_vocabulary(self):
        from intel import filing, schema, tags, telegram_delivery, topic_push

        self.assertEqual(tags.TAG_VOCABULARY, tuple(t.slug for t in voc.VOCABULARY.tags))
        self.assertEqual(schema.RESULT_DOMAINS,
                         tuple(d.slug for d in voc.VOCABULARY.result_domains))
        self.assertEqual(filing.FILING_CATEGORIES,
                         tuple(c.name for c in voc.VOCABULARY.filing_categories))
        self.assertEqual(topic_push.HOME_TOPICS,
                         tuple(t.slug for t in voc.VOCABULARY.telegram_topics))
        self.assertEqual(telegram_delivery.TOPICS[:2], voc.RESERVED_TELEGRAM_TOPICS)
        self.assertEqual(telegram_delivery.TOPICS[-1], voc.GENERAL_TOPIC)


if __name__ == "__main__":
    unittest.main()
