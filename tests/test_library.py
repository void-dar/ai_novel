"""Compendium locking, prose checks, and manuscript export."""

import unittest
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

from ai_novel.services.compendium import LOCK, _clean
from ai_novel.services.export import export_filename, to_epub, to_markdown
from ai_novel.services.generation.publication import _apply_entity_update
from ai_novel.services.prose_check import check_prose

CHAPTER = SimpleNamespace(number=1, title="Gate <1>", text="One.\n\nTwo & three.")


class LibraryTests(unittest.TestCase):
    def test_locked_entry_is_not_overwritten_by_a_later_chapter(self):
        row = SimpleNamespace(description="author's", history=[LOCK])
        _apply_entity_update(row, {"description": "model's"}, SimpleNamespace(id=1, number=2))
        self.assertEqual(row.description, "author's")

    def test_entry_values_are_validated(self):
        self.assertEqual(_clean("character", {"name": " Mira ", "age": "20"})["age"], 20)
        self.assertEqual(_clean("faction", {"name": "X"})["type"], "group")
        for bad in ({"name": ""}, {"name": "X", "story_id": 2}):
            with self.assertRaises(ValueError):
                _clean("character", bad)

    def test_prose_check_reports_stock_phrases_and_repeated_openings(self):
        report = check_prose("Her breath hitched at once. " * 3)
        self.assertEqual(report["stock_phrases"], {"breath hitched": 3})
        self.assertEqual(report["repeated_openers"], {"her breath": 3})

    def test_export_name_shows_story_and_chapter_range(self):
        last = SimpleNamespace(number=5)
        self.assertEqual(export_filename("The Gate: II", [CHAPTER, last], "epub"), "The-Gate-II-ch1-5.epub")
        self.assertEqual(export_filename("☆", [CHAPTER], "md"), "story-ch1.md")

    def test_exports_escape_text_and_keep_paragraphs(self):
        self.assertIn(b"## Chapter 1: Gate <1>", to_markdown("T", [CHAPTER]))
        with ZipFile(BytesIO(to_epub(1, "T", [CHAPTER]))) as archive:
            page = archive.read("EPUB/chapter_1.xhtml").decode()
        self.assertIn("<p>Two &amp; three.</p>", page)


if __name__ == "__main__":
    unittest.main()
