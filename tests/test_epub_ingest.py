"""Epub parsing/chunking contracts for the style-reference ingestion pipeline."""

import io
import unittest

from ebooklib import epub

from ai_novel.services.epub_ingest import (
    CHUNK_MAX_WORDS,
    EpubParseError,
    MIN_CHUNK_WORDS,
    parse_epub,
)


def _build_epub(*, title="Tiny Test Novel", author="Jane Doe", word_count=500, chapters=1):
    book = epub.EpubBook()
    book.set_identifier("test-id")
    book.set_title(title)
    if author:
        book.add_author(author)

    items = []
    for index in range(chapters):
        item = epub.EpubHtml(
            title=f"Chapter {index + 1}", file_name=f"chap{index}.xhtml", lang="en"
        )
        item.content = (
            f"<html><body><p>{' '.join([f'word{index}'] * word_count)}</p></body></html>"
        )
        book.add_item(item)
        items.append(item)

    book.toc = tuple(epub.Link(item.file_name, item.title, item.file_name) for item in items)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *items]

    buf = io.BytesIO()
    epub.write_epub(buf, book)
    return buf.getvalue()


class EpubIngestTests(unittest.TestCase):
    def test_parses_title_author_and_chunks_prose_into_the_word_budget(self):
        data = _build_epub(word_count=CHUNK_MAX_WORDS * 2)
        result = parse_epub(data, fallback_title="fallback")

        self.assertEqual(result.title, "Tiny Test Novel")
        self.assertEqual(result.author, "Jane Doe")
        self.assertTrue(result.chunks)
        for chunk in result.chunks:
            self.assertLessEqual(len(chunk.split()), CHUNK_MAX_WORDS)
            self.assertGreaterEqual(len(chunk.split()), MIN_CHUNK_WORDS)

    def test_missing_title_falls_back_and_missing_author_is_none(self):
        book = epub.EpubBook()
        book.set_identifier("no-metadata")
        item = epub.EpubHtml(title="Chapter 1", file_name="chap0.xhtml", lang="en")
        item.content = f"<html><body><p>{' '.join(['word'] * 200)}</p></body></html>"
        book.add_item(item)
        book.toc = (epub.Link("chap0.xhtml", "Chapter 1", "chap0"),)
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav", item]
        buf = io.BytesIO()
        epub.write_epub(buf, book)

        result = parse_epub(buf.getvalue(), fallback_title="Fallback Title")

        self.assertEqual(result.title, "Fallback Title")
        self.assertIsNone(result.author)

    def test_book_with_too_little_total_prose_is_rejected(self):
        data = _build_epub(word_count=5)

        with self.assertRaises(EpubParseError):
            parse_epub(data, fallback_title="fallback")

    def test_unparsable_bytes_raise_a_typed_error(self):
        with self.assertRaises(EpubParseError):
            parse_epub(b"this is not an epub file", fallback_title="fallback")

    def test_chunk_count_is_capped_for_very_long_books(self):
        data = _build_epub(word_count=CHUNK_MAX_WORDS * 500, chapters=1)

        result = parse_epub(data, fallback_title="fallback")

        self.assertLessEqual(len(result.chunks), 400)


if __name__ == "__main__":
    unittest.main()
