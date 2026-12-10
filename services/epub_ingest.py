"""Parse an uploaded epub into plain-text chunks for the style-reference library.

Ingested books are prose-style inspiration only: nothing extracted here is
treated as story canon, and callers must never surface it as fact about any
particular story.
"""

from __future__ import annotations

from dataclasses import dataclass
import io

import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub

from .chunker import chunk_text

MIN_CHUNK_WORDS = 60
CHUNK_MAX_WORDS = 350
MAX_CHUNKS_PER_BOOK = 400


class EpubParseError(ValueError):
    """The supplied file could not be parsed as a usable epub."""


@dataclass(frozen=True)
class ParsedBook:
    title: str
    author: str | None
    chunks: tuple[str, ...]


def parse_epub(data: bytes, *, fallback_title: str) -> ParsedBook:
    """Extract a title, optional author, and bounded prose chunks from epub bytes."""
    try:
        book = epub.read_epub(io.BytesIO(data), options={"ignore_ncx": True})
    except Exception as exc:  # ebooklib/lxml raise assorted exception types
        raise EpubParseError("Could not parse the uploaded file as an epub") from exc

    title = _first_metadata(book, "title") or fallback_title
    author = _first_metadata(book, "creator")
    if author is not None and author.strip().lower() in {"", "null", "unknown"}:
        author = None

    paragraphs: list[str] = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        text = " ".join(text.split())
        if text:
            paragraphs.append(text)
    full_text = "\n\n".join(paragraphs)

    chunks = [
        chunk
        for chunk in chunk_text(full_text, max_words=CHUNK_MAX_WORDS)
        if len(chunk.split()) >= MIN_CHUNK_WORDS
    ][:MAX_CHUNKS_PER_BOOK]
    if not chunks:
        raise EpubParseError("No usable prose text found in the uploaded epub")

    return ParsedBook(title=title.strip() or fallback_title, author=author, chunks=tuple(chunks))


def _first_metadata(book: "epub.EpubBook", name: str) -> str | None:
    values = book.get_metadata("DC", name)
    if not values:
        return None
    value = values[0][0]
    return value.strip() if isinstance(value, str) and value.strip() else None
