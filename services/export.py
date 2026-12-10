"""Manuscript export (after Writingway's exporter)."""

from __future__ import annotations

from html import escape
from io import BytesIO
import re
from typing import Any

from ebooklib import epub


def _heading(chapter: Any) -> str:
    return f"Chapter {chapter.number}: {chapter.title or 'Untitled'}"


def export_filename(title: str, chapters: list[Any], extension: str) -> str:
    """A name that is easy to find among a phone's files."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-")[:60] or "story"
    first, last = chapters[0].number, chapters[-1].number
    span = f"ch{first}" if first == last else f"ch{first}-{last}"
    return f"{slug}-{span}.{extension}"


def to_markdown(title: str, chapters: list[Any]) -> bytes:
    parts = [f"# {title}"]
    parts.extend(f"## {_heading(chapter)}\n\n{chapter.text.strip()}" for chapter in chapters)
    return ("\n\n".join(parts) + "\n").encode("utf-8")


def to_epub(story_id: int, title: str, chapters: list[Any]) -> bytes:
    book = epub.EpubBook()
    book.set_identifier(f"ai-novel-story-{story_id}")
    book.set_title(title)
    book.set_language("en")
    items = []
    for chapter in chapters:
        item = epub.EpubHtml(title=_heading(chapter), file_name=f"chapter_{chapter.number}.xhtml")
        paragraphs = "".join(
            f"<p>{escape(part.strip())}</p>"
            for part in re.split(r"\n\s*\n", chapter.text)
            if part.strip()
        )
        item.content = f"<h2>{escape(_heading(chapter))}</h2>{paragraphs}"
        book.add_item(item)
        items.append(item)
    book.toc = items
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *items]
    buffer = BytesIO()
    epub.write_epub(buffer, book)
    return buffer.getvalue()
