"""Persistence for the style-reference library (ingested epubs, prose inspiration only)."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import func, or_
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ..models.main import ReferenceBook, ReferenceChunk, Story
from .epub_ingest import parse_epub

logger = logging.getLogger(__name__)

BOOK_FOLDER = Path(__file__).resolve().parents[1] / "epub-data"


async def sync_book_folder(session_factory, folder: Path = BOOK_FOLDER) -> int:
    """Load every epub in ``folder`` that is not in the library yet."""
    files = sorted(folder.glob("*.epub")) if folder.is_dir() else []
    if not files:
        return 0
    async with session_factory() as session:
        result = await session.exec(select(ReferenceBook.source_filename))
        known = set(result.all())
    added = 0
    for path in files:
        if path.name in known:
            continue
        # One unreadable book must not stop the app or the other books.
        try:
            async with session_factory() as session:
                await ingest_epub(session, data=path.read_bytes(), filename=path.name)
            added += 1
        except Exception:
            logger.exception("Could not load reference book %s", path.name)
    return added


async def ingest_epub(
    session: AsyncSession,
    *,
    data: bytes,
    filename: str,
    title_override: str | None = None,
    story_id: int | None = None,
) -> tuple[ReferenceBook, int]:
    if story_id is not None:
        story = await session.get(Story, story_id)
        if story is None:
            raise ValueError("Story not found")

    parsed = parse_epub(data, fallback_title=title_override or filename)
    async with session.begin():
        book = ReferenceBook(
            title=title_override or parsed.title,
            author=parsed.author,
            source_filename=filename,
            story_id=story_id,
        )
        session.add(book)
        await session.flush()
        for number, chunk in enumerate(parsed.chunks):
            session.add(
                ReferenceChunk(reference_book_id=book.id, chunk_number=number, text=chunk)
            )
    return book, len(parsed.chunks)


async def list_reference_books(
    session: AsyncSession, *, story_id: int | None = None
) -> list[tuple[ReferenceBook, int]]:
    statement = (
        select(ReferenceBook, func.count(ReferenceChunk.id))
        .join(ReferenceChunk, ReferenceChunk.reference_book_id == ReferenceBook.id, isouter=True)
        .group_by(ReferenceBook.id)
        .order_by(ReferenceBook.id)
    )
    if story_id is not None:
        statement = statement.where(
            or_(ReferenceBook.story_id.is_(None), ReferenceBook.story_id == story_id)
        )
    result = await session.exec(statement)
    return [(book, count) for book, count in result.all()]


async def delete_reference_book(session: AsyncSession, book_id: int) -> bool:
    async with session.begin():
        book = await session.get(ReferenceBook, book_id)
        if book is None:
            return False
        chunk_result = await session.exec(
            select(ReferenceChunk).where(ReferenceChunk.reference_book_id == book_id)
        )
        for chunk in chunk_result.all():
            await session.delete(chunk)
        await session.delete(book)
    return True
