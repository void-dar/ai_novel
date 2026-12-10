"""Editing a published chapter, keeping its retrieval chunks in sync."""

from __future__ import annotations

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ..models.main import (
    Ability,
    Chapter,
    ChapterAppearance,
    ChapterChunk,
    Character,
    Faction,
    Location,
    PowerSystem,
    Species,
)
from .chunker import chunk_text

# Entity tables extracted from chapter analysis (see ChapterAnalysis.proposed_*
# in services/generation/pipeline.py); every one of them carries an optional
# story_id and is fed verbatim into every future prompt's <accepted_context>
# (see _accepted_context in services/generation/prompts.py).
# Abilities first: they point at characters and power systems.
_ENTITY_MODELS = (Ability, Character, Faction, Location, PowerSystem, Species)


async def update_chapter(
    session: AsyncSession,
    story_id: int,
    chapter_id: int,
    *,
    title: str,
    text: str,
) -> Chapter | None:
    """Edit a published chapter's title/text and re-chunk it for retrieval.

    The chapter's ChapterChunk rows feed future chapters' accepted-context
    retrieval; leaving them stale after an edit would let later chapters be
    written against text that no longer matches what a reader actually sees.
    """
    async with session.begin():
        result = await session.exec(
            select(Chapter).where(Chapter.id == chapter_id).with_for_update()
        )
        chapter = result.first()
        if chapter is None or chapter.story_id != story_id:
            return None
        chapter.title = title
        chapter.text = text
        session.add(chapter)

        chunk_result = await session.exec(
            select(ChapterChunk).where(ChapterChunk.chapter_id == chapter_id)
        )
        for chunk in chunk_result.all():
            await session.delete(chunk)
        for number, piece in enumerate(chunk_text(text, max_words=200)):
            session.add(
                ChapterChunk(
                    story_id=story_id,
                    chapter_id=chapter_id,
                    chunk_number=number,
                    text=piece,
                    universe_id=chapter.universe_id,
                )
            )
    return chapter


async def discard_chapters_from(
    session: AsyncSession, story_id: int, from_number: int
) -> list[int]:
    """Permanently delete published chapters numbered >= ``from_number``.

    For rolling back a story that got stuck (e.g. a run-on plot repeating
    itself across many consecutive chapters): the next generated chapter
    will be renumbered to ``from_number`` automatically, since publication
    numbers chapters as ``max(existing) + 1``.

    Production incident: discarding chapters 1-10 for a full restart (a new
    premise/opening) left every Character/Faction/Location/PowerSystem/
    Species row extracted from those chapters in place. Every one of those
    rows is fed into *every subsequent prompt* as an already-established
    fact (see _accepted_context in services/generation/prompts.py), so the
    "fresh start" kept reading, verbatim, that the protagonist "orchestrates
    a dark ritual" from a premise the restart was specifically meant to
    remove -- the new chapters weren't hallucinating that, they were
    correctly using contaminated context. When ``from_number`` is 1, this is
    a full restart of the story's world, not a partial rewind, so every
    extracted entity is discarded along with the chapters.
    """
    async with session.begin():
        result = await session.exec(
            select(Chapter)
            .where(Chapter.story_id == story_id, Chapter.number >= from_number)
            .with_for_update()
        )
        chapters = result.all()
        discarded_ids = [chapter.id for chapter in chapters]
        for chapter in chapters:
            appearance_result = await session.exec(
                select(ChapterAppearance).where(ChapterAppearance.chapter_id == chapter.id)
            )
            for appearance in appearance_result.all():
                await session.delete(appearance)
            chunk_result = await session.exec(
                select(ChapterChunk).where(ChapterChunk.chapter_id == chapter.id)
            )
            for chunk in chunk_result.all():
                await session.delete(chunk)
            await session.delete(chapter)
        if from_number <= 1:
            for model in _ENTITY_MODELS:
                entity_result = await session.exec(
                    select(model).where(model.story_id == story_id)
                )
                for entity in entity_result.all():
                    await session.delete(entity)
    return discarded_ids
