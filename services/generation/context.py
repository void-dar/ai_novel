"""Story-scoped, bounded context from accepted story data only."""

from __future__ import annotations

import re
from dataclasses import dataclass
import json
from typing import Any, Iterable

from sqlalchemy import case
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ...models.main import (
    Ability,
    Chapter,
    ChapterAppearance,
    ChapterChunk,
    Character,
    Faction,
    Location,
    NovelSpecification,
    PowerSystem,
    ReferenceBook,
    ReferenceChunk,
    Species,
    Story,
)


MAX_ACCEPTED_CHAPTERS = 10
MAX_ENTITIES_PER_TYPE = 50
MAX_APPEARANCES = 200
MAX_CHUNKS = 100
DEFAULT_TEXT_BUDGET = 24_000
FULL_CHAPTERS = 5
SPECIFICATION_MAX_CHARS = 8_000
ENTITY_FIELD_MAX_CHARS = 500
ENTITY_TEXT_BUDGET = 12_000
SUMMARY_MAX_CHARS = 1_500
MAX_STYLE_EXCERPTS = 8
STYLE_EXCERPT_TEXT_BUDGET = 6_000


class StoryContextNotFound(ValueError):
    """The requested story does not exist."""


class SpecificationNotFound(ValueError):
    """The requested story has no specification to guide generation."""


@dataclass(frozen=True)
class SourceRef:
    source_type: str
    source_id: int


@dataclass(frozen=True)
class AcceptedChapter:
    id: int
    number: int
    title: str | None
    summary: str | None
    text: str


@dataclass(frozen=True)
class StoryEntity:
    entity_type: str
    id: int
    fields: dict[str, Any]


@dataclass(frozen=True)
class AcceptedChunk:
    id: int
    chapter_id: int
    chunk_number: int
    text: str


@dataclass(frozen=True)
class AcceptedAppearance:
    id: int
    chapter_id: int
    character_id: int
    role_in_chapter: str | None


@dataclass(frozen=True)
class ContextBundle:
    story_id: int
    story_name: str
    specification_id: int
    specification: dict[str, Any]
    chapters: tuple[AcceptedChapter, ...]
    entities: tuple[StoryEntity, ...]
    appearances: tuple[AcceptedAppearance, ...]
    chunks: tuple[AcceptedChunk, ...]
    sources: tuple[SourceRef, ...]
    style_excerpts: tuple[str, ...] = ()
    # (number, whole text) of recent chapters, oldest first: only the slip check
    # reads these, so they are not squeezed into the prompt text budget.
    full_chapters: tuple[tuple[int, str], ...] = ()
    relationships: tuple[dict[str, Any], ...] = ()


async def build_story_context(
    session: AsyncSession,
    story_id: int,
    *,
    text_budget: int = DEFAULT_TEXT_BUDGET,
    retrieval_query: str | None = None,
    reranker: Any | None = None,
    before_rerank_call: Any | None = None,
    include_style_reference: bool = False,
    reference_book_id: int | None = None,
) -> ContextBundle:
    """Load bounded, deterministic context owned by ``story_id``.

    Chapter rows with a matching story id are the accepted chapter record: draft
    text is stored separately in ChapterDraft and is never queried here. Existing
    chunks are admitted only when both their story id and chapter id match those
    accepted chapters. An optional bounded reranker can reorder those chunks;
    when absent or unusable, deterministic recent chunks are used.
    """
    if (
        isinstance(text_budget, bool)
        or not isinstance(text_budget, int)
        or text_budget < 0
    ):
        raise ValueError("text_budget must be a non-negative integer")
    text_budget = min(text_budget, DEFAULT_TEXT_BUDGET)

    story_result = await session.exec(select(Story).where(Story.id == story_id))
    story = next(
        (row for row in story_result.all() if row.id == story_id),
        None,
    )
    if story is None:
        raise StoryContextNotFound(f"Story {story_id} does not exist")

    specification_result = await session.exec(
        select(NovelSpecification).where(NovelSpecification.story_id == story_id)
    )
    specification_row = next(
        (
            row
            for row in specification_result.all()
            if row.story_id == story_id and row.id is not None
        ),
        None,
    )
    if specification_row is None:
        raise SpecificationNotFound(f"Story {story_id} has no specification")

    specification = _clip_json_value(
        specification_row.data or {}, SPECIFICATION_MAX_CHARS
    )
    chapter_result = await session.exec(
        select(Chapter)
        .where(Chapter.story_id == story_id)
        .order_by(Chapter.number.desc(), Chapter.id.desc())
        .limit(MAX_ACCEPTED_CHAPTERS)
    )
    # Explicitly validate ownership too, so a faulty test double or an unusual
    # adapter cannot accidentally admit rows that did not satisfy the SQL filter.
    recent_rows = [
        row
        for row in chapter_result.all()
        if row.story_id == story_id and row.id is not None
    ]
    recent_rows.sort(key=lambda row: (row.number, row.id), reverse=True)
    recent_rows = recent_rows[:MAX_ACCEPTED_CHAPTERS]
    accepted_chapter_ids = {row.id for row in recent_rows}

    chunk_rows: Iterable[ChapterChunk] = ()
    if accepted_chapter_ids:
        recent_chapter_order = {
            row.id: position for position, row in enumerate(recent_rows)
        }
        chunk_result = await session.exec(
            select(ChapterChunk)
            .where(
                ChapterChunk.story_id == story_id,
                ChapterChunk.chapter_id.in_(accepted_chapter_ids),
            )
            .order_by(
                case(
                    recent_chapter_order,
                    value=ChapterChunk.chapter_id,
                    else_=len(recent_chapter_order),
                ),
                ChapterChunk.chunk_number,
                ChapterChunk.id,
            )
            .limit(MAX_CHUNKS)
        )
        chunk_rows = chunk_result.all()
    safe_chunks = [
        row
        for row in chunk_rows
        if row.story_id == story_id
        and row.chapter_id in accepted_chapter_ids
        and row.id is not None
    ]
    safe_chunks = safe_chunks[:MAX_CHUNKS]

    has_chapter_text = any(
        (row.summary or "") or (row.text or "") for row in recent_rows
    )
    chapter_text_budget = text_budget
    chunk_text_budget = 0
    if safe_chunks:
        if has_chapter_text:
            # Share the bounded text budget between prose and retrieved chunks so
            # long chapter text cannot starve retrieval. Odd characters go to chunks.
            chapter_text_budget = text_budget // 2
            chunk_text_budget = text_budget - chapter_text_budget
        else:
            chapter_text_budget = 0
            chunk_text_budget = text_budget

    # Summaries are cheap and carry the long-range plot, so every chapter gets
    # its summary before any full text is spent. Text is kept from the END:
    # a new chapter continues from where the last one stopped, not from how
    # it opened.
    chapter_remaining = chapter_text_budget
    summaries: dict[int, str] = {}
    for row in recent_rows:
        summaries[row.id], chapter_remaining = _take_text(
            (row.summary or "")[:SUMMARY_MAX_CHARS], chapter_remaining
        )
    bounded_chapters: list[AcceptedChapter] = []
    for row in recent_rows:
        text = _take_tail(row.text or "", chapter_remaining)
        chapter_remaining -= len(text)
        if not text and not summaries[row.id] and chapter_remaining <= 0:
            continue
        bounded_chapters.append(
            AcceptedChapter(
                id=row.id,
                number=row.number,
                title=_clip_string(row.title, 500),
                summary=summaries[row.id] or None,
                text=text,
            )
        )
    bounded_chapters.sort(key=lambda chapter: (chapter.number, chapter.id))

    entity_specs: tuple[tuple[type, str, tuple[str, ...]], ...] = (
        (Character, "character", ("name", "role", "race", "power_level", "age", "pronoun", "description")),
        (Faction, "faction", ("name", "type", "realm", "description", "meta_info")),
        (Location, "location", ("name", "type", "description", "meta_info")),
        (PowerSystem, "power_system", ("name", "description", "stage_order", "meta_info")),
        (Species, "species", ("name", "traits", "description", "meta_info")),
        (Ability, "ability", ("name", "description")),
    )
    entities: list[StoryEntity] = []
    entity_text_remaining = ENTITY_TEXT_BUDGET
    for model, entity_type, field_names in entity_specs:
        result = await session.exec(
            select(model)
            .where(model.story_id == story_id)
            .order_by(model.id)
            .limit(MAX_ENTITIES_PER_TYPE)
        )
        rows = [
            row
            for row in result.all()
            if row.story_id == story_id and row.id is not None
        ]
        rows.sort(key=lambda row: row.id)
        for row in rows[:MAX_ENTITIES_PER_TYPE]:
            fields: dict[str, Any] = {}
            for key in field_names:
                value = getattr(row, key, None)
                if value is not None:
                    bounded_value = _bounded_entity_value(value, entity_text_remaining)
                    fields[key] = bounded_value
                    entity_text_remaining = max(
                        0,
                        entity_text_remaining - len(_stable_json(bounded_value)),
                    )
            entities.append(StoryEntity(entity_type, row.id, fields))

    character_ids = {
        entity.id for entity in entities if entity.entity_type == "character"
    }
    appearances: list[AcceptedAppearance] = []
    if accepted_chapter_ids and character_ids:
        appearance_result = await session.exec(
            select(ChapterAppearance)
            .where(
                ChapterAppearance.story_id == story_id,
                ChapterAppearance.chapter_id.in_(accepted_chapter_ids),
                ChapterAppearance.character_id.in_(character_ids),
            )
            .order_by(ChapterAppearance.chapter_id, ChapterAppearance.character_id, ChapterAppearance.id)
            .limit(MAX_APPEARANCES)
        )
        appearance_rows = [
            row
            for row in appearance_result.all()
            if row.story_id == story_id
            and row.chapter_id in accepted_chapter_ids
            and row.character_id in character_ids
            and row.id is not None
        ]
        appearance_rows.sort(
            key=lambda row: (row.chapter_id, row.character_id, row.id)
        )
        appearances = [
            AcceptedAppearance(
                row.id,
                row.chapter_id,
                row.character_id,
                _clip_string(row.role_in_chapter, 500),
            )
            for row in appearance_rows[:MAX_APPEARANCES]
        ]

    chapter_numbers = {row.id: row.number for row in recent_rows}
    safe_chunks.sort(
        key=lambda row: (
            -chapter_numbers[row.chapter_id],
            row.chunk_number,
            row.id,
        )
    )
    safe_chunks = safe_chunks[:MAX_CHUNKS]
    ranked_chunks = safe_chunks
    if safe_chunks and chunk_text_budget > 0 and reranker is not None:
        from .reranker import rerank_chunks

        # Only the first bounded slice is sent to the model. Keep additional
        # eligible chunks in the deterministic recent order after that slice.
        rerank_candidates = safe_chunks[:20]

        query = (
            retrieval_query
            if isinstance(retrieval_query, str) and retrieval_query.strip()
            else _stable_json(specification)
        )
        ranked_ids = await rerank_chunks(
            reranker,
            query,
            [
                {
                    "id": row.id,
                    "chapter_number": chapter_numbers[row.chapter_id],
                    "chunk_number": row.chunk_number,
                    "text": row.text or "",
                }
                for row in rerank_candidates
            ],
            before_call=before_rerank_call,
        )
        if ranked_ids is not None:
            rank = {chunk_id: position for position, chunk_id in enumerate(ranked_ids)}
            rerank_count = len(rank)
            reranked = sorted(
                rerank_candidates,
                key=lambda row: rank.get(row.id, rerank_count),
            )
            ranked_ids_set = set(rank)
            ranked_chunks = reranked + [
                row for row in safe_chunks[20:] if row.id not in ranked_ids_set
            ]
    chunks: list[AcceptedChunk] = []
    chunk_remaining = chunk_text_budget
    for row in ranked_chunks:
        chunk_text, next_remaining = _take_text(row.text or "", chunk_remaining)
        if chunk_text:
            chunks.append(
                AcceptedChunk(row.id, row.chapter_id, row.chunk_number, chunk_text)
            )
            chunk_remaining = next_remaining
    sources = [SourceRef("specification", specification_row.id)]
    sources.extend(SourceRef("chapter", chapter.id) for chapter in bounded_chapters)
    sources.extend(
        SourceRef(entity.entity_type, entity.id) for entity in entities
    )
    sources.extend(
        SourceRef("chapter_appearance", appearance.id)
        for appearance in appearances
    )
    sources.extend(SourceRef("chapter_chunk", chunk.id) for chunk in chunks)

    style_excerpts: tuple[str, ...] = ()
    if include_style_reference:
        # Production incident: `len(recent_rows)` is capped at
        # MAX_ACCEPTED_CHAPTERS, so past chapter 10 it was a frozen constant
        # and every subsequent chapter got the identical style excerpt(s) --
        # 40 of a 50-chapter run reusing the same reference material.
        # `recent_rows` is sorted (number, id) descending above, so its first
        # element is always the true latest chapter number regardless of
        # the cap, keeping rotation advancing for the life of the story.
        style_excerpts = await _load_style_excerpts(
            session,
            story_id,
            rotation=(recent_rows[0].number if recent_rows else 0),
            reference_book_id=reference_book_id,
        )

    return ContextBundle(
        story_id=story_id,
        story_name=_clip_string(story.display_name, 500) or "",
        specification_id=specification_row.id,
        specification=specification,
        chapters=tuple(bounded_chapters),
        entities=tuple(entities),
        appearances=tuple(appearances),
        chunks=tuple(chunks),
        sources=tuple(sources),
        style_excerpts=style_excerpts,
        full_chapters=tuple(
            (row.number, row.text or "") for row in reversed(recent_rows[:FULL_CHAPTERS])
        ),
        relationships=tuple(getattr(recent_rows[0], "relationships", None) or ()) if recent_rows else (),
    )


async def _load_style_excerpts(
    session: AsyncSession,
    story_id: int,
    *,
    rotation: int = 0,
    reference_book_id: int | None = None,
) -> tuple[str, ...]:
    """Sample bounded, round-robin prose excerpts from the style-reference library.

    Never treated as canon: the writer prompt labels these as inspiration only.
    No reranker is used here (the per-job reranker budget is already spent on
    story chunk retrieval), so selection is a deterministic round-robin across
    available books, rotated by how many chapters exist so later chapters see
    different excerpts instead of the same opening pages every time.
    ``reference_book_id`` narrows this to exactly one book (still subject to
    the same global-or-this-story ownership check) instead of the whole pool.
    """
    book_result = await session.exec(
        select(ReferenceBook).where(
            (ReferenceBook.story_id.is_(None)) | (ReferenceBook.story_id == story_id)
        )
    )
    # Re-check ownership in Python too, so a faulty test double or adapter
    # cannot accidentally admit another story's scoped reference book.
    books = sorted(
        (
            row
            for row in book_result.all()
            if row.id is not None
            and row.story_id in (None, story_id)
            and (reference_book_id is None or row.id == reference_book_id)
        ),
        key=lambda row: row.id,
    )
    if not books:
        return ()

    per_book: dict[int, list[str]] = {}
    for book in books:
        chunk_result = await session.exec(
            select(ReferenceChunk)
            .where(ReferenceChunk.reference_book_id == book.id)
            .order_by(ReferenceChunk.chunk_number)
        )
        rows = sorted(
            (
                row
                for row in chunk_result.all()
                if row.text and row.reference_book_id == book.id
            ),
            key=lambda row: row.chunk_number,
        )
        texts = [row.text for row in rows]
        if len(texts) > 10:
            # The ends of a published book are covers, contents and ads.
            texts = texts[3:-2]
        if texts:
            per_book[book.id] = texts

    if not per_book:
        return ()

    # One short passage from every book (more from each when the library is small).
    book_ids = list(per_book.keys())
    slots = min(MAX_STYLE_EXCERPTS, max(len(book_ids), 4))
    excerpts: list[str] = []
    for slot in range(slots):
        book_chunks = per_book[book_ids[slot % len(book_ids)]]
        offset = (rotation + slot // len(book_ids)) % len(book_chunks)
        text = _whole_sentences(book_chunks[offset], STYLE_EXCERPT_TEXT_BUDGET // slots)
        if text and text not in excerpts:
            excerpts.append(text)
    return tuple(excerpts)


def _whole_sentences(chunk: str, limit: int) -> str:
    """A passage of at most ``limit`` characters that starts and ends cleanly."""
    opening = re.search(r"[.!?][\"\u201d]?\s+(?=[\"\u201cA-Z])", chunk[: limit // 3])
    text = chunk[opening.end() if opening else 0 :][:limit]
    last = max(text.rfind(mark) for mark in (". ", '." ', "! ", "? ", ".\n"))
    return text[: last + 1] if last > limit // 2 else text


def _take_text(value: str, budget: int) -> tuple[str, int]:
    if budget <= 0 or not value:
        return "", budget
    result = value[:budget]
    return result, budget - len(result)


def _take_tail(value: str, budget: int) -> str:
    return value[-budget:] if budget > 0 and value else ""


def _clip_string(value: Any, maximum: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    return value[:maximum]


def _bounded_entity_value(value: Any, budget: int) -> Any:
    if isinstance(value, str):
        return value[: min(ENTITY_FIELD_MAX_CHARS, budget)]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _clip_json_value(value, min(ENTITY_FIELD_MAX_CHARS, budget))


def _clip_json_value(value: Any, budget: int) -> Any:
    """Keep specification structure stable while bounding its serialized size."""
    if budget <= 0:
        return ""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key in sorted(value, key=lambda item: str(item)):
            clipped_key = str(key)[:200]
            clipped = _clip_json_value(value[key], budget - len(clipped_key) - 4)
            result[clipped_key] = clipped
            if len(_stable_json(result)) >= budget:
                break
        return _enforce_json_budget(result, budget)
    if isinstance(value, (list, tuple)):
        result_list: list[Any] = []
        for item in value:
            result_list.append(_clip_json_value(item, budget))
            if len(_stable_json(result_list)) >= budget:
                break
        return _enforce_json_budget(result_list, budget)
    if isinstance(value, str):
        return value[:budget]
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return str(value)[:budget]


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _enforce_json_budget(value: Any, budget: int) -> Any:
    """Trim the tail deterministically until JSON encoding fits the byte budget."""
    if budget <= 0:
        return ""
    while len(_stable_json(value)) > budget:
        overflow = len(_stable_json(value)) - budget
        if isinstance(value, dict) and value:
            last_key = next(reversed(value))
            child = value[last_key]
            if isinstance(child, (dict, list)) and child:
                value[last_key] = _enforce_json_budget(child, max(0, len(_stable_json(child)) - overflow - 1))
            else:
                value.pop(last_key)
        elif isinstance(value, list) and value:
            child = value[-1]
            if isinstance(child, (dict, list)) and child:
                value[-1] = _enforce_json_budget(child, max(0, len(_stable_json(child)) - overflow - 1))
            elif isinstance(child, str) and len(child) > overflow:
                value[-1] = child[: len(child) - overflow]
            else:
                value.pop()
        elif isinstance(value, str) and value:
            value = value[: max(0, len(value) - overflow - 2)]
        else:
            return ""
    return value
