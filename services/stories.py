"""Persistence operations for story workspaces and novel specifications."""

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ..models.main import (
    Chapter,
    ChapterDraft,
    GenerationJob,
    NovelSpecification,
    ReferenceBook,
    ReferenceChunk,
    Story,
)
from ..schemas.story import NovelSpecificationCreate


async def list_stories(session: AsyncSession) -> list[Story]:
    result = await session.exec(select(Story).order_by(Story.id))
    return list(result.all())


async def get_story(
    session: AsyncSession, story_id: int, *, for_update: bool = False
) -> Story | None:
    statement = select(Story).where(Story.id == story_id)
    if for_update:
        statement = statement.with_for_update()
    result = await session.exec(statement)
    return result.first()


async def get_specification(
    session: AsyncSession, story_id: int
) -> NovelSpecification | None:
    result = await session.exec(
        select(NovelSpecification).where(NovelSpecification.story_id == story_id)
    )
    return result.first()


async def create_story(
    session: AsyncSession,
    display_name: str,
    specification: NovelSpecificationCreate | None = None,
) -> Story:
    async with session.begin():
        story = Story(display_name=display_name)
        session.add(story)
        await session.flush()
        if specification is not None:
            session.add(_make_specification(story.id, specification))
    return story


async def rename_story(
    session: AsyncSession, story_id: int, display_name: str
) -> Story | None:
    async with session.begin():
        story = await get_story(session, story_id, for_update=True)
        if story is None:
            return None
        story.display_name = display_name
        session.add(story)
    return story


async def delete_story(session: AsyncSession, story_id: int) -> str:
    """Delete a story that has no published chapters yet.

    Returns "deleted", "not_found", or "has_chapters" (chapters are canon; a
    story with real published work is never removable from this endpoint).
    Everything else this story owns -- its specification, generation jobs and
    their drafts, and any story-scoped reference books -- is only ever
    throwaway attempt state at this point, so it is safe to clean up here.
    """
    async with session.begin():
        story = await get_story(session, story_id, for_update=True)
        if story is None:
            return "not_found"
        chapter_result = await session.exec(
            select(Chapter).where(Chapter.story_id == story_id).limit(1)
        )
        if chapter_result.first() is not None:
            return "has_chapters"

        draft_result = await session.exec(
            select(ChapterDraft).where(ChapterDraft.story_id == story_id)
        )
        for draft in draft_result.all():
            await session.delete(draft)

        job_result = await session.exec(
            select(GenerationJob).where(GenerationJob.story_id == story_id)
        )
        for job in job_result.all():
            await session.delete(job)

        book_result = await session.exec(
            select(ReferenceBook).where(ReferenceBook.story_id == story_id)
        )
        for book in book_result.all():
            chunk_result = await session.exec(
                select(ReferenceChunk).where(ReferenceChunk.reference_book_id == book.id)
            )
            for chunk in chunk_result.all():
                await session.delete(chunk)
            await session.delete(book)

        spec_result = await session.exec(
            select(NovelSpecification).where(NovelSpecification.story_id == story_id)
        )
        for specification in spec_result.all():
            await session.delete(specification)

        await session.delete(story)
    return "deleted"


async def update_specification(
    session: AsyncSession,
    story_id: int,
    specification: NovelSpecificationCreate,
) -> NovelSpecification | None:
    async with session.begin():
        story = await get_story(session, story_id, for_update=True)
        if story is None:
            return None

        current = await get_specification(session, story_id)
        values = _specification_values(specification)
        if current is None:
            current = NovelSpecification(story_id=story_id, **values)
            session.add(current)
        else:
            current.schema_version = values["schema_version"]
            current.data = values["data"]
            current.source = values["source"]
            current.provenance = values["provenance"]
            session.add(current)
        await session.flush()
    return current


def _make_specification(
    story_id: int, specification: NovelSpecificationCreate
) -> NovelSpecification:
    return NovelSpecification(story_id=story_id, **_specification_values(specification))


def _specification_values(specification: NovelSpecificationCreate) -> dict:
    data = specification.data.model_dump(mode="json", exclude_unset=True)
    data["target_chapter_words"] = specification.data.target_chapter_words
    return {
        "schema_version": specification.schema_version,
        "data": data,
        "source": specification.source,
        "provenance": specification.provenance,
    }
