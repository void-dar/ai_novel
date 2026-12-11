"""Compendium, manuscript export, and prose checks. None of these call a model."""

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ..db.main import get_db
from ..models.main import Chapter, Character
from ..services.compendium import delete_entry, list_entries, save_entry
from ..services.export import export_filename, to_epub, to_markdown
from ..services.generation.relationships import describe
from ..services.prose_check import check_prose
from ..services.stories import get_story


router = APIRouter(tags=["library"])

Kind = Literal["character", "faction", "location", "power_system", "species", "ability"]


class EntryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fields: dict[str, Any]
    locked: bool = True


class ProseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=200_000)


async def _require_story(session: AsyncSession, story_id: int):
    story = await get_story(session, story_id)
    if story is None:
        raise HTTPException(status_code=404, detail="Story not found")
    name = story.display_name
    # End the read transaction so the services can open their own.
    await session.commit()
    return name


async def _save(session, story_id, kind, payload, entry_id=None):
    await _require_story(session, story_id)
    try:
        entry = await save_entry(
            session, story_id, kind, payload.fields, entry_id=entry_id, locked=payload.locked
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if entry is None:
        raise HTTPException(status_code=404, detail="Entry not found")
    return entry


@router.get("/stories/{story_id}/compendium")
async def compendium(story_id: int, session: AsyncSession = Depends(get_db)):
    await _require_story(session, story_id)
    return await list_entries(session, story_id)


@router.get("/stories/{story_id}/relationships")
async def relationships(story_id: int, session: AsyncSession = Depends(get_db)):
    """The relationship index as of the latest chapter."""
    await _require_story(session, story_id)
    result = await session.exec(
        select(Chapter).where(Chapter.story_id == story_id).order_by(Chapter.number.desc()).limit(1)
    )
    latest = result.first()
    if latest is None:
        return []
    cast = await session.exec(select(Character.name, Character.age).where(Character.story_id == story_id))
    return describe(latest.relationships, dict(cast.all()))


@router.post("/stories/{story_id}/compendium/{kind}", status_code=201)
async def create_entry(story_id: int, kind: Kind, payload: EntryInput, session: AsyncSession = Depends(get_db)):
    return await _save(session, story_id, kind, payload)


@router.put("/stories/{story_id}/compendium/{kind}/{entry_id}")
async def update_entry(story_id: int, kind: Kind, entry_id: int, payload: EntryInput, session: AsyncSession = Depends(get_db)):
    return await _save(session, story_id, kind, payload, entry_id)


@router.delete("/stories/{story_id}/compendium/{kind}/{entry_id}", status_code=204)
async def remove_entry(story_id: int, kind: Kind, entry_id: int, session: AsyncSession = Depends(get_db)):
    await _require_story(session, story_id)
    if not await delete_entry(session, story_id, kind, entry_id):
        raise HTTPException(status_code=404, detail="Entry not found")


@router.get("/stories/{story_id}/export")
async def export_story(
    story_id: int,
    format: Literal["md", "epub"] = "md",
    chapters: str | None = Query(default=None, pattern=r"^\d+(,\d+)*$", max_length=4000),
    session: AsyncSession = Depends(get_db),
):
    title = await _require_story(session, story_id)
    result = await session.exec(
        select(Chapter).where(Chapter.story_id == story_id).order_by(Chapter.number)
    )
    selected = list(result.all())
    if chapters:
        wanted = {int(number) for number in chapters.split(",")}
        selected = [chapter for chapter in selected if chapter.number in wanted]
    if not selected:
        raise HTTPException(status_code=404, detail="There are no chapters to export yet.")
    if format == "epub":
        content, media_type = to_epub(story_id, title, selected), "application/epub+zip"
    else:
        content, media_type = to_markdown(title, selected), "text/markdown; charset=utf-8"
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{export_filename(title, selected, format)}"'},
    )


@router.post("/prose-check")
async def prose_check(payload: ProseInput):
    return check_prose(payload.text)
