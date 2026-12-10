from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel.ext.asyncio.session import AsyncSession
from ..models.main import Chapter
from ..db.main import get_db
from ..services.chapters import discard_chapters_from, update_chapter
from sqlmodel import select

router = APIRouter(tags=["chapters"])


class ChapterUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=200_000)

def strip_expansions(text: str) -> str:
    if "Expansions:" in text:
        return text.split("Expansions:")[0].strip()
    return text

@router.get("/novel/chapters")
async def get_chapters(session: AsyncSession = Depends(get_db)):
    result = await session.exec(select(Chapter).order_by(Chapter.number))
    chapters = result.all()

    return [
        {"id": c.id, "number": c.number, "title": c.title, "text": strip_expansions(c.text)}
        for c in chapters
    ]


@router.get("/novel/chapters/{id}")
async def get_chapter(id: int, session: AsyncSession = Depends(get_db)):
    result = await session.exec(select(Chapter).where(Chapter.id == id))
    chapter = result.first()
    if chapter is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chapter not found")
    return {
        "id": chapter.id,
        "number": chapter.number,
        "title": chapter.title,
        "text": strip_expansions(chapter.text),
    }


@router.get("/stories/{story_id}/chapters")
async def get_story_chapters(story_id: int, session: AsyncSession = Depends(get_db)):
    result = await session.exec(
        select(Chapter)
        .where(Chapter.story_id == story_id)
        .order_by(Chapter.number)
    )
    chapters = result.all()
    return [
        {"id": c.id, "number": c.number, "title": c.title, "text": strip_expansions(c.text)}
        for c in chapters
    ]


@router.put("/stories/{story_id}/chapters/{chapter_id}")
async def edit_story_chapter(
    story_id: int,
    chapter_id: int,
    payload: ChapterUpdate,
    session: AsyncSession = Depends(get_db),
):
    chapter = await update_chapter(
        session, story_id, chapter_id, title=payload.title, text=payload.text
    )
    if chapter is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chapter not found")
    return {
        "id": chapter.id,
        "number": chapter.number,
        "title": chapter.title,
        "text": strip_expansions(chapter.text),
    }


@router.delete("/stories/{story_id}/chapters/from/{from_number}")
async def discard_story_chapters_from(
    story_id: int,
    from_number: int,
    session: AsyncSession = Depends(get_db),
):
    discarded_ids = await discard_chapters_from(session, story_id, from_number)
    return {"discarded_chapter_ids": discarded_ids}
