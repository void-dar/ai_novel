"""HTTP API for story workspaces and their versioned specification."""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlmodel.ext.asyncio.session import AsyncSession

from ..db.main import get_db
from ..schemas.story import (
    NovelSpecificationCreate,
    NovelSpecificationRead,
    StoryCreate,
    StoryRead,
    StoryUpdate,
)
from ..services.stories import (
    create_story,
    delete_story,
    get_specification,
    get_story,
    list_stories,
    rename_story,
    update_specification,
)


router = APIRouter(prefix="/stories", tags=["stories"])


class StoryCreateRequest(StoryCreate):
    model_config = ConfigDict(extra="forbid")

    specification: NovelSpecificationCreate | None = None


@router.get("", response_model=list[StoryRead])
async def stories(session: AsyncSession = Depends(get_db)):
    return await list_stories(session)


@router.post("", response_model=StoryRead, status_code=status.HTTP_201_CREATED)
async def create_story_endpoint(
    request: StoryCreateRequest, session: AsyncSession = Depends(get_db)
):
    return await create_story(session, request.display_name, request.specification)


@router.get("/{story_id}", response_model=StoryRead)
async def story(story_id: int, session: AsyncSession = Depends(get_db)):
    result = await get_story(session, story_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Story not found")
    return result


@router.put("/{story_id}", response_model=StoryRead)
async def rename_story_endpoint(
    story_id: int, request: StoryUpdate, session: AsyncSession = Depends(get_db)
):
    result = await rename_story(session, story_id, request.display_name)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Story not found")
    return result


@router.delete("/{story_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_story_endpoint(story_id: int, session: AsyncSession = Depends(get_db)):
    outcome = await delete_story(session, story_id)
    if outcome == "not_found":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Story not found")
    if outcome == "has_chapters":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This story has published chapters and cannot be deleted.",
        )


@router.get("/{story_id}/specification", response_model=NovelSpecificationRead)
async def story_specification(story_id: int, session: AsyncSession = Depends(get_db)):
    if await get_story(session, story_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Story not found")
    result = await get_specification(session, story_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Specification not found"
        )
    return result


@router.put(
    "/{story_id}/specification", response_model=NovelSpecificationRead
)
async def put_story_specification(
    story_id: int,
    specification: NovelSpecificationCreate,
    session: AsyncSession = Depends(get_db),
):
    result = await update_specification(session, story_id, specification)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Story not found")
    return result
