"""One request: invent a story, save it, and start writing it."""

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel.ext.asyncio.session import AsyncSession

from ..db.main import get_db
from ..llm.openrouter import ConfigurationError, OpenRouterError
from ..schemas.story import NovelSpecificationCreate, StoryRead
from ..services.autostory import design_story
from ..services.generation.jobs import start_job
from ..services.stories import create_story


router = APIRouter(tags=["autostory"])


class IdeaInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idea: str = Field(default="", max_length=2000)
    chapters: int = Field(default=3, ge=1, le=100)
    chapter_words: int = Field(default=3000, ge=500, le=8000)


@router.post("/stories/from-idea", response_model=StoryRead, status_code=201)
async def story_from_idea(payload: IdeaInput, request: Request, session: AsyncSession = Depends(get_db)):
    try:
        data = await design_story(request.app.state.transport, payload.idea, payload.chapter_words)
    except ConfigurationError:
        raise HTTPException(status_code=503, detail="OpenRouter API key is not configured.") from None
    except OpenRouterError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    except ValueError:
        raise HTTPException(status_code=502, detail="The story outline came back unreadable. Try again.") from None
    story = await create_story(session, data["title"], NovelSpecificationCreate(data=data))
    created = StoryRead.model_validate(story)
    job = await start_job(
        session, created.id, chain_remaining=payload.chapters - 1, use_style_reference=True
    )
    await request.app.state.generation_runner.enqueue(job.id)
    return created
