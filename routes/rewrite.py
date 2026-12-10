"""On-demand passage rewriting; nothing is saved until the author applies it."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel.ext.asyncio.session import AsyncSession

from ..db.main import get_db
from ..llm.openrouter import ConfigurationError, OpenRouterError
from ..services.rewrite import MAX_PASSAGE_CHARS, IncompleteRewrite, rewrite_passage
from ..services.stories import get_specification, get_story


router = APIRouter(prefix="/stories/{story_id}", tags=["rewrite"])


class RewriteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_PASSAGE_CHARS)
    preset: Literal["tighten", "deslop", "show", "dialogue", "expand", "custom"] = "tighten"
    instruction: str | None = Field(default=None, max_length=1000)


class RewriteResult(BaseModel):
    text: str
    cost_usd: float | None = None


@router.post("/rewrite", response_model=RewriteResult)
async def rewrite(
    story_id: int,
    payload: RewriteInput,
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    if await get_story(session, story_id) is None:
        raise HTTPException(status_code=404, detail="Story not found")
    if payload.preset == "custom" and not (payload.instruction or "").strip():
        raise HTTPException(status_code=422, detail="Say what to change.")
    specification = await get_specification(session, story_id)
    try:
        text, cost = await rewrite_passage(
            request.app.state.transport,
            passage=payload.text,
            preset=payload.preset,
            instruction=payload.instruction,
            specification=specification.data if specification else None,
        )
    except ConfigurationError:
        raise HTTPException(status_code=503, detail="OpenRouter API key is not configured.") from None
    except IncompleteRewrite as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    except OpenRouterError as exc:
        # Transport errors carry only safe-to-display messages.
        raise HTTPException(status_code=502, detail=str(exc)) from None
    return RewriteResult(text=text, cost_usd=cost)
