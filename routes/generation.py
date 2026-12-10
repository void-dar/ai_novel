"""Story-isolated durable generation job and warning-draft endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.exc import IntegrityError
from pydantic import BaseModel, ConfigDict
from sqlmodel.ext.asyncio.session import AsyncSession

from ..db.main import get_db
from ..schemas.generation import (
    ChapterDraftRead,
    DraftEditInput,
    GenerationInput,
    GenerationJobRead,
    RevalidationInput,
    RevalidationResponse,
)
from ..services.generation.jobs import (
    ActiveJobConflict,
    DraftConflict,
    get_draft,
    get_job,
    list_drafts,
    list_jobs,
    start_job,
    cancel_job,
    edit_draft,
    create_revalidation_job,
    total_generation_cost,
)
from ..services.stories import get_story


router = APIRouter(prefix="/stories/{story_id}/generation", tags=["generation"])


class ActiveJobConflictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    detail: str
    active_job_id: int
    status: str


def _runner(request: Request):
    return getattr(request.app.state, "generation_runner", None)


@router.post("/jobs", response_model=GenerationJobRead, status_code=status.HTTP_201_CREATED)
async def start_generation(
    story_id: int,
    payload: GenerationInput,
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    # Production incident: a manual resume that omitted use_style_reference
    # silently turned style-reference mode off (the schema default), even
    # though the automatic chain-continuation path always re-passes it.
    # Only pass an explicit bool through when the caller actually set the
    # field in the request body; otherwise pass None so start_job inherits
    # it from whatever the carried-forward attempt (if any) was using.
    fields_set = payload.model_fields_set
    try:
        job = await start_job(
            session, story_id, payload.steering,
            chain_remaining=payload.chapter_count - 1,
            use_style_reference=(
                payload.use_style_reference if "use_style_reference" in fields_set else None
            ),
            reference_book_id=(
                payload.reference_book_id if "reference_book_id" in fields_set else None
            ),
            discard_previous_attempt=payload.discard_previous_attempt,
        )
    except ActiveJobConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "detail": "A generation job is already active for this story.",
                "active_job_id": exc.job_id,
                "status": exc.job_status,
            },
        ) from None
    except LookupError:
        raise HTTPException(status_code=404, detail="Story not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    runner = _runner(request)
    if runner is not None:
        await runner.enqueue(job.id)
    return GenerationJobRead.from_job(job)


@router.get("/jobs", response_model=list[GenerationJobRead])
async def recent_jobs(story_id: int, limit: int = 20, session: AsyncSession = Depends(get_db)):
    if await get_story(session, story_id) is None:
        raise HTTPException(status_code=404, detail="Story not found")
    return [GenerationJobRead.from_job(job) for job in await list_jobs(session, story_id, limit)]


@router.get("/cost")
async def generation_cost(story_id: int, session: AsyncSession = Depends(get_db)):
    if await get_story(session, story_id) is None:
        raise HTTPException(status_code=404, detail="Story not found")
    return {"total_cost_usd": await total_generation_cost(session, story_id)}


@router.get("/jobs/current", response_model=GenerationJobRead | None)
async def current_job(story_id: int, session: AsyncSession = Depends(get_db)):
    if await get_story(session, story_id) is None:
        raise HTTPException(status_code=404, detail="Story not found")
    jobs = await list_jobs(session, story_id, 100)
    job = next((job for job in jobs if job.status in {"queued", "running"}), None)
    return GenerationJobRead.from_job(job) if job is not None else None


@router.get("/jobs/{job_id}", response_model=GenerationJobRead)
async def read_job(story_id: int, job_id: int, session: AsyncSession = Depends(get_db)):
    job = await get_job(session, story_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Generation job not found")
    return GenerationJobRead.from_job(job)


@router.post("/jobs/{job_id}/cancel", response_model=GenerationJobRead)
async def cancel_generation(
    story_id: int,
    job_id: int,
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    job = await cancel_job(session, story_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Generation job not found")
    runner = _runner(request)
    if runner is not None and job.status == "cancelled":
        await runner.cancel(job_id)
    return GenerationJobRead.from_job(job)


@router.get("/drafts", response_model=list[ChapterDraftRead])
async def drafts(story_id: int, session: AsyncSession = Depends(get_db)):
    if await get_story(session, story_id) is None:
        raise HTTPException(status_code=404, detail="Story not found")
    return await list_drafts(session, story_id)


@router.get("/drafts/{draft_id}", response_model=ChapterDraftRead)
async def read_draft(story_id: int, draft_id: int, session: AsyncSession = Depends(get_db)):
    draft = await get_draft(session, story_id, draft_id)
    if draft is None:
        raise HTTPException(status_code=404, detail="Draft not found")
    return draft


@router.put("/drafts/{draft_id}", response_model=ChapterDraftRead)
async def update_draft(
    story_id: int,
    draft_id: int,
    payload: DraftEditInput,
    session: AsyncSession = Depends(get_db),
):
    try:
        draft = await edit_draft(
            session, story_id, draft_id, payload.expected_revision, payload.text
        )
    except DraftConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    if draft is None:
        raise HTTPException(status_code=404, detail="Draft not found")
    return draft


@router.post("/drafts/{draft_id}/revalidate", response_model=RevalidationResponse, status_code=202)
async def revalidate_draft(
    story_id: int,
    draft_id: int,
    payload: RevalidationInput,
    request: Request,
    session: AsyncSession = Depends(get_db),
):
    try:
        result = await create_revalidation_job(
            session, story_id, draft_id, payload.expected_revision
        )
    except ActiveJobConflict as exc:
        raise HTTPException(
            status_code=409,
            detail={"detail": "A generation job is already active for this story.", "active_job_id": exc.job_id, "status": exc.job_status},
        ) from None
    except DraftConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    if result is None:
        raise HTTPException(status_code=404, detail="Draft not found")
    job, draft = result
    runner = _runner(request)
    if runner is not None:
        await runner.enqueue(job.id)
    return RevalidationResponse(job=GenerationJobRead.from_job(job), draft=draft)
