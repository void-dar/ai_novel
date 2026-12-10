"""Transactional lifecycle operations for generation jobs and warning drafts."""

from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import desc

from sqlalchemy.exc import IntegrityError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ...models.main import ChapterDraft, GenerationJob
from ...services.stories import get_specification, get_story


class JobNotFound(LookupError):
    pass


class ActiveJobConflict(RuntimeError):
    def __init__(self, job: GenerationJob):
        super().__init__("A generation job is already active for this story")
        self.job = job
        # Production incident: raising this inside `start_job`'s `session.begin()`
        # block means the block's rollback-on-exception expires `job`'s attributes,
        # so a caller reading `exc.job.id`/`exc.job.status` after the `except`
        # triggers a lazy reload with no async context to run it in, crashing
        # with `sqlalchemy.exc.MissingGreenlet` instead of returning the 409
        # this was supposed to produce. Snapshot the plain values now, while the
        # object is still fresh, so the caller never needs to touch `job` itself.
        self.job_id = job.id
        self.job_status = job.status


class DraftConflict(RuntimeError):
    pass


async def start_job(
    session: AsyncSession,
    story_id: int,
    steering: str | None = None,
    *,
    chain_remaining: int = 0,
    use_style_reference: bool | None = False,
    reference_book_id: int | None = None,
    discard_previous_attempt: bool = False,
) -> GenerationJob:
    """Insert a queued job, serializing starts by locking the parent story.

    ``chain_remaining`` is how many further chapters should be generated
    automatically after this one publishes cleanly (used for an unattended
    overnight run); it never causes a job to auto-publish on its own and has
    no effect if this job ends in anything other than ``published``.
    ``use_style_reference`` opts this job (and the rest of its chain) into
    pulling prose-style excerpts from the ingested epub library; it is off by
    default (``False``) so attaching reference books never silently changes
    existing runs. Passing ``None`` instead means "not explicitly specified
    by this caller": inherit whatever the carried-forward attempt (if any)
    was using, rather than silently turning style-reference mode off for a
    manual resume that didn't think to repeat the flag. ``reference_book_id``
    narrows that to one specific book instead of the whole available
    library; ignored unless ``use_style_reference`` ends up set.
    ``discard_previous_attempt`` skips carrying forward a stalled attempt's
    plan/contract/sections, for a genuine "regenerate this chapter from
    scratch" action (e.g. after review findings suggest the draft needs more
    than a patch) rather than the default resume-from-last-section behavior.
    """
    try:
        async with session.begin():
            story = await get_story(session, story_id, for_update=True)
            if story is None:
                raise JobNotFound("Story not found")
            if await get_specification(session, story_id) is None:
                raise ValueError("Specification not found")
            active = await _active_job(session, story_id)
            if active is not None:
                raise ActiveJobConflict(active)
            progress: dict = (
                {} if discard_previous_attempt
                else await _carried_forward_progress(session, story_id)
            )
            if chain_remaining > 0:
                progress["chain_remaining"] = chain_remaining
            if use_style_reference is None:
                use_style_reference = bool(progress.get("use_style_reference"))
                if reference_book_id is None:
                    reference_book_id = progress.get("reference_book_id")
            if use_style_reference:
                progress["use_style_reference"] = True
                if reference_book_id is not None:
                    progress["reference_book_id"] = reference_book_id
            else:
                progress.pop("use_style_reference", None)
                progress.pop("reference_book_id", None)
            job = GenerationJob(
                story_id=story_id,
                steering=(steering or "").strip() or None,
                stage_progress=progress,
            )
            session.add(job)
            await session.flush()
    except IntegrityError:
        await session.rollback()
        active = await _active_job(session, story_id)
        if active is not None:
            raise ActiveJobConflict(active) from None
        raise
    return job


async def get_job(session: AsyncSession, story_id: int, job_id: int) -> GenerationJob | None:
    result = await session.exec(
        select(GenerationJob).where(
            GenerationJob.id == job_id, GenerationJob.story_id == story_id
        )
    )
    return result.first()


async def list_jobs(
    session: AsyncSession, story_id: int, limit: int = 20
) -> list[GenerationJob]:
    result = await session.exec(
        select(GenerationJob)
        .where(GenerationJob.story_id == story_id)
        .order_by(desc(GenerationJob.created_at), desc(GenerationJob.id))
        .limit(min(max(limit, 1), 100))
    )
    return list(result.all())


async def total_generation_cost(session: AsyncSession, story_id: int) -> float:
    """Sum provider spend across every job this story has ever had.

    Each job's own total_cost_usd only covers its own provider calls (a
    resumed or chain-continued job starts that counter at zero), so this is
    the only place that reflects what the story has cost end to end.
    """
    result = await session.exec(
        select(GenerationJob).where(GenerationJob.story_id == story_id)
    )
    return sum(job.total_cost_usd for job in result.all())


async def cancel_job(session: AsyncSession, story_id: int, job_id: int) -> GenerationJob | None:
    async with session.begin():
        job = await _locked_job(session, story_id, job_id)
        if job is None:
            return None
        if job.status in {"queued", "running"}:
            job.cancellation_requested = True
            job.status = "cancelled"
            job.finished_at = datetime.now(timezone.utc)
            job.error_category = "cancelled"
            job.error_message = "Generation was cancelled."
            session.add(job)
    return job


async def get_draft(session: AsyncSession, story_id: int, draft_id: int) -> ChapterDraft | None:
    result = await session.exec(
        select(ChapterDraft).where(
            ChapterDraft.id == draft_id, ChapterDraft.story_id == story_id
        )
    )
    return result.first()


async def list_drafts(session: AsyncSession, story_id: int) -> list[ChapterDraft]:
    result = await session.exec(
        select(ChapterDraft)
        .where(ChapterDraft.story_id == story_id)
        .order_by(desc(ChapterDraft.created_at), desc(ChapterDraft.id))
    )
    return list(result.all())


async def edit_draft(
    session: AsyncSession,
    story_id: int,
    draft_id: int,
    expected_revision: int,
    text: str,
) -> ChapterDraft | None:
    async with session.begin():
        result = await session.exec(
            select(ChapterDraft)
            .where(ChapterDraft.id == draft_id, ChapterDraft.story_id == story_id)
            .with_for_update()
        )
        draft = result.first()
        if draft is None:
            return None
        job = await _locked_job(session, story_id, draft.generation_job_id)
        if job is None or job.status != "warning_review" or draft.published_at is not None:
            raise DraftConflict("Only an unpublished warning draft can be edited")
        if draft.content_revision != expected_revision:
            raise DraftConflict("Draft revision is stale")
        draft.current_text = text
        draft.content_revision += 1
        draft.validation_revision = None
        draft.validation_result = None
        session.add(draft)
    return draft


async def create_revalidation_job(
    session: AsyncSession,
    story_id: int,
    draft_id: int,
    expected_revision: int,
) -> tuple[GenerationJob, ChapterDraft] | None:
    async with session.begin():
        result = await session.exec(
            select(ChapterDraft)
            .where(ChapterDraft.id == draft_id, ChapterDraft.story_id == story_id)
            .with_for_update()
        )
        draft = result.first()
        if draft is None:
            return None
        parent = await _locked_job(session, story_id, draft.generation_job_id)
        if parent is None or parent.status != "warning_review" or draft.published_at:
            raise DraftConflict("Only an unpublished warning draft can be revalidated")
        if draft.content_revision != expected_revision:
            raise DraftConflict("Draft revision is stale")
        active = await _active_job(session, story_id)
        if active is not None:
            raise ActiveJobConflict(active)
        job = GenerationJob(
            story_id=story_id,
            status="queued",
            stage="validation",
            steering=parent.steering,
            stage_progress={"revalidate_draft_id": draft.id, "content_revision": draft.content_revision},
        )
        session.add(job)
        await session.flush()
        if job.id is not None:
            job.stage_progress = {
                **(job.stage_progress or {}),
                "revalidate_draft_id": draft.id,
                "content_revision": draft.content_revision,
            }
            session.add(job)
    return job, draft


async def _active_job(session: AsyncSession, story_id: int) -> GenerationJob | None:
    result = await session.exec(
        select(GenerationJob)
        .where(GenerationJob.story_id == story_id)
        .order_by(desc(GenerationJob.created_at))
        .limit(1)
    )
    return next(
        (job for job in result.all() if job.status in {"queued", "running"}), None
    )


async def _carried_forward_progress(session: AsyncSession, story_id: int) -> dict:
    """Resume a stalled chapter from its last durably-drafted section.

    Every attempt at "the next chapter" used to start from a blank plan,
    however far a previous attempt got before something stopped it (a crash,
    a provider rejection, a manual cancel) -- repeatedly re-writing and
    re-paying for sections that were already done. If the most recent job for
    this story never published, its own stage_progress (the same field the
    pipeline itself reads on resume) is carried into the new job so it picks
    up after the last complete section instead of redoing it.

    This deliberately reads GenerationJob.stage_progress rather than the
    linked ChapterDraft's plan/contract columns: those columns are only
    (re)written when a stage is freshly generated, so a job that itself
    resumed cleanly -- reusing an inherited plan/contract without
    regenerating them -- never touches them, leaving them stale or empty on
    its own draft even though its stage_progress is fully populated.
    """
    result = await session.exec(
        select(GenerationJob)
        .where(GenerationJob.story_id == story_id)
        .order_by(desc(GenerationJob.created_at), desc(GenerationJob.id))
        .limit(1)
    )
    previous = result.first()
    if previous is None or previous.status not in {"warning_review", "failed", "cancelled"}:
        return {}
    prior_progress = previous.stage_progress or {}
    # Production incident: a manual resume (POST /jobs after a stall) that
    # omits use_style_reference silently dropped style-reference mode for
    # every remaining section, even though the automatic chain-continuation
    # path (runner.py) always re-passes it -- a chapter could end up mixing
    # style-referenced and non-style-referenced prose with no signal that
    # happened. Read ahead of the plan/contract/sections gate below so these
    # survive even a very-early stall that never got that far.
    progress: dict = {}
    if prior_progress.get("use_style_reference"):
        progress["use_style_reference"] = True
        reference_book_id = prior_progress.get("reference_book_id")
        if reference_book_id is not None:
            progress["reference_book_id"] = reference_book_id
    plan = prior_progress.get("plan")
    contract = prior_progress.get("contract")
    sections = prior_progress.get("sections")
    if not plan or not contract or not sections:
        return progress
    progress["plan"] = plan
    progress["contract"] = contract
    progress["sections"] = sections
    proposed_title = prior_progress.get("proposed_title")
    if proposed_title:
        progress["proposed_title"] = proposed_title
    return progress


async def _locked_job(
    session: AsyncSession, story_id: int, job_id: int
) -> GenerationJob | None:
    result = await session.exec(
        select(GenerationJob)
        .where(GenerationJob.id == job_id, GenerationJob.story_id == story_id)
        .with_for_update()
    )
    return result.first()
