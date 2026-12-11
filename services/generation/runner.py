"""In-process durable runner; database state remains authoritative across restarts."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ...config import Settings
from ...llm.openrouter import (
    OpenRouterError,
    ProviderServerError,
    RateLimitError,
    ServiceUnavailableError,
    TransportError,
)
from ...models.main import ChapterDraft, GenerationJob
from .context import build_story_context
from .pipeline import run_generation_pipeline, sections_for_target
from .prompts import resolve_target_word_count
from .publication import publish_draft


logger = logging.getLogger(__name__)


ROLE_COUNTERS = {
    "writer": ("writer_call_count", "OPENROUTER_WRITER_MAX_CALLS"),
    # Corrections are prose calls too and share the writer budget.
    "reviser": ("writer_call_count", "OPENROUTER_WRITER_MAX_CALLS"),
    "brain": ("brain_call_count", "OPENROUTER_BRAIN_MAX_CALLS"),
    "analysis": ("analysis_call_count", "OPENROUTER_ANALYSIS_MAX_CALLS"),
    "reranker": ("reranker_call_count", "OPENROUTER_RERANKER_MAX_CALLS"),
    # Proofreading is a lightweight, best-effort text-analysis pass; it shares
    # the analysis role's durable counter/budget rather than adding a new
    # persisted column and migration for one extra optional call per chapter.
    "proofreader": ("analysis_call_count", "OPENROUTER_ANALYSIS_MAX_CALLS"),
}


class JobBudgetExceeded(RuntimeError):
    generation_budget_exceeded = True

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


_TRANSIENT_RETRY_CATEGORIES = {
    "provider_unavailable",
    "provider_rate_limit",
    "provider_timeout",
    "provider_error",
    "runtime_exhausted",
    # An otherwise-2xx response with missing/empty content is model-sampling
    # flakiness (confirmed empirically: the same request returned an empty
    # response some runs and a full one on others at the exact same token
    # budget), not a deterministic rejection -- unlike ClientRequestError's
    # content-policy rejections, which explicitly say retrying won't help.
    "provider_response",
}
_MAX_TRANSIENT_RETRIES = 2
# An unattended multi-chapter run keeps trying through outages: only problems
# that need the owner (or the owner's own cancel) end it.
_MAX_CHAIN_RETRIES = 12
_CHAIN_RETRY_DELAYS = (30, 60, 120, 300, 600, 900)
_FRESH_AFTER_RETRIES = 3
_FATAL_CATEGORIES = {
    "provider_authentication", "provider_configuration", "provider_credits", "invalid_role", "cancelled",
}


class GenerationRunner:
    def __init__(self, session_factory: Any, transport: Any, settings: Settings) -> None:
        self._session_factory = session_factory
        self._transport = transport
        self._settings = settings
        self._tasks: dict[int, asyncio.Task] = {}
        self._closed = False

    async def enqueue(self, job_id: int) -> None:
        if self._closed or job_id in self._tasks:
            return
        task = asyncio.create_task(self._run(job_id), name=f"generation-{job_id}")
        self._tasks[job_id] = task
        task.add_done_callback(lambda _task, key=job_id: self._tasks.pop(key, None))

    async def recover(self) -> None:
        async with self._session_factory() as session:
            result = await session.exec(
                select(GenerationJob).where(GenerationJob.status.in_(("queued", "running")))
            )
            jobs = list(result.all())
        for job in jobs:
            if job.id is None:
                continue
            if job.status == "queued":
                await self.enqueue(job.id)
            else:
                if await self._recover_interrupted(job.id):
                    await self.enqueue(job.id)
        await self._resume_stalled_chains()

    async def _resume_stalled_chains(self) -> None:
        """Pick an unattended run back up if the app stopped while it was stalled."""
        try:
            async with self._session_factory() as session:
                result = await session.exec(select(GenerationJob).order_by(GenerationJob.id))
                latest = {job.story_id: job for job in result.all()}
            for job in latest.values():
                if job.status in {"failed", "warning_review"} and (job.stage_progress or {}).get("chain_remaining", 0):
                    self._later(self._keep_chain_alive(job.id, job.error_category, delay=5), job.id)
        except Exception:
            logger.exception("Could not look for stalled runs")

    def _later(self, coroutine: Any, job_id: int) -> None:
        key = -job_id
        task = asyncio.create_task(coroutine, name=f"resume-{job_id}")
        self._tasks[key] = task
        task.add_done_callback(lambda _task, key=key: self._tasks.pop(key, None))

    async def _keep_chain_alive(self, job_id: int, category: str | None, delay: float | None = None) -> bool:
        """Restart the stalled chapter of a multi-chapter run. False if this is not one."""
        try:
            async with self._session_factory() as session:
                job = await session.get(GenerationJob, job_id)
                if job is None:
                    return False
                progress = job.stage_progress or {}
                remaining = progress.get("chain_remaining", 0)
                story_id, steering = job.story_id, job.steering
            if not isinstance(remaining, int) or remaining <= 0:
                return False
            retries = progress.get("chain_retry_count", 0)
            if category in _FATAL_CATEGORIES or retries >= _MAX_CHAIN_RETRIES:
                logger.error("Unattended run stopped at job %s (%s, %s retries)", job_id, category, retries)
                return True
            await asyncio.sleep(_CHAIN_RETRY_DELAYS[min(retries, len(_CHAIN_RETRY_DELAYS) - 1)] if delay is None else delay)
            from .jobs import start_job

            async with self._session_factory() as session:
                next_job = await start_job(
                    session, story_id, steering, chain_remaining=remaining,
                    use_style_reference=bool(progress.get("use_style_reference")),
                    reference_book_id=progress.get("reference_book_id"),
                    # Finished sections are kept at first; a chapter that keeps failing starts over.
                    # Text that failed its checks would only be checked again.
                    discard_previous_attempt=category == "generation_failed" or retries >= _FRESH_AFTER_RETRIES,
                )
            async with self._session_factory() as session:
                async with session.begin():
                    fresh = await session.get(GenerationJob, next_job.id, with_for_update=True)
                    if fresh is not None:
                        fresh.stage_progress = {**(fresh.stage_progress or {}), "chain_retry_count": retries + 1}
                        session.add(fresh)
            await self.enqueue(next_job.id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Could not resume the run after job %s", job_id)
        return True

    async def shutdown(self, grace_seconds: float = 5.0) -> None:
        self._closed = True
        # Jobs are left as they are, so the next start can resume them.
        for task in self._tasks.values():
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.wait(
                tuple(self._tasks.values()), timeout=max(0.0, grace_seconds)
            )

    async def _run(self, job_id: int) -> None:
        claimed = await self._claim(job_id)
        if claimed is None or claimed.id is None:
            return
        job_id = claimed.id
        try:
            if claimed.stage == "validation":
                await self._run_revalidation(claimed)
                return
            story_id = claimed.story_id
            context = await self._load_context(story_id, job_id)
            result = await run_generation_pipeline(
                context,
                invoke=lambda role, **kwargs: self._invoke(job_id, role, **kwargs),
                persist=lambda stage, value: self._persist_artifact(job_id, stage, value),
                max_sections=sections_for_target(
                    resolve_target_word_count(context), self._settings.OPENROUTER_MAX_SECTIONS
                ),
                section_target_words=self._settings.OPENROUTER_SECTION_TARGET_WORDS,
                writer_output_tokens=self._settings.OPENROUTER_SECTION_MAX_OUTPUT_TOKENS,
                steering=claimed.steering,
                max_revisions_per_stage=self._settings.OPENROUTER_MAX_REVISIONS_PER_STAGE,
                resume_artifacts=claimed.stage_progress or {},
                proofread=self._settings.OPENROUTER_PROOFREAD,
                summarize=False,
            )
            await self._check_remaining_budget(job_id)
            draft = await self._save_draft(job_id, result)
            if result.status == "published" and draft.id is not None:
                await self._check_remaining_budget(job_id)
                await publish_draft(self._session_factory, job_id, draft.id)
                await self._continue_chain(job_id)
            elif result.status == "published":
                raise JobBudgetExceeded("draft_missing", "The validated draft could not be saved.")
            else:
                await self._finish(job_id, "warning_review")
                if not await self._keep_chain_alive(job_id, "generation_failed"):
                    await self._retry_from_scratch(job_id)
        except asyncio.CancelledError:
            if not self._closed:
                await self._finish_cancelled(job_id)
            raise
        except JobBudgetExceeded as exc:
            await self._finish_with_draft(job_id, exc.category, str(exc))
            if not await self._keep_chain_alive(job_id, exc.category):
                await self._retry_after_transient_failure(job_id, exc.category)
        except Exception as exc:
            # Only known local-safe exceptions are reflected in persistent state.
            logger.exception("Generation job %s failed", job_id)
            category, message = _safe_error(exc)
            await self._finish_with_draft(job_id, category, message)
            if await self._keep_chain_alive(job_id, category):
                return
            await self._retry_after_transient_failure(job_id, category)
            if category == "generation_failed":
                await self._retry_from_scratch(job_id)

    async def _retry_from_scratch(self, job_id: int) -> None:
        """Regenerate a chapter that failed its checks so nobody has to fix it."""
        try:
            async with self._session_factory() as session:
                job = await session.get(GenerationJob, job_id)
                if job is None:
                    return
                progress = job.stage_progress or {}
                used = progress.get("auto_retry_count", 0)
                if not isinstance(used, int) or used >= self._settings.OPENROUTER_AUTO_RETRY:
                    return
                story_id, steering = job.story_id, job.steering
            from .jobs import start_job

            async with self._session_factory() as session:
                next_job = await start_job(
                    session, story_id, steering,
                    chain_remaining=progress.get("chain_remaining", 0),
                    use_style_reference=bool(progress.get("use_style_reference")),
                    reference_book_id=progress.get("reference_book_id"),
                    discard_previous_attempt=True,
                )
            async with self._session_factory() as session:
                async with session.begin():
                    fresh = await session.get(GenerationJob, next_job.id, with_for_update=True)
                    if fresh is not None:
                        fresh.stage_progress = {**(fresh.stage_progress or {}), "auto_retry_count": used + 1}
                        session.add(fresh)
            await self.enqueue(next_job.id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Automatic retry after job %s failed to start", job_id)

    async def _continue_chain(self, job_id: int) -> None:
        """Auto-start the next chapter in an unattended multi-chapter run.

        Only fires right after this job has already been marked published;
        any failure here is logged and swallowed so it can never retroactively
        undo or overwrite a chapter that already published successfully.
        Anything short of a clean publish (warning_review, failed, cancelled)
        never reaches this method, so the chain always stops on its own the
        moment a draft needs a human to look at it.
        """
        try:
            async with self._session_factory() as session:
                job = await session.get(GenerationJob, job_id)
                if job is None:
                    return
                remaining = (job.stage_progress or {}).get("chain_remaining", 0)
                if not isinstance(remaining, int) or isinstance(remaining, bool) or remaining <= 0:
                    return
                story_id = job.story_id
                steering = job.steering
                use_style_reference = bool((job.stage_progress or {}).get("use_style_reference"))
                reference_book_id = (job.stage_progress or {}).get("reference_book_id")
            from .jobs import start_job, ActiveJobConflict

            async with self._session_factory() as session:
                try:
                    next_job = await start_job(
                        session, story_id, steering, chain_remaining=remaining - 1,
                        use_style_reference=use_style_reference,
                        reference_book_id=reference_book_id,
                    )
                except ActiveJobConflict:
                    logger.warning(
                        "Chain continuation for story %s skipped: another job is active", story_id
                    )
                    return
            if next_job.id is not None:
                await self.enqueue(next_job.id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Chain continuation after job %s failed to start", job_id)

    async def _retry_after_transient_failure(self, job_id: int, category: str) -> None:
        """Auto-retry a chapter that failed purely from provider/infra flakiness.

        Content, validation, and structural failures are never retried here —
        only categories that indicate the provider itself was unavailable or
        the job ran out of time, where a fresh attempt can plausibly succeed.
        Bounded (see _MAX_TRANSIENT_RETRIES) so a persistent outage surfaces to
        the user as a warning/failed job instead of retrying forever, and
        applies regardless of whether this job is part of a chain so the last
        chapter of an unattended run gets the same safety net as the first.
        """
        if category not in _TRANSIENT_RETRY_CATEGORIES:
            return
        try:
            async with self._session_factory() as session:
                job = await session.get(GenerationJob, job_id)
                if job is None:
                    return
                progress = job.stage_progress or {}
                retry_count = progress.get("transient_retry_count", 0)
                if (
                    not isinstance(retry_count, int)
                    or isinstance(retry_count, bool)
                    or retry_count >= _MAX_TRANSIENT_RETRIES
                ):
                    return
                chain_remaining = progress.get("chain_remaining", 0)
                if not isinstance(chain_remaining, int) or isinstance(chain_remaining, bool):
                    chain_remaining = 0
                story_id = job.story_id
                steering = job.steering
                use_style_reference = bool(progress.get("use_style_reference"))
                reference_book_id = progress.get("reference_book_id")
            from .jobs import start_job, ActiveJobConflict

            async with self._session_factory() as session:
                try:
                    next_job = await start_job(
                        session, story_id, steering, chain_remaining=chain_remaining,
                        use_style_reference=use_style_reference,
                        reference_book_id=reference_book_id,
                    )
                except ActiveJobConflict:
                    logger.warning(
                        "Transient-failure retry for story %s skipped: another job is active",
                        story_id,
                    )
                    return
            if next_job.id is not None:
                async with self._session_factory() as session:
                    async with session.begin():
                        fresh = await session.get(
                            GenerationJob, next_job.id, with_for_update=True
                        )
                        if fresh is not None:
                            fresh.stage_progress = {
                                **(fresh.stage_progress or {}),
                                "transient_retry_count": retry_count + 1,
                            }
                            session.add(fresh)
                await self.enqueue(next_job.id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Transient-failure retry after job %s failed to start", job_id)

    async def _run_revalidation(self, job: GenerationJob) -> None:
        draft_id = job.stage_progress.get("revalidate_draft_id")
        expected_revision = job.stage_progress.get("content_revision")
        async with self._session_factory() as session:
            result = await session.exec(
                select(ChapterDraft).where(
                    ChapterDraft.id == draft_id, ChapterDraft.story_id == job.story_id
                )
            )
            draft = result.first()
        if draft is None or draft.id is None or draft.content_revision != expected_revision:
            raise JobBudgetExceeded("stale_draft", "Draft changed before revalidation.")
        if job.id is None:
            return
        await self._check_remaining_budget(job.id)
        context = await self._load_context(job.story_id, job.id, allow_reranking=False)
        if draft.contract is None or draft.plan is None:
            raise JobBudgetExceeded("missing_artifacts", "Draft is missing validation artifacts.")
        from ...schemas.generation import ChapterContract, ChapterPlan, ChapterAnalysis
        from .prompts import build_validate_prompt
        from .pipeline import (
            _HARD_BLOCKING_CODES,
            _dedupe_findings,
            _ensure_single_length_finding,
            _local_findings,
            _normalize_analysis_findings,
            _parse_json,
            _sections_from_candidate,
        )

        prompt = build_validate_prompt(
            context,
            ChapterPlan.model_validate(draft.plan),
            ChapterContract.model_validate(draft.contract),
            draft.current_text,
            steering=job.steering,
        )
        response = await self._invoke(
            job.id, "analysis", system_prompt=prompt.system, user_prompt=prompt.user, max_tokens=8_000
        )
        try:
            analysis = ChapterAnalysis.model_validate(
                _normalize_analysis_findings(_parse_json(response, "analysis"))
            )
        except Exception:
            raise JobBudgetExceeded("invalid_output", "Validation returned an invalid result.") from None
        contract = ChapterContract.model_validate(draft.contract)
        sections = _sections_from_candidate(contract, draft.current_text)
        findings = _ensure_single_length_finding(
            _dedupe_findings(
                [
                *analysis.findings,
                *_local_findings(
                    context,
                    contract,
                    sections,
                    draft.current_text,
                    analysis,
                ),
                ]
            ),
            sections,
            draft.current_text,
            contract.target_word_count,
        )
        # Same relaxed bar as the main pipeline (see pipeline._HARD_BLOCKING_CODES):
        # only a deterministic dealbreaker still blocks a manually-edited draft
        # from passing revalidation, not every subjective or polish-level finding.
        passed = not any(item.code in _HARD_BLOCKING_CODES for item in findings)
        validation = {
            "findings": [item.model_dump(mode="json") for item in findings],
            "passed": passed,
            "summary": analysis.summary,
        }
        await self._check_remaining_budget(job.id)
        async with self._session_factory() as session:
            async with session.begin():
                locked = await session.get(ChapterDraft, draft_id, with_for_update=True)
                locked_job = await session.get(GenerationJob, job.id, with_for_update=True)
                if locked is None or locked_job is None or locked.content_revision != expected_revision:
                    raise JobBudgetExceeded("stale_draft", "Draft changed before revalidation completed.")
                locked.validation_result = validation
                locked.validation_revision = locked.content_revision if passed else None
                locked_job.status = "running"
                locked_job.stage = "publication" if passed else "validation"
                if passed:
                    locked_job.stage_progress = {
                        **(locked_job.stage_progress or {}),
                        "revalidate_draft_id": draft_id,
                        "content_revision": expected_revision,
                        "analysis": analysis.model_dump(mode="json"),
                    }
                session.add(locked)
                session.add(locked_job)
        if passed:
            if job.id is None or draft_id is None:
                raise JobBudgetExceeded("draft_missing", "Draft revalidation could not be linked safely.")
            async with self._session_factory() as session:
                async with session.begin():
                    linked_job = await session.get(GenerationJob, job.id, with_for_update=True)
                    linked_job.stage_progress = {
                        **(linked_job.stage_progress or {}),
                        "revalidate_draft_id": draft_id,
                        "content_revision": expected_revision,
                    }
            await self._check_remaining_budget(job.id)
            await publish_draft(self._session_factory, job.id, draft_id, validation_draft_id=draft_id)
            # publish_draft marks the *original* generation job published (the
            # one that actually carries chain_remaining), not this revalidation
            # job -- an unattended overnight run must resume from there too,
            # not just when a chapter auto-publishes on its first attempt.
            await self._continue_chain(draft.generation_job_id)
        else:
            await self._finish(job.id, "warning_review")

    async def _load_context(
        self, story_id: int, job_id: int, *, allow_reranking: bool = True
    ):
        retrieval_query = await self._retrieval_query(job_id)
        async with self._session_factory() as session:
            job = await session.get(GenerationJob, job_id)
            progress = (job.stage_progress or {}) if job else {}
            use_style_reference = bool(progress.get("use_style_reference"))
            reference_book_id = progress.get("reference_book_id")
            if not isinstance(reference_book_id, int) or isinstance(reference_book_id, bool):
                reference_book_id = None
            return await build_story_context(
                session,
                story_id,
                reranker=(
                    _JobBudgetedTransport(self, job_id)
                    if allow_reranking and self._settings.OPENROUTER_RERANKER_MAX_CALLS > 0
                    else None
                ),
                retrieval_query=retrieval_query,
                include_style_reference=use_style_reference,
                reference_book_id=reference_book_id,
            )

    async def _retrieval_query(self, job_id: int) -> str | None:
        async with self._session_factory() as session:
            job = await session.get(GenerationJob, job_id)
            if job is None:
                return None
            progress = job.stage_progress or {}
            plan = progress.get("plan")
            contract = progress.get("contract")
            parts: list[str] = []
            if isinstance(plan, dict):
                parts.extend(str(plan.get(key, "")) for key in ("premise", "title"))
                objectives = plan.get("objectives", [])
                if isinstance(objectives, list):
                    parts.extend(str(item) for item in objectives[:20])
            if isinstance(contract, dict):
                beats = contract.get("required_beats", [])
                if isinstance(beats, list):
                    parts.extend(str(item) for item in beats[:30])
            query = " ".join(part.strip() for part in parts if part.strip())
            return query[:2000] or job.steering

    async def _claim(self, job_id: int) -> GenerationJob | None:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None or job.status != "queued":
                    return None
                job.status = "running"
                job.attempt_count += 1
                job.started_at = job.started_at or datetime.now(timezone.utc)
                session.add(job)
            return job

    async def _invoke(self, job_id: int, role: str, **kwargs: Any):
        retry_used = False
        transient_retry_used = False
        while True:
            remaining_seconds = await self._reserve_call(job_id, role)
            try:
                timeout = min(
                    remaining_seconds,
                    float(self._settings.OPENROUTER_REQUEST_TIMEOUT_SECONDS),
                )
                async with asyncio.timeout(timeout):
                    response = await self._transport.complete(role, **kwargs)
                await self._mark_response_received(job_id, getattr(response.metadata, "cost_usd", None))
                return response
            except TimeoutError:
                if role == "reranker" or retry_used or self._settings.OPENROUTER_AMBIGUOUS_RETRY_MAX < 1:
                    raise TransportError() from None
                retry_used = True
                await self._record_ambiguous_retry(job_id, role)
            except TransportError:
                if role == "reranker" or retry_used or self._settings.OPENROUTER_AMBIGUOUS_RETRY_MAX < 1:
                    raise
                retry_used = True
                await self._record_ambiguous_retry(job_id, role)
            except (RateLimitError, ServiceUnavailableError, ProviderServerError) as exc:
                if role == "reranker" or transient_retry_used:
                    raise
                delay = exc.retry_after_seconds
                if delay is None:
                    delay = 1.0
                if delay <= 0 or delay > 86_400:
                    raise
                remaining = await self._check_remaining_budget(job_id)
                if delay >= remaining:
                    raise JobBudgetExceeded(
                        "runtime_exhausted",
                        "The retry delay exceeds the remaining generation runtime.",
                    ) from None
                transient_retry_used = True
                await asyncio.sleep(delay)
            except OpenRouterError:
                raise

    async def _reserve_call(self, job_id: int, role: str) -> float:
        if role not in ROLE_COUNTERS:
            raise JobBudgetExceeded("invalid_role", "Generation requested an unavailable provider role.")
        counter, role_limit_name = ROLE_COUNTERS[role]
        now = datetime.now(timezone.utc)
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None or job.status != "running" or job.cancellation_requested:
                    raise asyncio.CancelledError
                if job.stage is None:
                    job.stage = "retrieval"
                if job.started_at is not None:
                    started = job.started_at
                    if started.tzinfo is None:
                        started = started.replace(tzinfo=timezone.utc)
                    elapsed = (now - started).total_seconds()
                    if elapsed >= self._settings.OPENROUTER_JOB_TIMEOUT_MINUTES * 60:
                        raise JobBudgetExceeded("runtime_exhausted", "The generation runtime limit was reached.")
                else:
                    elapsed = 0.0
                role_limit = getattr(self._settings, role_limit_name)
                if job.provider_call_count >= self._settings.OPENROUTER_MAX_CALLS:
                    raise JobBudgetExceeded("call_budget_exhausted", "The provider call limit was reached.")
                if getattr(job, counter) >= role_limit:
                    raise JobBudgetExceeded("role_budget_exhausted", f"The {role} call limit was reached.")
                job.provider_call_count += 1
                setattr(job, counter, getattr(job, counter) + 1)
                job.stage_progress = {
                    **(job.stage_progress or {}),
                    "durable_budget": {
                        "provider_call_count": job.provider_call_count,
                        "max_calls": self._settings.OPENROUTER_MAX_CALLS,
                        "writer_call_count": job.writer_call_count,
                        "brain_call_count": job.brain_call_count,
                        "analysis_call_count": job.analysis_call_count,
                        "reranker_call_count": job.reranker_call_count,
                    },
                }
                old_flight = (job.recovery_metadata or {}).get("in_flight", {})
                ambiguous_retries = (
                    old_flight.get("ambiguous_retries", 0)
                    if isinstance(old_flight, dict) and old_flight.get("role") == role
                    else 0
                )
                job.recovery_metadata = {
                    **(job.recovery_metadata or {}),
                    "in_flight": {
                        "role": role,
                        "started_at": now.isoformat(),
                        "ambiguous_retries": ambiguous_retries,
                        "response_received": False,
                        "completed_stage": job.recovery_metadata.get("last_completed_stage") if job.recovery_metadata else None,
                    },
                }
                session.add(job)
                return max(0.001, self._settings.OPENROUTER_JOB_TIMEOUT_MINUTES * 60 - elapsed)

    async def _check_remaining_budget(self, job_id: int) -> float:
        async with self._session_factory() as session:
            job = await session.get(GenerationJob, job_id)
        if job is None:
            raise JobBudgetExceeded("job_missing", "Generation job is no longer available.")
        if job.status != "running" or job.cancellation_requested:
            raise JobBudgetExceeded("cancelled", "The generation job is no longer running.")
        if job.started_at is None:
            return self._settings.OPENROUTER_JOB_TIMEOUT_MINUTES * 60.0
        started = job.started_at
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        remaining = (
            self._settings.OPENROUTER_JOB_TIMEOUT_MINUTES * 60.0
            - (datetime.now(timezone.utc) - started).total_seconds()
        )
        if remaining <= 0:
            raise JobBudgetExceeded("runtime_exhausted", "The generation runtime limit was reached.")
        return remaining

    async def _clear_in_flight(self, job_id: int) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None:
                    return
                metadata = dict(job.recovery_metadata or {})
                metadata.pop("in_flight", None)
                job.recovery_metadata = metadata
                session.add(job)

    async def _mark_response_received(self, job_id: int, cost_usd: float | None = None) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None:
                    return
                metadata = dict(job.recovery_metadata or {})
                flight = dict(metadata.get("in_flight") or {})
                changed = False
                if flight:
                    flight["response_received"] = True
                    metadata["in_flight"] = flight
                    changed = True
                if cost_usd is not None:
                    running_total = metadata.get("total_cost_usd", 0.0)
                    if not isinstance(running_total, (int, float)) or isinstance(running_total, bool):
                        running_total = 0.0
                    metadata["total_cost_usd"] = running_total + cost_usd
                    changed = True
                if changed:
                    job.recovery_metadata = metadata
                    session.add(job)

    async def _request_cancel(self, job_id: int) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is not None and job.status in {"queued", "running"}:
                    job.cancellation_requested = True
                    session.add(job)

    async def _record_ambiguous_retry(self, job_id: int, role: str) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None:
                    raise JobBudgetExceeded("job_missing", "Generation job is no longer available.")
                metadata = dict(job.recovery_metadata or {})
                flight = dict(metadata.get("in_flight") or {})
                if (
                    flight.get("role") != role
                    or flight.get("response_received")
                    or flight.get("ambiguous_retries", 0) >= 1
                ):
                    raise JobBudgetExceeded("ambiguous_retry_exhausted", "An ambiguous provider request could not be retried safely.")
                flight["ambiguous_retries"] = 1
                metadata["in_flight"] = flight
                job.recovery_metadata = metadata
                session.add(job)

    async def _persist_artifact(self, job_id: int, stage: str, value: Any) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None or job.status != "running" or job.cancellation_requested:
                    raise asyncio.CancelledError
                job.stage = (
                    "writing" if stage == "sections" else
                    stage if stage in {"retrieval", "plan", "contract", "writing", "validation", "revision", "publication"}
                    else job.stage
                )
                progress = dict(job.stage_progress or {})
                if stage == "revision":
                    job.revision_count += 1
                    progress["revision_count"] = job.revision_count
                    metadata = dict(job.recovery_metadata or {})
                    flight = dict(metadata.get("in_flight") or {})
                    flight["completed_stage"] = metadata.get("last_completed_stage")
                    metadata["in_flight"] = flight
                    job.recovery_metadata = metadata
                progress[stage] = value
                if stage == "plan" and isinstance(value, dict):
                    progress["proposed_title"] = value.get("title")
                job.stage_progress = progress
                draft_result = await session.exec(
                    select(ChapterDraft)
                    .where(ChapterDraft.generation_job_id == job_id)
                    .with_for_update()
                )
                draft = draft_result.first()
                if stage in {"plan", "contract", "sections", "validation"}:
                    if draft is None:
                        draft = ChapterDraft(story_id=job.story_id, generation_job_id=job_id)
                    if stage == "plan" and isinstance(value, dict):
                        draft.plan = value
                        draft.proposed_title = value.get("title")
                    elif stage == "contract":
                        draft.contract = value
                    elif stage == "sections" and isinstance(value, list):
                        draft.sections = value
                        draft.current_text = "\n\n".join(
                            item.get("text", "")
                            for item in value
                            if isinstance(item, dict)
                        ).strip()
                    elif stage == "validation":
                        draft.validation_result = value
                        draft.validation_revision = (
                            draft.content_revision if isinstance(value, dict) and value.get("passed") else None
                        )
                    session.add(draft)
                metadata = dict(job.recovery_metadata or {})
                flight = metadata.get("in_flight")
                if isinstance(flight, dict) and flight.get("response_received"):
                    metadata.pop("in_flight", None)
                metadata["last_completed_stage"] = stage
                job.recovery_metadata = metadata
                session.add(job)

    async def _save_draft(self, job_id: int, result: Any) -> ChapterDraft:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None or job.cancellation_requested:
                    raise asyncio.CancelledError
                draft_result = await session.exec(
                    select(ChapterDraft).where(ChapterDraft.generation_job_id == job_id).with_for_update()
                )
                draft = draft_result.first()
                if draft is None:
                    draft = ChapterDraft(story_id=job.story_id, generation_job_id=job_id)
                draft.proposed_title = result.plan.title
                draft.plan = result.plan.model_dump(mode="json")
                draft.contract = result.contract.model_dump(mode="json")
                draft.sections = [item.model_dump(mode="json") for item in result.sections]
                draft.current_text = result.current_text
                draft.content_revision += 1
                draft.validation_result = result.validation.model_dump(mode="json")
                draft.validation_revision = draft.content_revision if result.validation.passed else None
                job.stage_progress = {
                    **(job.stage_progress or {}),
                    "summary": result.summary,
                    "analysis": result.analysis.model_dump(mode="json"),
                }
                session.add(draft)
                session.add(job)
                await session.flush()
            return draft

    async def _finish(self, job_id: int, status: str) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None or job.status in {"published", "cancelled", "failed"}:
                    return
                job.status = status
                job.finished_at = datetime.now(timezone.utc)
                session.add(job)

    async def _finish_cancelled(self, job_id: int) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is not None and job.status != "published":
                    job.status = "cancelled"
                    job.cancellation_requested = True
                    job.finished_at = datetime.now(timezone.utc)
                    session.add(job)

    async def _finish_with_draft(self, job_id: int, category: str, message: str) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None or job.status in {"published", "cancelled"}:
                    return
                result = await session.exec(
                    select(ChapterDraft).where(ChapterDraft.generation_job_id == job_id).with_for_update()
                )
                draft = result.first()
                job.status = "warning_review" if draft is not None else "failed"
                job.error_category = category[:80]
                job.error_message = message[:500]
                job.finished_at = datetime.now(timezone.utc)
                session.add(job)

    async def cancel(self, job_id: int) -> None:
        """Stop local work best-effort after the durable cancellation commits."""
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()

    async def _recover_interrupted(self, job_id: int) -> bool:
        async with self._session_factory() as session:
            async with session.begin():
                job = await session.get(GenerationJob, job_id, with_for_update=True)
                if job is None or job.status != "running":
                    return False
                result = await session.exec(
                    select(ChapterDraft).where(ChapterDraft.generation_job_id == job_id)
                )
                draft = result.first()
                job.status = "warning_review" if draft is not None else "failed"
                job.error_category = "interrupted_after_restart"
                job.error_message = (
                    "Generation stopped after an application restart. Review saved artifacts before retrying."
                )
                job.finished_at = datetime.now(timezone.utc)
                metadata = dict(job.recovery_metadata or {})
                flight = dict(metadata.get("in_flight") or {})
                if flight and (
                    flight.get("response_received")
                    or flight.get("ambiguous_retries", 0) >= self._settings.OPENROUTER_AMBIGUOUS_RETRY_MAX
                ):
                    job.status = "warning_review" if draft is not None else "failed"
                    job.error_category = "ambiguous_retry_exhausted"
                    job.error_message = "An interrupted provider request could not be retried safely."
                    job.finished_at = datetime.now(timezone.utc)
                    resumable = False
                else:
                    if flight:
                        if not flight.get("response_received"):
                            flight["ambiguous_retries"] = int(flight.get("ambiguous_retries", 0)) + 1
                        flight["response_received"] = False
                        metadata["in_flight"] = flight
                    job.status = "queued"
                    job.error_category = None
                    job.error_message = None
                    job.finished_at = None
                    metadata["recovery_attempts"] = int(metadata.get("recovery_attempts", 0)) + 1
                    resumable = True
                job.recovery_metadata = metadata
                session.add(job)
                return resumable


def _safe_error(exc: Exception) -> tuple[str, str]:
    known = {
        "ConfigurationError": ("provider_configuration", "The generation provider is not configured."),
        "AuthenticationError": ("provider_authentication", "The generation provider rejected its credentials."),
        "ClientRequestError": ("provider_request", "The generation provider rejected a request."),
        "ModelDeniedError": ("provider_model", "The configured generation model is unavailable."),
        "NoCreditsError": ("provider_credits", "The generation provider has no available credits."),
        "RateLimitError": ("provider_rate_limit", "The generation provider rate limit was reached."),
        "ServiceUnavailableError": ("provider_unavailable", "The generation provider is temporarily unavailable."),
        "ProviderServerError": ("provider_error", "The generation provider returned an error."),
        "TransportError": ("provider_timeout", "The generation provider request outcome is uncertain."),
        "ResponseError": ("provider_response", "The generation provider returned an invalid response."),
    }
    if type(exc).__name__ in known:
        return known[type(exc).__name__]
    if isinstance(exc, JobBudgetExceeded):
        return exc.category, str(exc)
    return "generation_failed", "Generation stopped before completion. Review the saved artifacts or retry."


class _JobBudgetedTransport:
    """Route reranking through the exact durable job budget path."""

    def __init__(self, runner: GenerationRunner, job_id: int) -> None:
        self._runner = runner
        self._job_id = job_id

    async def complete(self, role: str, **kwargs: Any):
        if role != "reranker":
            raise JobBudgetExceeded("invalid_role", "Context reranking requested an invalid provider role.")
        return await self._runner._invoke(self._job_id, role, **kwargs)
