"""Unattended multi-chapter chain-continuation contracts.

Consistent with this project's existing style for hard-to-integration-test
transactional guarantees (see test_generation_publication.py), these are
source-pattern assertions rather than a live-database integration test.
"""

from pathlib import Path
import unittest


RUNNER = Path(__file__).parents[1] / "services" / "generation" / "runner.py"
JOBS = Path(__file__).parents[1] / "services" / "generation" / "jobs.py"
ROUTES = Path(__file__).parents[1] / "routes" / "generation.py"
SCHEMAS = Path(__file__).parents[1] / "schemas" / "generation.py"


class GenerationChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner_source = RUNNER.read_text(encoding="utf-8")
        cls.jobs_source = JOBS.read_text(encoding="utf-8")
        cls.routes_source = ROUTES.read_text(encoding="utf-8")
        cls.schemas_source = SCHEMAS.read_text(encoding="utf-8")

    def test_chapter_count_is_bounded_and_wired_to_chain_remaining(self):
        self.assertIn("chapter_count: int = Field(default=1, ge=1, le=100)", self.schemas_source)
        self.assertIn("chain_remaining=payload.chapter_count - 1", self.routes_source)

    def test_discard_previous_attempt_flag_is_wired_from_the_route_through_to_start_job(self):
        self.assertIn(
            "discard_previous_attempt: bool = Field(default=False)", self.schemas_source
        )
        self.assertIn(
            "discard_previous_attempt=payload.discard_previous_attempt", self.routes_source
        )

    def test_start_job_persists_chain_remaining_only_when_positive(self):
        self.assertIn('if chain_remaining > 0:', self.jobs_source)
        self.assertIn('progress["chain_remaining"] = chain_remaining', self.jobs_source)

    def test_chain_only_continues_after_a_real_publish(self):
        # The call site is inside the branch that already invoked publish_draft,
        # not in the warning_review or exception branches.
        published_branch = self.runner_source.split(
            'if result.status == "published" and draft.id is not None:'
        )[1].split("elif result.status")[0]
        self.assertIn("await publish_draft(", published_branch)
        self.assertIn("await self._continue_chain(job_id)", published_branch)

    def test_chain_continuation_never_propagates_a_failure(self):
        body = self.runner_source.split("async def _continue_chain")[1].split(
            "async def _run_revalidation"
        )[0]
        self.assertIn("except asyncio.CancelledError:\n            raise", body)
        self.assertIn("except Exception:", body)
        self.assertIn("logger.exception", body)

    def test_chain_stops_when_no_remaining_count_or_job_missing(self):
        body = self.runner_source.split("async def _continue_chain")[1].split(
            "async def _run_revalidation"
        )[0]
        self.assertIn("if job is None:\n                    return", body)
        self.assertIn(
            "if not isinstance(remaining, int) or isinstance(remaining, bool) or remaining <= 0:\n                    return",
            body,
        )

    def test_chain_continuation_carries_steering_and_decrements_remaining(self):
        body = self.runner_source.split("async def _continue_chain")[1].split(
            "async def _run_revalidation"
        )[0]
        self.assertIn("story_id, steering, chain_remaining=remaining - 1", body)

    def test_an_active_job_conflict_stops_the_chain_without_raising(self):
        body = self.runner_source.split("async def _continue_chain")[1].split(
            "async def _run_revalidation"
        )[0]
        self.assertIn("except ActiveJobConflict:", body)

    def test_transient_failures_are_bounded_and_retried_regardless_of_chain(self):
        self.assertIn(
            "await self._retry_after_transient_failure(job_id, exc.category)", self.runner_source
        )
        self.assertIn(
            "await self._retry_after_transient_failure(job_id, category)", self.runner_source
        )
        body = self.runner_source.split("async def _retry_after_transient_failure")[1].split(
            "async def _run_revalidation"
        )[0]
        self.assertIn("if category not in _TRANSIENT_RETRY_CATEGORIES:\n            return", body)
        self.assertIn("retry_count >= _MAX_TRANSIENT_RETRIES", body)
        self.assertIn("except ActiveJobConflict:", body)
        self.assertIn("except Exception:", body)

    def test_transient_retry_categories_are_infra_only_not_content_failures(self):
        categories_block = self.runner_source.split("_TRANSIENT_RETRY_CATEGORIES = {")[1].split(
            "}"
        )[0]
        for expected in (
            "provider_unavailable",
            "provider_rate_limit",
            "provider_timeout",
            "provider_error",
            "runtime_exhausted",
            # An empty/invalid 2xx response is model-sampling flakiness
            # (confirmed by direct testing: the identical request returned
            # empty content on some runs and full content on others at the
            # same token budget), so it belongs with the other infra retries.
            "provider_response",
        ):
            self.assertIn(expected, categories_block)
        # Content/schema failures must never trigger an automatic retry loop.
        for excluded in ("generation_failed", "invalid_output"):
            self.assertNotIn(excluded, categories_block)

    def test_start_job_carries_forward_the_last_drafted_state_of_an_unpublished_attempt(self):
        # Whatever stopped the previous attempt (crash, provider rejection,
        # cancel), the next one should pick up after the last complete
        # section instead of re-writing the whole chapter from scratch.
        start_job_body = self.jobs_source.split("async def start_job(")[1].split(
            "async def get_job"
        )[0]
        self.assertIn(
            "else await _carried_forward_progress(session, story_id)", start_job_body
        )
        # A regenerate-from-scratch request must skip that carry-forward.
        self.assertIn(
            "{} if discard_previous_attempt", start_job_body
        )
        body = self.jobs_source.split("async def _carried_forward_progress")[1]
        self.assertIn(
            'previous.status not in {"warning_review", "failed", "cancelled"}', body
        )
        # Reads the prior job's own stage_progress, not its ChapterDraft's
        # plan/contract columns: those columns only get (re)written when a
        # stage is freshly generated, so a job that itself resumed cleanly
        # (inheriting a plan/contract without regenerating them) would leave
        # its own draft's columns stale/empty despite having a fully
        # populated stage_progress -- a real bug caught by live testing.
        self.assertIn("prior_progress = previous.stage_progress or {}", body)
        self.assertIn('plan = prior_progress.get("plan")', body)
        self.assertIn('contract = prior_progress.get("contract")', body)
        self.assertIn('sections = prior_progress.get("sections")', body)
        self.assertNotIn("draft.plan", body)
        self.assertNotIn("draft.contract", body)
        # A job that already published must never be treated as resumable:
        # "published" is deliberately absent from the resumable status set.
        condition = body.split("previous.status not in {")[1].split("}")[0]
        self.assertNotIn("published", condition)

    def test_manual_resume_inherits_style_reference_when_not_explicitly_set(self):
        # Production incident: a manual resume (POST /jobs) that omitted
        # use_style_reference silently turned style-reference mode off (the
        # schema default), even though the automatic chain-continuation path
        # (runner.py) always re-passes it -- only the human-initiated resume
        # was unsafe. The route must only pass an explicit bool through when
        # the caller actually set the field in the request body.
        self.assertIn("fields_set = payload.model_fields_set", self.routes_source)
        self.assertIn(
            'payload.use_style_reference if "use_style_reference" in fields_set else None',
            self.routes_source,
        )
        self.assertIn(
            'payload.reference_book_id if "reference_book_id" in fields_set else None',
            self.routes_source,
        )
        # start_job must resolve that None by inheriting from whatever the
        # carried-forward attempt was using, not by silently defaulting off.
        start_job_body = self.jobs_source.split("async def start_job(")[1].split(
            "async def get_job"
        )[0]
        self.assertIn("if use_style_reference is None:", start_job_body)
        self.assertIn(
            'use_style_reference = bool(progress.get("use_style_reference"))', start_job_body
        )
        # _carried_forward_progress must read the style flags ahead of the
        # plan/contract/sections gate, so they survive even a very-early
        # stall that never produced a plan.
        carried_body = self.jobs_source.split("async def _carried_forward_progress")[1].split(
            "async def _locked_job"
        )[0]
        style_flag_index = carried_body.index('prior_progress.get("use_style_reference")')
        plan_gate_index = carried_body.index('plan = prior_progress.get("plan")')
        self.assertLess(style_flag_index, plan_gate_index)

    def test_revalidation_publish_also_continues_the_chain(self):
        # publish_draft marks the *original* generation job published (the
        # one carrying chain_remaining), not the revalidation job itself --
        # an unattended overnight run must resume from there too, not only
        # when a chapter auto-publishes on its first attempt.
        body = self.runner_source.split("async def _run_revalidation")[1].split(
            "async def _load_context"
        )[0]
        self.assertIn("await publish_draft(", body)
        self.assertIn("await self._continue_chain(draft.generation_job_id)", body)

    def test_finish_helpers_never_overwrite_an_already_published_job(self):
        # Guards that make _continue_chain safe even if cancellation races with it.
        self.assertIn(
            'if job is None or job.status in {"published", "cancelled"}:',
            self.runner_source,
        )
        self.assertIn('job.status != "published"', self.runner_source)


if __name__ == "__main__":
    unittest.main()
