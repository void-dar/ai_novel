"""Durable per-role provider budget mapping checks."""

import unittest
from pathlib import Path

from ai_novel.models.main import GenerationJob
from ai_novel.services.generation.jobs import ActiveJobConflict
from ai_novel.services.generation.runner import ROLE_COUNTERS


class GenerationJobBudgetTests(unittest.TestCase):
    def test_reranker_has_its_own_durable_job_counter_and_configured_ceiling(self):
        self.assertEqual(
            ROLE_COUNTERS["reranker"],
            ("reranker_call_count", "OPENROUTER_RERANKER_MAX_CALLS"),
        )

    def test_reranker_is_charged_through_shared_durable_reservation(self):
        runner_source = (Path(__file__).parents[1] / "services" / "generation" / "runner.py").read_text()
        self.assertIn('"reranker": ("reranker_call_count", "OPENROUTER_RERANKER_MAX_CALLS")', runner_source)
        self.assertIn("return await self._runner._invoke(self._job_id, role, **kwargs)", runner_source)
        self.assertIn("remaining_seconds = await self._reserve_call(job_id, role)", runner_source)


class ActiveJobConflictTests(unittest.TestCase):
    def test_job_id_and_status_are_captured_as_plain_values(self):
        # Production incident: start_job raises this inside a `session.begin()`
        # block, so by the time a route handler's `except` clause runs, the
        # block's rollback-on-exception has expired the job's ORM attributes.
        # Reading exc.job.id / exc.job.status there triggers a lazy reload
        # with no async context to run it in, crashing with
        # sqlalchemy.exc.MissingGreenlet instead of returning a clean 409.
        # job_id/job_status must be plain values captured at construction
        # time, not a property that re-reads the (possibly expired) job.
        job = GenerationJob(id=42, story_id=1, status="running")

        exc = ActiveJobConflict(job)

        self.assertEqual(exc.job_id, 42)
        self.assertEqual(exc.job_status, "running")


if __name__ == "__main__":
    unittest.main()
