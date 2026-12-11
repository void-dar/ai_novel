import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from ai_novel.services.generation import runner as r


class Session:
    def __init__(self, job):
        self.job = job

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def begin(self):
        return self

    async def get(self, model, job_id, **kwargs):
        return self.job

    def add(self, row):
        pass


def run(progress, category):
    job = SimpleNamespace(stage_progress=dict(progress), story_id=2, steering=None)
    runner = r.GenerationRunner(lambda: Session(job), None, None)
    runner.enqueue = AsyncMock()
    start = AsyncMock(return_value=SimpleNamespace(id=9))
    with patch("ai_novel.services.generation.jobs.start_job", start):
        handled = asyncio.run(runner._keep_chain_alive(1, category, delay=0))
    return handled, start


class UnattendedTests(unittest.TestCase):
    def test_a_stalled_chapter_is_restarted(self):
        handled, start = run({"chain_remaining": 40}, "provider_timeout")
        self.assertTrue(handled)
        self.assertEqual(start.await_args.kwargs["chain_remaining"], 40)
        self.assertFalse(start.await_args.kwargs["discard_previous_attempt"])

    def test_failed_checks_and_repeated_stalls_start_over(self):
        for progress, category in (
            ({"chain_remaining": 4}, "generation_failed"),
            ({"chain_remaining": 4, "chain_retry_count": 3}, "provider_timeout"),
        ):
            _, start = run(progress, category)
            self.assertTrue(start.await_args.kwargs["discard_previous_attempt"])

    def test_no_credit_ends_the_run_and_single_chapters_are_left_alone(self):
        handled, start = run({"chain_remaining": 4}, "provider_credits")
        self.assertTrue(handled)
        start.assert_not_awaited()
        self.assertFalse(run({}, "provider_timeout")[0])
