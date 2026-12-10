"""Durable restart policy metadata contract tests."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from ai_novel.models.main import ChapterDraft, GenerationJob
from ai_novel.services.generation.context import ContextBundle
from ai_novel.services.generation.runner import ROLE_COUNTERS, GenerationRunner


class GenerationRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def test_all_provider_roles_are_budgeted_including_the_reranker(self):
        self.assertEqual(
            set(ROLE_COUNTERS), {"writer", "reviser", "brain", "analysis", "reranker", "proofreader"}
        )

    def test_completed_response_marker_prevents_silent_recovery_retry(self):
        source = (Path(__file__).parents[1] / "services" / "generation" / "runner.py").read_text()
        self.assertIn('flight["response_received"] = True', source)
        self.assertIn('flight.get("response_received")', source)
        self.assertIn('flight["ambiguous_retries"] = int(flight.get("ambiguous_retries", 0)) + 1', source)
        self.assertIn('flight.get("response_received")', source[source.index("async def _recover_interrupted"):])

    async def test_revalidation_emits_one_canonical_length_warning(self):
        draft = SimpleNamespace(
            id=7,
            story_id=3,
            content_revision=4,
            validation_result=None,
            validation_revision=None,
            plan={
                "title": "The Crossing",
                "premise": "The travelers cross the pass.",
                "objectives": ["Reach the pass"],
                "developments": [],
            },
            contract={
                "target_word_count": 6000,
                "required_beats": ["reach the pass"],
                "sections": ["Opening"],
                "continuity_constraints": [],
                "changes_to_validate": [],
            },
            # No terminal punctuation: also a hard-blocking incomplete ending
            # (see pipeline._HARD_BLOCKING_CODES), so this still lands in
            # warning_review under the relaxed pass/fail gate -- a below-target
            # warning alone no longer blocks publication on its own.
            current_text="Opening\nThey reach the pass",
        )
        job = SimpleNamespace(
            id=11,
            story_id=3,
            steering=None,
            status="running",
            stage="validation",
            stage_progress={"revalidate_draft_id": 7, "content_revision": 4},
        )
        runner = _RevalidationRunner(draft, job)
        await runner._run_revalidation(job)

        codes = [item["code"] for item in draft.validation_result["findings"]]
        self.assertEqual(codes.count("length.below_target"), 1)
        self.assertNotIn("length.too_short", codes)
        self.assertFalse(draft.validation_result["passed"])
        self.assertEqual(runner.finished_status, "warning_review")


class _RevalidationRunner(GenerationRunner):
    """Exercise the durable revalidation path with a deterministic analysis."""

    def __init__(self, draft, job):
        factory = lambda: _FakeSession(draft, job)
        super().__init__(factory, transport=None, settings=SimpleNamespace())
        self._draft = draft
        self._job = job
        self.finished_status = None

    async def _check_remaining_budget(self, job_id):
        return 60.0

    async def _load_context(self, story_id, job_id, *, allow_reranking=True):
        return ContextBundle(
            story_id=story_id,
            story_name="Test story",
            specification_id=4,
            specification={"target_chapter_words": 6000},
            chapters=(),
            entities=(),
            appearances=(),
            chunks=(),
            sources=(),
        )

    async def _invoke(self, job_id, role, **kwargs):
        return _TextResult(json.dumps({
            "findings": [{
                "severity": "warning",
                "category": "length",
                "code": "length.too_short",
                "message": "Model-provided alternate length warning",
                "location": None,
                "blocking": False,
            }],
            "summary": "The candidate needs more words.",
        }))

    async def _finish(self, job_id, status):
        self.finished_status = status


class _TextResult:
    def __init__(self, text):
        self.text = text


class _Rows:
    def __init__(self, value):
        self.value = value

    def first(self):
        return self.value


class _Transaction:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


class _FakeSession:
    def __init__(self, draft, job):
        self._draft = draft
        self._job = job

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    def begin(self):
        return _Transaction()

    async def exec(self, _statement):
        return _Rows(self._draft)

    async def get(self, model, _pk, **_kwargs):
        return self._draft if model is ChapterDraft else self._job

    def add(self, _obj):
        return None


if __name__ == "__main__":
    unittest.main()
