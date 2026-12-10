"""Story-wide provider spend, summed across every job the story has ever had."""

from contextlib import asynccontextmanager
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_novel.db.main import get_db
from ai_novel.models.main import GenerationJob, Story
from ai_novel.routes.generation import router as generation_router
from ai_novel.services.generation.jobs import total_generation_cost


class _Result:
    def __init__(self, values):
        self.values = values

    def all(self):
        return list(self.values)

    def first(self):
        return self.values[0] if self.values else None


class _FakeSession:
    def __init__(self):
        self.rows = {Story: [], GenerationJob: []}

    async def exec(self, statement):
        model = statement.column_descriptions[0]["entity"]
        rows = list(self.rows.get(model, []))
        where = statement.whereclause
        expressions = (
            []
            if where is None
            else list(where.clauses)
            if hasattr(where, "clauses")
            else [where]
        )
        for expression in expressions:
            name = expression.left.name
            value = expression.right.value
            rows = [row for row in rows if getattr(row, name) == value]
        return _Result(rows)

    @asynccontextmanager
    async def begin(self):
        yield self


class TotalGenerationCostServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_sums_recovery_metadata_cost_across_every_job(self):
        session = _FakeSession()
        session.rows[GenerationJob] = [
            GenerationJob(id=1, story_id=5, recovery_metadata={"total_cost_usd": 0.0012}),
            GenerationJob(id=2, story_id=5, recovery_metadata={"total_cost_usd": 0.0034}),
            GenerationJob(id=3, story_id=5, recovery_metadata={}),
            GenerationJob(id=4, story_id=9, recovery_metadata={"total_cost_usd": 5.0}),
        ]

        total = await total_generation_cost(session, 5)

        self.assertAlmostEqual(total, 0.0046)

    async def test_story_with_no_jobs_costs_nothing(self):
        session = _FakeSession()

        self.assertEqual(await total_generation_cost(session, 1), 0.0)


class GenerationCostRouteTests(unittest.TestCase):
    def setUp(self):
        self.session = _FakeSession()
        app = FastAPI()
        app.include_router(generation_router)

        async def override_get_db():
            yield self.session

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    def test_cost_route_returns_the_summed_total(self):
        self.session.rows[Story] = [Story(id=5, display_name="A")]
        self.session.rows[GenerationJob] = [
            GenerationJob(id=1, story_id=5, recovery_metadata={"total_cost_usd": 0.001}),
            GenerationJob(id=2, story_id=5, recovery_metadata={"total_cost_usd": 0.002}),
        ]

        response = self.client.get("/stories/5/generation/cost")

        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(response.json()["total_cost_usd"], 0.003)

    def test_cost_route_404s_for_unknown_story(self):
        response = self.client.get("/stories/999/generation/cost")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
