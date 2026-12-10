"""Story-scoped generation route contract checks."""

import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_novel.db.main import get_db
from ai_novel.routes.generation import router


class _FakeSession:
    async def exec(self, statement):
        return _Result([])


class _Result:
    def __init__(self, values):
        self.values = values

    def all(self):
        return self.values

    def first(self):
        return self.values[0] if self.values else None


class GenerationApiTests(unittest.TestCase):
    def test_cross_story_job_or_draft_ids_are_not_resolvable(self):
        app = FastAPI()
        app.include_router(router)

        async def fake_db():
            yield _FakeSession()

        app.dependency_overrides[get_db] = fake_db
        with TestClient(app) as client:
            job_response = client.get("/stories/1/generation/jobs/999")
            draft_response = client.get("/stories/1/generation/drafts/999")

        self.assertEqual(job_response.status_code, 404)
        self.assertEqual(draft_response.status_code, 404)

    def test_job_response_schema_does_not_include_provider_debug_fields(self):
        app = FastAPI()
        app.include_router(router)

        properties = app.openapi()["components"]["schemas"]["GenerationJobRead"]["properties"]
        self.assertNotIn("recovery_metadata", properties)
        self.assertNotIn("raw_prompt", properties)
        self.assertNotIn("provider_body", properties)


if __name__ == "__main__":
    unittest.main()
