"""The legacy global generation endpoint must remain unavailable."""

import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_novel.routes.novel import router


class LegacyGenerationRouteTests(unittest.TestCase):
    def test_generate_returns_gone_without_a_persistence_dependency(self):
        app = FastAPI()
        app.include_router(router)

        with TestClient(app) as client:
            response = client.post("/story/generate", json={"prompt": "ignored"})

        self.assertEqual(response.status_code, 410)
        self.assertIn("/stories/{story_id}/generation/jobs", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
