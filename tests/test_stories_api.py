from contextlib import asynccontextmanager
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_novel.db.main import get_db
from ai_novel.models.main import (
    Chapter,
    ChapterDraft,
    GenerationJob,
    NovelSpecification,
    ReferenceBook,
    ReferenceChunk,
    Story,
)
from ai_novel.routes.stories import router as stories_router


class _Result:
    def __init__(self, values):
        self.values = values

    def all(self):
        return list(self.values)

    def first(self):
        return self.values[0] if self.values else None

    def scalar_one_or_none(self):
        return self.first()


class _FakeSession:
    """Small in-memory AsyncSession substitute; no database connection is made."""

    def __init__(self):
        self.rows = {
            Story: [],
            NovelSpecification: [],
            Chapter: [],
            ChapterDraft: [],
            GenerationJob: [],
            ReferenceBook: [],
            ReferenceChunk: [],
        }
        self.next_ids = {model: 1 for model in self.rows}
        self.query_events = []
        self.transaction_depth = 0
        self.query_transaction_states = []

    async def exec(self, statement):
        model = statement.column_descriptions[0]["entity"]
        self.query_events.append((model, statement._for_update_arg is not None))
        self.query_transaction_states.append(self.transaction_depth > 0)
        rows = list(self.rows[model])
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
        order_by = statement._order_by_clauses
        if order_by:
            name = (
                order_by[0].element.name
                if hasattr(order_by[0], "element")
                else order_by[0].name
            )
            rows.sort(key=lambda row: getattr(row, name))
        return _Result(rows)

    def add(self, row):
        if row not in self.rows[type(row)]:
            self.rows[type(row)].append(row)

    async def delete(self, row):
        rows = self.rows[type(row)]
        if row in rows:
            rows.remove(row)

    async def flush(self):
        for model, rows in self.rows.items():
            for row in rows:
                if row.id is None:
                    row.id = self.next_ids[model]
                    self.next_ids[model] += 1

    async def refresh(self, _row):
        return None

    @asynccontextmanager
    async def begin(self):
        original_rows = {model: list(rows) for model, rows in self.rows.items()}
        original_values = {
            id(row): dict(row.__dict__)
            for rows in self.rows.values()
            for row in rows
        }
        try:
            self.transaction_depth += 1
            yield self
            await self.flush()
        except Exception:
            self.rows = original_rows
            for rows in self.rows.values():
                for row in rows:
                    row.__dict__.clear()
                    row.__dict__.update(original_values[id(row)])
            raise
        finally:
            self.transaction_depth -= 1


class StoriesApiTests(unittest.TestCase):
    def setUp(self):
        self.session = _FakeSession()
        app = FastAPI()
        app.include_router(stories_router)

        async def override_get_db():
            yield self.session

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    def test_empty_stories_collection_is_an_empty_list(self):
        response = self.client.get("/stories")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

    def test_create_story_with_partial_specification_and_retrieve_it(self):
        response = self.client.post(
            "/stories",
            json={
                "display_name": "Workspace",
                "specification": {
                    "schema_version": 3,
                    "data": {"title": "Novel", "custom_rule": "retain this"},
                    "source": "user",
                    "provenance": {"import": "notes"},
                },
            },
        )

        self.assertEqual(response.status_code, 201)
        story_id = response.json()["id"]
        self.assertEqual(response.json()["display_name"], "Workspace")
        self.assertEqual(self.client.get(f"/stories/{story_id}").status_code, 200)
        spec_response = self.client.get(f"/stories/{story_id}/specification")
        self.assertEqual(spec_response.status_code, 200)
        self.assertEqual(spec_response.json()["schema_version"], 3)
        self.assertEqual(spec_response.json()["data"]["target_chapter_words"], 6000)
        self.assertEqual(
            set(self.session.rows[NovelSpecification][0].data),
            {"title", "custom_rule", "target_chapter_words"},
        )
        self.assertEqual(spec_response.json()["data"]["custom_rule"], "retain this")
        self.assertEqual(spec_response.json()["provenance"], {"import": "notes"})
        self.assertEqual(self.client.get("/stories").json()[0]["id"], story_id)

    def test_create_story_without_specification_is_allowed(self):
        response = self.client.post("/stories", json={"display_name": "Bare"})

        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.client.get("/stories").json()[0]["display_name"], "Bare")
        self.assertEqual(self.session.rows[NovelSpecification], [])
        self.assertEqual(self.client.get("/stories/1/specification").status_code, 404)

    def test_create_specification_preserves_explicit_target_words(self):
        response = self.client.post(
            "/stories",
            json={
                "display_name": "Workspace",
                "specification": {"data": {"target_chapter_words": 900}},
            },
        )

        self.assertEqual(response.status_code, 201)
        specification = self.client.get("/stories/1/specification").json()
        self.assertEqual(specification["data"]["target_chapter_words"], 900)
        self.assertEqual(
            self.session.rows[NovelSpecification][0].data,
            {"target_chapter_words": 900},
        )

    def test_specification_replacement_omitting_target_uses_default(self):
        story_id = self.client.post(
            "/stories",
            json={
                "display_name": "Workspace",
                "specification": {"data": {"target_chapter_words": 1200}},
            },
        ).json()["id"]

        response = self.client.put(
            f"/stories/{story_id}/specification",
            json={"data": {"title": "Replacement", "custom_rule": "keep me"}},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["target_chapter_words"], 6000)
        self.assertEqual(
            self.session.rows[NovelSpecification][0].data,
            {
                "title": "Replacement",
                "custom_rule": "keep me",
                "target_chapter_words": 6000,
            },
        )

    def test_specification_update_preserves_custom_fields(self):
        story_id = self.client.post("/stories", json={"display_name": "Workspace"}).json()["id"]

        response = self.client.put(
            f"/stories/{story_id}/specification",
            json={
                "schema_version": 2,
                "data": {
                    "target_chapter_words": 900,
                    "custom_setting": ["one", "two"],
                    "custom_empty": None,
                },
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["schema_version"], 2)
        self.assertEqual(response.json()["data"]["custom_setting"], ["one", "two"])
        self.assertIsNone(response.json()["data"]["custom_empty"])

    def test_specification_update_locks_story_row_before_spec_lookup(self):
        story_id = self.client.post("/stories", json={"display_name": "Workspace"}).json()["id"]
        self.session.query_events.clear()
        self.session.query_transaction_states.clear()

        response = self.client.put(
            f"/stories/{story_id}/specification", json={"data": {"title": "Novel"}}
        )

        self.assertEqual(response.status_code, 200)
        story_query = self.session.query_events[0]
        specification_query = self.session.query_events[1]
        self.assertEqual(story_query, (Story, True))
        self.assertEqual(specification_query[0], NovelSpecification)
        self.assertTrue(self.session.query_transaction_states[0])

    def test_invalid_target_words_return_422_without_persisting_mutation(self):
        story_id = self.client.post("/stories", json={"display_name": "Workspace"}).json()["id"]
        accepted = self.client.put(
            f"/stories/{story_id}/specification",
            json={"data": {"target_chapter_words": 100000}},
        )
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(accepted.json()["data"]["target_chapter_words"], 100000)

        rejected = self.client.put(
            f"/stories/{story_id}/specification",
            json={"data": {"target_chapter_words": 100001}},
        )

        self.assertEqual(rejected.status_code, 422)
        stored = self.client.get(f"/stories/{story_id}/specification").json()
        self.assertEqual(stored["data"]["target_chapter_words"], 100000)

        zero_rejected = self.client.put(
            f"/stories/{story_id}/specification",
            json={"data": {"target_chapter_words": 0}},
        )
        self.assertEqual(zero_rejected.status_code, 422)

        boolean_rejected = self.client.put(
            f"/stories/{story_id}/specification",
            json={"data": {"target_chapter_words": True}},
        )
        self.assertEqual(boolean_rejected.status_code, 422)
        stored = self.client.get(f"/stories/{story_id}/specification").json()
        self.assertEqual(stored["data"]["target_chapter_words"], 100000)

    def test_unknown_story_and_specification_return_404(self):
        self.assertEqual(self.client.get("/stories/500").status_code, 404)
        self.assertEqual(self.client.get("/stories/500/specification").status_code, 404)
        self.assertEqual(
            self.client.put("/stories/500/specification", json={"data": {}}).status_code,
            404,
        )

    def test_rename_story_updates_display_name(self):
        story_id = self.client.post("/stories", json={"display_name": "Old name"}).json()["id"]

        response = self.client.put(f"/stories/{story_id}", json={"display_name": "New name"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["display_name"], "New name")
        self.assertEqual(self.client.get(f"/stories/{story_id}").json()["display_name"], "New name")

    def test_rename_unknown_story_returns_404(self):
        response = self.client.put("/stories/500", json={"display_name": "New name"})

        self.assertEqual(response.status_code, 404)

    def test_rename_rejects_blank_name(self):
        story_id = self.client.post("/stories", json={"display_name": "Keep me"}).json()["id"]

        response = self.client.put(f"/stories/{story_id}", json={"display_name": ""})

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get(f"/stories/{story_id}").json()["display_name"], "Keep me")

    def test_delete_empty_story_removes_it_and_its_throwaway_state(self):
        story_id = self.client.post("/stories", json={"display_name": "Scratch"}).json()["id"]
        self.session.add(GenerationJob(id=1, story_id=story_id, status="warning_review"))
        self.session.add(
            ChapterDraft(id=1, story_id=story_id, generation_job_id=1, sections=[])
        )
        self.session.add(ReferenceBook(id=1, title="Book", story_id=story_id))
        self.session.add(ReferenceChunk(id=1, reference_book_id=1, chunk_number=0, text="x"))

        response = self.client.delete(f"/stories/{story_id}")

        self.assertEqual(response.status_code, 204)
        self.assertEqual(self.client.get(f"/stories/{story_id}").status_code, 404)
        self.assertEqual(self.session.rows[GenerationJob], [])
        self.assertEqual(self.session.rows[ChapterDraft], [])
        self.assertEqual(self.session.rows[ReferenceBook], [])
        self.assertEqual(self.session.rows[ReferenceChunk], [])
        self.assertEqual(self.session.rows[NovelSpecification], [])

    def test_delete_story_with_a_published_chapter_is_blocked(self):
        story_id = self.client.post("/stories", json={"display_name": "Real novel"}).json()["id"]
        self.session.add(Chapter(id=1, story_id=story_id, number=1, title="One", text="Text"))

        response = self.client.delete(f"/stories/{story_id}")

        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.client.get(f"/stories/{story_id}").status_code, 200)
        self.assertEqual(len(self.session.rows[Chapter]), 1)

    def test_delete_unknown_story_returns_404(self):
        response = self.client.delete("/stories/500")

        self.assertEqual(response.status_code, 404)

if __name__ == "__main__":
    unittest.main()
