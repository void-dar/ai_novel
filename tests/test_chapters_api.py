from contextlib import asynccontextmanager
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_novel.db.main import get_db
from ai_novel.models.main import (
    Chapter,
    ChapterAppearance,
    ChapterChunk,
    Character,
    Faction,
    Location,
    PowerSystem,
    Species,
)
from ai_novel.routes.chapters import router as chapters_router


class _Result:
    def __init__(self, values):
        self.values = values

    def all(self):
        return list(self.values)

    def first(self):
        return self.values[0] if self.values else None


class _FakeSession:
    def __init__(self):
        self.rows = {
            Chapter: [], ChapterChunk: [], ChapterAppearance: [],
            Character: [], Faction: [], Location: [], PowerSystem: [], Species: [],
        }
        self.transaction_depth = 0

    async def exec(self, statement):
        model = statement.column_descriptions[0]["entity"]
        rows = list(self.rows.get(model, self.rows.get(Chapter, [])))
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
            op = getattr(expression, "operator", None)
            if op is not None:
                rows = [row for row in rows if op(getattr(row, name), value)]
            else:
                rows = [row for row in rows if getattr(row, name) == value]
        order_by = statement._order_by_clauses
        if order_by:
            column = (
                order_by[0].element
                if hasattr(order_by[0], "element")
                else order_by[0]
            )
            rows.sort(key=lambda row: getattr(row, column.name))
        return _Result(rows)

    def add(self, row):
        rows = self.rows.setdefault(type(row), [])
        if row not in rows:
            rows.append(row)

    async def delete(self, row):
        rows = self.rows.get(type(row), [])
        if row in rows:
            rows.remove(row)

    async def flush(self):
        return None

    @asynccontextmanager
    async def begin(self):
        self.transaction_depth += 1
        try:
            yield self
        finally:
            self.transaction_depth -= 1


class ChaptersApiTests(unittest.TestCase):
    def setUp(self):
        self.session = _FakeSession()
        app = FastAPI()
        app.include_router(chapters_router)

        async def override_get_db():
            yield self.session

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    def test_empty_unscoped_and_story_chapter_lists_are_empty_arrays(self):
        self.assertEqual(self.client.get("/novel/chapters").json(), [])
        self.assertEqual(self.client.get("/stories/10/chapters").json(), [])

    def test_story_list_filters_without_removing_legacy_compatibility(self):
        self.session.rows[Chapter] = [
            Chapter(id=1, number=1, title="One", text="one", story_id=10),
            Chapter(id=2, number=2, title="Two", text="two", story_id=20),
            Chapter(id=3, number=3, title="Legacy", text="legacy", story_id=None),
        ]

        scoped = self.client.get("/stories/10/chapters")
        unscoped = self.client.get("/novel/chapters")

        self.assertEqual([chapter["id"] for chapter in scoped.json()], [1])
        self.assertEqual([chapter["id"] for chapter in unscoped.json()], [1, 2, 3])
        self.assertEqual(unscoped.json()[2]["text"], "legacy")

    def test_chapter_detail_returns_one_object_and_missing_chapter_is_404(self):
        self.session.rows[Chapter] = [Chapter(id=7, number=2, title="The seventh", text="Body")]

        found = self.client.get("/novel/chapters/7")

        self.assertEqual(found.status_code, 200)
        self.assertIsInstance(found.json(), dict)
        self.assertEqual(found.json()["id"], 7)
        self.assertEqual(found.json()["number"], 2)
        self.assertEqual(self.client.get("/novel/chapters/8").status_code, 404)

    def test_edit_chapter_updates_title_text_and_rechunks_it(self):
        self.session.rows[Chapter] = [
            Chapter(id=7, story_id=10, number=2, title="Old title", text="Old body.", universe_id=1)
        ]
        self.session.rows[ChapterChunk] = [
            ChapterChunk(id=1, chapter_id=7, chunk_number=0, text="Old body.", story_id=10, universe_id=1)
        ]

        response = self.client.put(
            "/stories/10/chapters/7",
            json={"title": "New title", "text": "word " * 250 + "done."},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["title"], "New title")
        stored = self.session.rows[Chapter][0]
        self.assertEqual(stored.title, "New title")
        self.assertEqual(stored.text, "word " * 250 + "done.")
        # Old chunk removed, replaced by chunks matching the new text.
        remaining_chunks = self.session.rows[ChapterChunk]
        self.assertTrue(all(chunk.text != "Old body." for chunk in remaining_chunks))
        self.assertTrue(len(remaining_chunks) >= 1)
        self.assertTrue(all(chunk.story_id == 10 for chunk in remaining_chunks))

    def test_edit_chapter_from_wrong_story_or_missing_is_404(self):
        self.session.rows[Chapter] = [
            Chapter(id=7, story_id=10, number=2, title="Old title", text="Old body.")
        ]

        wrong_story = self.client.put(
            "/stories/999/chapters/7", json={"title": "New", "text": "New body."}
        )
        missing = self.client.put(
            "/stories/10/chapters/404", json={"title": "New", "text": "New body."}
        )

        self.assertEqual(wrong_story.status_code, 404)
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(self.session.rows[Chapter][0].title, "Old title")

    def test_discard_from_deletes_matching_chapters_and_their_dependents(self):
        self.session.rows[Chapter] = [
            Chapter(id=1, story_id=10, number=1, title="Keep", text="a"),
            Chapter(id=2, story_id=10, number=2, title="Keep too", text="b"),
            Chapter(id=3, story_id=10, number=3, title="Discard me", text="c"),
            Chapter(id=4, story_id=10, number=4, title="Discard me too", text="d"),
            Chapter(id=5, story_id=20, number=3, title="Other story", text="e"),
        ]
        self.session.rows[ChapterChunk] = [
            ChapterChunk(id=1, chapter_id=3, chunk_number=0, text="c", story_id=10),
        ]
        self.session.rows[ChapterAppearance] = [
            ChapterAppearance(id=1, chapter_id=3, character_id=1, story_id=10),
        ]

        response = self.client.delete("/stories/10/chapters/from/3")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()["discarded_chapter_ids"]), {3, 4})
        remaining_numbers = {c.number for c in self.session.rows[Chapter] if c.story_id == 10}
        self.assertEqual(remaining_numbers, {1, 2})
        # The other story's chapter 3 must be untouched by a same-numbered discard.
        self.assertTrue(any(c.id == 5 for c in self.session.rows[Chapter]))
        self.assertEqual(self.session.rows[ChapterChunk], [])
        self.assertEqual(self.session.rows[ChapterAppearance], [])

    def test_discard_from_chapter_one_also_purges_extracted_entities(self):
        # Production incident: restarting story 1 from chapter 1 (a new,
        # "ground zero" opening) discarded the chapters but left every
        # Character/Faction/etc. row extracted from the old chapters in
        # place. Those rows are fed into every future prompt as an
        # already-established fact, so the new chapters kept reading that
        # the protagonist "orchestrates a dark ritual" -- the exact premise
        # the restart was meant to remove. A discard from chapter 1 is a
        # full world restart, so it must purge these too.
        self.session.rows[Chapter] = [
            Chapter(id=1, story_id=10, number=1, title="Old ch1", text="a"),
            Chapter(id=2, story_id=20, number=1, title="Other story", text="b"),
        ]
        self.session.rows[Character] = [
            Character(id=1, story_id=10, name="Xanther", role="MC"),
            Character(id=2, story_id=20, name="Other story's hero", role="MC"),
        ]
        self.session.rows[Faction] = [Faction(id=1, story_id=10, name="Hollow Court", type="cult")]
        self.session.rows[Location] = [Location(id=1, story_id=10, name="Korath Station", type="city")]
        self.session.rows[PowerSystem] = [PowerSystem(id=1, story_id=10, name="Void Cultivation")]
        self.session.rows[Species] = [Species(id=1, story_id=10, name="Half-orc")]

        response = self.client.delete("/stories/10/chapters/from/1")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.session.rows[Character], [
            character for character in self.session.rows[Character] if character.story_id == 20
        ])
        self.assertEqual(self.session.rows[Faction], [])
        self.assertEqual(self.session.rows[Location], [])
        self.assertEqual(self.session.rows[PowerSystem], [])
        self.assertEqual(self.session.rows[Species], [])

    def test_discard_from_a_later_chapter_keeps_extracted_entities(self):
        # A partial rewind (e.g. "redo from chapter 7") keeps chapters 1-6
        # and everything they established; only a full restart from chapter
        # 1 should wipe extracted entities.
        self.session.rows[Chapter] = [
            Chapter(id=1, story_id=10, number=1, title="Keep", text="a"),
            Chapter(id=2, story_id=10, number=7, title="Discard me", text="b"),
        ]
        self.session.rows[Character] = [Character(id=1, story_id=10, name="Xanther", role="MC")]

        response = self.client.delete("/stories/10/chapters/from/7")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.session.rows[Character]), 1)


if __name__ == "__main__":
    unittest.main()
