"""Isolation, bounds, and provenance tests for generation context retrieval."""

import asyncio
import json
import unittest

from ai_novel.models.main import (
    Chapter,
    ChapterAppearance,
    ChapterChunk,
    ChapterDraft,
    Character,
    Faction,
    Location,
    NovelSpecification,
    ReferenceBook,
    ReferenceChunk,
    Story,
)
from ai_novel.services.generation.context import (
    DEFAULT_TEXT_BUDGET,
    SpecificationNotFound,
    StoryContextNotFound,
    build_story_context,
)
from ai_novel.services.generation.prompts import build_plan_prompt


class _Result:
    def __init__(self, values):
        self.values = values

    def all(self):
        return list(self.values)

    def first(self):
        return self.values[0] if self.values else None


class _FakeSession:
    """Returns fixture rows by model; service ownership guards are tested too."""

    def __init__(self, rows):
        self.rows = rows
        self.statements = []

    async def exec(self, statement):
        self.statements.append(statement)
        model = statement.column_descriptions[0]["entity"]
        return _Result(self.rows.get(model, ()))


class GenerationContextTests(unittest.TestCase):
    def test_context_is_story_scoped_and_reports_provenance(self):
        story_a = Story(id=1, display_name="A")
        story_b = Story(id=2, display_name="B")
        session = _FakeSession(
            {
                Story: [story_a, story_b],
                NovelSpecification: [
                    NovelSpecification(id=11, story_id=1, data={"title": "Novel A"}),
                    NovelSpecification(id=22, story_id=2, data={"title": "SECRET B"}),
                ],
                Chapter: [
                    Chapter(id=101, story_id=1, number=2, title="Later", text="A ending", summary="A recap"),
                    Chapter(id=100, story_id=1, number=1, text="A start"),
                    Chapter(id=201, story_id=2, number=1, text="SECRET B chapter"),
                    Chapter(id=1, story_id=None, number=99, text="LEGACY chapter"),
                ],
                Character: [
                    Character(id=31, story_id=1, name="A hero", role="lead"),
                    Character(id=32, story_id=2, name="SECRET B character", role="lead"),
                    Character(id=33, story_id=None, name="LEGACY character", role="lead"),
                ],
                Faction: [
                    Faction(id=41, story_id=1, name="A guild", type="guild"),
                    Faction(id=42, story_id=2, name="SECRET B faction", type="guild"),
                ],
                Location: [
                    Location(id=51, story_id=1, name="A valley", type="city"),
                    Location(id=52, story_id=None, name="LEGACY place", type="world"),
                ],
                ChapterChunk: [
                    ChapterChunk(id=61, story_id=1, chapter_id=101, chunk_number=0, text="A stored chunk"),
                    ChapterChunk(id=62, story_id=2, chapter_id=201, chunk_number=0, text="SECRET B chunk", embedding=[0.2]),
                    # Matching numeric chapter ID alone is not enough to admit it.
                    ChapterChunk(id=63, story_id=2, chapter_id=101, chunk_number=1, text="CROSS STORY chunk"),
                    ChapterChunk(id=64, story_id=None, chapter_id=101, chunk_number=2, text="LEGACY chunk"),
                ],
                ChapterAppearance: [
                    ChapterAppearance(id=65, story_id=1, chapter_id=101, character_id=31, role_in_chapter="lead"),
                    ChapterAppearance(id=66, story_id=2, chapter_id=101, character_id=31, role_in_chapter="cross-story"),
                ],
                # Draft table is intentionally not queried by the context builder.
                ChapterDraft: [
                    ChapterDraft(id=71, story_id=1, generation_job_id=1, current_text="UNACCEPTED draft")
                ],
            }
        )

        bundle = asyncio.run(build_story_context(session, 1))
        visible = repr(bundle)

        self.assertEqual(bundle.specification, {"title": "Novel A"})
        self.assertEqual([chapter.number for chapter in bundle.chapters], [1, 2])
        self.assertEqual([item.id for item in bundle.entities], [31, 41, 51])
        self.assertEqual([item.id for item in bundle.appearances], [65])
        self.assertEqual([chunk.id for chunk in bundle.chunks], [61])
        for forbidden in (
            "SECRET B",
            "LEGACY",
            "CROSS STORY",
            "UNACCEPTED",
        ):
            self.assertNotIn(forbidden, visible)
        self.assertEqual(
            {(source.source_type, source.source_id) for source in bundle.sources},
            {
                ("specification", 11),
                ("chapter", 100),
                ("chapter", 101),
                ("character", 31),
                ("faction", 41),
                ("location", 51),
                ("chapter_appearance", 65),
                ("chapter_chunk", 61),
            },
        )
        self.assertNotIn(ChapterDraft, [s.column_descriptions[0]["entity"] for s in session.statements])
        # 5 base queries (story, specification, chapters, chunks, appearances)
        # plus one per entity type (character, faction, location, power
        # system, species, ability).
        self.assertEqual(len(session.statements), 11)

        # Regression at the provider-call boundary: building the artifact from
        # retrieved Story A data must not reintroduce other-story or legacy text.
        prompt = build_plan_prompt(bundle)
        for forbidden in ("SECRET B", "LEGACY", "CROSS STORY", "UNACCEPTED"):
            self.assertNotIn(forbidden, prompt.user)

    def test_empty_accepted_history_is_valid_and_spec_source_remains(self):
        session = _FakeSession(
            {
                Story: [Story(id=4, display_name="Empty history")],
                NovelSpecification: [NovelSpecification(id=44, story_id=4, data={"premise": "Begin here"})],
            }
        )

        bundle = asyncio.run(build_story_context(session, 4))

        self.assertEqual(bundle.chapters, ())
        self.assertEqual(bundle.chunks, ())
        self.assertEqual(bundle.entities, ())
        self.assertEqual(bundle.appearances, ())
        self.assertEqual(bundle.sources[0].source_type, "specification")
        self.assertEqual(bundle.sources[0].source_id, 44)

    def test_recent_chapters_and_text_budget_are_deterministic(self):
        session = _FakeSession(
            {
                Story: [Story(id=1, display_name="Bounded")],
                NovelSpecification: [NovelSpecification(id=1, story_id=1, data={})],
                Chapter: [
                    Chapter(id=1, story_id=1, number=1, text="old"),
                    Chapter(id=2, story_id=1, number=2, text="newest"),
                ],
            }
        )

        bundle = asyncio.run(build_story_context(session, 1, text_budget=3))

        self.assertEqual([(chapter.number, chapter.text) for chapter in bundle.chapters], [(2, "new")])
        self.assertEqual(
            [(source.source_type, source.source_id) for source in bundle.sources],
            [("specification", 1), ("chapter", 2)],
        )

    def test_caller_text_budget_is_capped_at_default_maximum(self):
        session = _FakeSession(
            {
                Story: [Story(id=1, display_name="Hard budget cap")],
                NovelSpecification: [NovelSpecification(id=1, story_id=1, data={})],
                Chapter: [
                    Chapter(id=1, story_id=1, number=1, text="x" * DEFAULT_TEXT_BUDGET * 2),
                ],
            }
        )

        bundle = asyncio.run(
            build_story_context(session, 1, text_budget=DEFAULT_TEXT_BUDGET * 2)
        )

        self.assertEqual(
            sum(
                len(chapter.summary or "") + len(chapter.text)
                for chapter in bundle.chapters
            )
            + sum(len(chunk.text) for chunk in bundle.chunks),
            DEFAULT_TEXT_BUDGET,
        )

    def test_long_chapter_text_preserves_budget_for_reranked_chunks(self):
        session = _FakeSession(
            {
                Story: [Story(id=1, display_name="Balanced retrieval")],
                NovelSpecification: [
                    NovelSpecification(id=1, story_id=1, data={"theme": "moonlit ruins"})
                ],
                Chapter: [
                    Chapter(id=1, story_id=1, number=1, text="chapter prose " * 5_000),
                ],
                ChapterChunk: [
                    ChapterChunk(
                        id=10, story_id=1, chapter_id=1, chunk_number=0,
                        text="i" * 20_000,
                    ),
                    ChapterChunk(
                        id=11, story_id=1, chapter_id=1, chunk_number=1,
                        text="r" * 20_000,
                    ),
                ],
            }
        )
        captured = {}
        class TestReranker:
            async def complete(self, role, *, system_prompt, user_prompt, max_tokens):
                captured.update(role=role, max_tokens=max_tokens, user_prompt=user_prompt)
                return type("Result", (), {"text": '{"ranked_ids":[11,10]}'})()

        bundle = asyncio.run(build_story_context(session, 1, reranker=TestReranker()))

        self.assertEqual(captured["role"], "reranker")
        self.assertEqual(captured["max_tokens"], 256)
        self.assertEqual(
            json.loads(captured["user_prompt"])["query"],
            '{"theme":"moonlit ruins"}',
        )
        self.assertEqual([chunk.id for chunk in bundle.chunks], [11])
        total_text = sum(
            len(chapter.summary or "") + len(chapter.text) for chapter in bundle.chapters
        ) + sum(len(chunk.text) for chunk in bundle.chunks)
        self.assertLessEqual(total_text, DEFAULT_TEXT_BUDGET)
        self.assertGreater(sum(len(chunk.text) for chunk in bundle.chunks), 0)

    def test_specification_size_is_bounded_and_preserves_json_shape(self):
        session = _FakeSession(
            {
                Story: [Story(id=1, display_name="Bounded spec")],
                NovelSpecification: [
                    NovelSpecification(
                        id=1,
                        story_id=1,
                        data={"title": "Novel", "custom": "x" * 20_000},
                    )
                ],
            }
        )

        bundle = asyncio.run(build_story_context(session, 1))

        self.assertIsInstance(bundle.specification, dict)
        self.assertLessEqual(len(json.dumps(bundle.specification, ensure_ascii=False)), 8_000)

    def test_reranker_selects_relevant_story_chunks_before_budgeting(self):
        session = _FakeSession(
            {
                Story: [Story(id=1, display_name="Embedding retrieval")],
                NovelSpecification: [
                    NovelSpecification(id=1, story_id=1, data={"theme": "moonlit ruins"})
                ],
                Chapter: [
                    Chapter(id=10, story_id=1, number=1, text=""),
                    Chapter(id=20, story_id=1, number=2, text=""),
                ],
                ChapterChunk: [
                    ChapterChunk(
                        id=101, story_id=1, chapter_id=20, chunk_number=0,
                        text="recent decoy",
                    ),
                    ChapterChunk(
                        id=102, story_id=1, chapter_id=10, chunk_number=0,
                        text="topic",
                    ),
                    ChapterChunk(
                        id=103, story_id=2, chapter_id=10, chunk_number=1,
                        text="foreign",
                    ),
                ],
            }
        )
        captured = {}

        class TestReranker:
            async def complete(self, role, *, system_prompt, user_prompt, max_tokens):
                captured.update(json.loads(user_prompt))
                return type("Result", (), {"text": '{"ranked_ids":[102,101]}'})()

        bundle = asyncio.run(
            build_story_context(session, 1, text_budget=5, reranker=TestReranker())
        )
        self.assertEqual(captured["query"], '{"theme":"moonlit ruins"}')
        self.assertEqual(
            {candidate["id"] for candidate in captured["candidates"]}, {101, 102}
        )
        self.assertEqual([(chunk.id, chunk.text) for chunk in bundle.chunks], [(102, "topic")])
        self.assertIn(("chapter_chunk", 102), {
            (source.source_type, source.source_id) for source in bundle.sources
        })
        self.assertNotIn(("chapter_chunk", 101), {
            (source.source_type, source.source_id) for source in bundle.sources
        })

    def test_missing_reranker_uses_recent_context_without_embedding_model(self):
        session = _FakeSession(
            {
                Story: [Story(id=1, display_name="Fallback")],
                NovelSpecification: [NovelSpecification(id=1, story_id=1, data={})],
                Chapter: [
                    Chapter(id=10, story_id=1, number=1, text=""),
                    Chapter(id=20, story_id=1, number=2, text=""),
                ],
                ChapterChunk: [
                    ChapterChunk(id=101, story_id=1, chapter_id=10, chunk_number=0, text="old"),
                    ChapterChunk(id=201, story_id=1, chapter_id=20, chunk_number=0, text="recent"),
                ],
            }
        )

        bundle = asyncio.run(build_story_context(session, 1, text_budget=6))
        self.assertEqual([(chunk.id, chunk.text) for chunk in bundle.chunks], [(201, "recent")])

    def test_more_than_twenty_chunks_reranks_only_bounded_slice_and_keeps_rest_recent(self):
        chunks = [
            ChapterChunk(
                id=index,
                story_id=1,
                chapter_id=1,
                chunk_number=index,
                text=f"chunk {index}",
            )
            for index in range(1, 26)
        ]
        session = _FakeSession(
            {
                Story: [Story(id=1, display_name="Many chunks")],
                NovelSpecification: [NovelSpecification(id=1, story_id=1, data={})],
                Chapter: [Chapter(id=1, story_id=1, number=1, text="")],
                ChapterChunk: chunks,
            }
        )
        captured = {}

        class TestReranker:
            async def complete(self, role, *, system_prompt, user_prompt, max_tokens):
                payload = json.loads(user_prompt)
                captured["ids"] = [item["id"] for item in payload["candidates"]]
                response = json.dumps(
                    {"ranked_ids": list(reversed(captured["ids"]))}
                )
                return type("Result", (), {"text": response})()

        bundle = asyncio.run(
            build_story_context(session, 1, text_budget=10_000, reranker=TestReranker())
        )
        self.assertEqual(len(captured["ids"]), 20)
        self.assertEqual([chunk.id for chunk in bundle.chunks[:20]], list(range(20, 0, -1)))
        self.assertEqual([chunk.id for chunk in bundle.chunks[20:]], [21, 22, 23, 24, 25])

    def test_missing_story_or_specification_is_explicit(self):
        with self.assertRaises(StoryContextNotFound):
            asyncio.run(build_story_context(_FakeSession({}), 90))
        with self.assertRaises(SpecificationNotFound):
            asyncio.run(
                build_story_context(_FakeSession({Story: [Story(id=90, display_name="No spec")]}), 90)
            )

    def _style_reference_session(self):
        return _FakeSession(
            {
                Story: [Story(id=1, display_name="A")],
                NovelSpecification: [NovelSpecification(id=1, story_id=1, data={})],
                ReferenceBook: [
                    ReferenceBook(id=1, title="Global Book", story_id=None),
                    ReferenceBook(id=2, title="Story 1 Book", story_id=1),
                    ReferenceBook(id=3, title="Story 2 Book", story_id=2),
                ],
                ReferenceChunk: [
                    ReferenceChunk(id=1, reference_book_id=1, chunk_number=0, text="global prose one"),
                    ReferenceChunk(id=2, reference_book_id=1, chunk_number=1, text="global prose two"),
                    ReferenceChunk(id=3, reference_book_id=2, chunk_number=0, text="story one prose"),
                    ReferenceChunk(id=4, reference_book_id=3, chunk_number=0, text="SECRET story two prose"),
                ],
            }
        )

    def test_style_reference_is_empty_unless_explicitly_requested(self):
        bundle = asyncio.run(build_story_context(self._style_reference_session(), 1))
        self.assertEqual(bundle.style_excerpts, ())

    def test_style_reference_pulls_global_and_own_story_books_only(self):
        bundle = asyncio.run(
            build_story_context(
                self._style_reference_session(), 1, include_style_reference=True
            )
        )
        self.assertTrue(bundle.style_excerpts)
        joined = " ".join(bundle.style_excerpts)
        self.assertIn("global prose", joined)
        self.assertIn("story one prose", joined)
        self.assertNotIn("SECRET", joined)

    def test_style_reference_can_be_narrowed_to_one_specific_book(self):
        bundle = asyncio.run(
            build_story_context(
                self._style_reference_session(),
                1,
                include_style_reference=True,
                reference_book_id=1,
            )
        )
        self.assertTrue(bundle.style_excerpts)
        joined = " ".join(bundle.style_excerpts)
        self.assertIn("global prose", joined)
        self.assertNotIn("story one prose", joined)

    def test_style_reference_rotation_keeps_advancing_past_ten_chapters(self):
        # Production incident: rotation was seeded from `len(recent_rows)`,
        # which is capped at MAX_ACCEPTED_CHAPTERS (10) -- so every chapter
        # past 10 fed the identical, frozen rotation value into excerpt
        # selection, reusing the same style excerpt(s) for 40 of a
        # 50-chapter run. Each chunk here is larger than the excerpt text
        # budget, so exactly one full chunk survives per call and its
        # identity reveals which rotation offset was actually used.
        oversized = "x" * 7_000
        session = _FakeSession(
            {
                Story: [Story(id=1, display_name="A")],
                NovelSpecification: [NovelSpecification(id=1, story_id=1, data={})],
                ReferenceBook: [ReferenceBook(id=1, title="Book", story_id=None)],
                ReferenceChunk: [
                    ReferenceChunk(id=1, reference_book_id=1, chunk_number=0, text=f"CHUNKZERO{oversized}"),
                    ReferenceChunk(id=2, reference_book_id=1, chunk_number=1, text=f"CHUNKONE{oversized}"),
                    ReferenceChunk(id=3, reference_book_id=1, chunk_number=2, text=f"CHUNKTWO{oversized}"),
                ],
                Chapter: [
                    Chapter(id=i, story_id=1, number=i, text="x") for i in range(1, 13)
                ],
            }
        )

        bundle = asyncio.run(
            build_story_context(session, 1, include_style_reference=True)
        )

        self.assertEqual(len(bundle.style_excerpts), 1)
        # 12 accepted chapters -> rotation=12 -> offset 12 % 3 == 0 -> chunk zero.
        # The pre-fix behavior would have frozen rotation at 10 (the cap),
        # selecting chunk one (10 % 3 == 1) for this same 12-chapter story.
        self.assertIn("CHUNKZERO", bundle.style_excerpts[0])

    def test_style_reference_book_id_from_another_story_is_ignored(self):
        bundle = asyncio.run(
            build_story_context(
                self._style_reference_session(),
                1,
                include_style_reference=True,
                reference_book_id=3,
            )
        )
        self.assertEqual(bundle.style_excerpts, ())


if __name__ == "__main__":
    unittest.main()
