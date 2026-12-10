import unittest

from ai_novel.models.main import NovelSpecification, Story
from ai_novel.schemas.story import NovelSpecificationCreate
from ai_novel.services.legacy_spec import (
    _extract_prompt_source,
    legacy_novel_spec,
    seed_legacy_story,
)


class FakeResult:
    def __init__(self, value):
        self.value = value

    def first(self):
        return self.value


class FakeSession:
    """Session double returning configured results in query order."""

    def __init__(self):
        self.results = []
        self.query_count = 0
        self.stories = []
        self.specifications = []

    async def exec(self, statement):
        self.query_count += 1
        result = self.results.pop(0)
        return FakeResult(result() if callable(result) else result)

    def add(self, instance):
        if isinstance(instance, Story):
            self.stories.append(instance)
        elif isinstance(instance, NovelSpecification):
            self.specifications.append(instance)
        else:
            raise AssertionError(f"Unexpected entity: {instance}")

    async def flush(self):
        if self.stories and self.stories[-1].id is None:
            self.stories[-1].id = len(self.stories)


class LegacySpecTests(unittest.TestCase):
    def test_prompt_extraction_ignores_assignments_outside_generation_function(self):
        source = '''
full_prompt = f"unrelated module prompt"

async def generate_chapter_with_expansion():
    full_prompt = f"legacy chapter prompt"

async def another_function():
    full_prompt = f"another prompt"
'''

        self.assertEqual(
            _extract_prompt_source(source), 'f"legacy chapter prompt"'
        )

    def test_legacy_prompt_maps_to_validated_story_preferences(self):
        specification = legacy_novel_spec()

        self.assertIsInstance(specification, NovelSpecificationCreate)
        data = specification.data
        self.assertEqual(data.genre, "dark cultivation fantasy")
        self.assertIn("evil", data.character_requirements.lower())
        self.assertIn("charismatic", data.character_requirements.lower())
        self.assertIn("lascivious", data.character_requirements.lower())
        self.assertIn("many romantic/sexual entanglements", data.character_requirements.lower())
        self.assertIn("doesn't share his women", data.character_requirements.lower())
        self.assertIn("loyal whether they like it or not", data.character_requirements.lower())
        self.assertIn("weak", data.progression_requirements.lower())
        self.assertIn("strongest", data.progression_requirements.lower())
        self.assertIn("forbidden", data.progression_requirements.lower())
        self.assertIn("racial variety", data.world_requirements.lower())
        self.assertIn("morally grey", data.tone.lower())
        self.assertIn("darker", data.tone.lower())
        self.assertIn("pov switches", data.pov.lower())
        self.assertIn("immersive", data.prose_preferences.lower())
        self.assertIn("opening", data.avoidances[0].lower())
        self.assertEqual(data.target_chapter_words, 6000)
        self.assertEqual(data.custom_instructions, "Write in English.")
        all_preferences = " ".join(
            str(value) for value in data.model_dump(mode="json").values()
        ).lower()
        self.assertNotIn("strict json", all_preferences)
        self.assertNotIn("no preamble", all_preferences)

    def test_legacy_source_and_version_are_retained_as_provenance(self):
        specification = legacy_novel_spec()

        self.assertEqual(specification.source, "legacy embedded prompt")
        self.assertEqual(
            specification.provenance["source_file"], "ai_novel/llm/mistra.py"
        )
        self.assertEqual(specification.provenance["mapping_version"], 1)
        self.assertIn("You are an AI novelist", specification.provenance["source_text"])
        self.assertIn("STRICT JSON FORMAT ONLY", specification.provenance["source_text"])

    def test_seed_is_idempotent_and_does_not_overwrite_existing_edits(self):
        import asyncio

        session = FakeSession()
        session.results.extend(
            [None, None, lambda: session.stories[0], lambda: session.specifications[0]]
        )
        story, specification, changed = asyncio.run(seed_legacy_story(session))
        self.assertTrue(changed)
        self.assertEqual(story.display_name, "Existing Novel")
        self.assertEqual(specification.data["genre"], "dark cultivation fantasy")

        specification.data["tone"] = "User-edited tone"
        repeated_story, repeated_specification, changed_again = asyncio.run(
            seed_legacy_story(session)
        )

        self.assertFalse(changed_again)
        self.assertIs(repeated_story, story)
        self.assertIs(repeated_specification, specification)
        self.assertEqual(repeated_specification.data["tone"], "User-edited tone")
        self.assertEqual(len(session.stories), 1)
        self.assertEqual(len(session.specifications), 1)
        self.assertEqual(session.query_count, 4)

    def test_seed_migrates_only_legacy_target_and_preserves_spec_metadata(self):
        import asyncio

        story = Story(id=12, display_name="Existing Novel")
        original_data = {
            "genre": "user-edited genre",
            "target_chapter_words": 15000,
            "custom_field": {"keep": True},
        }
        original_provenance = {"source_text": "original provenance", "version": 7}
        specification = NovelSpecification(
            story_id=story.id,
            schema_version=4,
            data=original_data.copy(),
            source="user-maintained source",
            provenance=original_provenance.copy(),
        )
        session = FakeSession()
        session.results.extend([story, specification])

        returned_story, returned_specification, changed = asyncio.run(
            seed_legacy_story(session)
        )

        self.assertTrue(changed)
        self.assertIs(returned_story, story)
        self.assertIs(returned_specification, specification)
        self.assertEqual(
            specification.data,
            {**original_data, "target_chapter_words": 6000},
        )
        self.assertEqual(specification.source, "user-maintained source")
        self.assertEqual(specification.provenance, original_provenance)
        self.assertEqual(specification.schema_version, 4)
        self.assertEqual(session.specifications, [])

    def test_seed_leaves_existing_nonlegacy_target_untouched(self):
        import asyncio

        story = Story(id=12, display_name="Existing Novel")
        original_data = {
            "genre": "user-edited genre",
            "target_chapter_words": 9000,
            "custom_field": ["keep", "unchanged"],
        }
        original_provenance = {"source_text": "original provenance"}
        specification = NovelSpecification(
            story_id=story.id,
            schema_version=3,
            data=original_data.copy(),
            source="user-maintained source",
            provenance=original_provenance.copy(),
        )
        session = FakeSession()
        session.results.extend([story, specification])

        returned_story, returned_specification, changed = asyncio.run(
            seed_legacy_story(session)
        )

        self.assertFalse(changed)
        self.assertIs(returned_story, story)
        self.assertIs(returned_specification, specification)
        self.assertEqual(specification.data, original_data)
        self.assertEqual(specification.source, "user-maintained source")
        self.assertEqual(specification.provenance, original_provenance)
        self.assertEqual(specification.schema_version, 3)
        self.assertEqual(session.specifications, [])

    def test_seed_does_not_migrate_15000_target_for_different_story_name(self):
        import asyncio

        unrelated_story = Story(id=27, display_name="Different Novel")
        original_data = {"target_chapter_words": 15000, "custom_field": "keep"}
        unrelated_specification = NovelSpecification(
            story_id=unrelated_story.id,
            schema_version=2,
            data=original_data.copy(),
            source="user-maintained source",
            provenance={"source_text": "unrelated story"},
        )

        class QueryingSession(FakeSession):
            async def exec(self, statement):
                self.query_count += 1
                entity = statement.column_descriptions[0]["entity"]
                candidates = (
                    self.stories if entity is Story else self.specifications
                )
                params = statement.compile().params
                filter_key = next(
                    (
                        key
                        for key in params
                        if key.startswith("display_name_")
                        or key.startswith("story_id_")
                    ),
                    None,
                )
                if filter_key is None:
                    # A query that drops its ownership filter would match the
                    # unrelated record, exposing accidental cross-story writes.
                    result = candidates[0] if candidates else None
                else:
                    attribute = (
                        "display_name"
                        if filter_key.startswith("display_name_")
                        else "story_id"
                    )
                    result = next(
                        (
                            candidate
                            for candidate in candidates
                            if getattr(candidate, attribute) == params[filter_key]
                        ),
                        None,
                    )
                return FakeResult(result)

        session = QueryingSession()
        session.stories.append(unrelated_story)
        session.specifications.append(unrelated_specification)

        seeded_story, _, changed = asyncio.run(seed_legacy_story(session))

        self.assertTrue(changed)
        self.assertEqual(seeded_story.display_name, "Existing Novel")
        self.assertEqual(unrelated_story.display_name, "Different Novel")
        self.assertEqual(unrelated_specification.data, original_data)


if __name__ == "__main__":
    unittest.main()
