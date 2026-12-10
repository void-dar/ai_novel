import unittest
from datetime import datetime, timezone

from ai_novel.models.main import NovelSpecification, Story
from ai_novel.schemas.story import NovelSpecificationCreate, StoryCreate


class StorySchemaTests(unittest.TestCase):
    def test_story_has_workspace_identity_and_utc_timestamps(self):
        story = Story(display_name="My workspace", id=7)

        self.assertEqual(story.id, 7)
        self.assertEqual(story.display_name, "My workspace")
        self.assertIsInstance(story.created_at, datetime)
        self.assertIsInstance(story.updated_at, datetime)
        self.assertEqual(story.created_at.utcoffset(), timezone.utc.utcoffset(None))
        self.assertEqual(story.updated_at.utcoffset(), timezone.utc.utcoffset(None))

    def test_story_create_accepts_bounded_workspace_label(self):
        story = StoryCreate(display_name="Draft workspace")

        self.assertEqual(story.display_name, "Draft workspace")

    def test_partial_specification_is_valid(self):
        specification = NovelSpecificationCreate(
            data={"title": "The requested novel title", "premise": "A long journey."}
        )

        self.assertEqual(specification.schema_version, 1)
        self.assertEqual(specification.data.title, "The requested novel title")
        self.assertIsNone(specification.data.genre)

    def test_target_chapter_words_defaults_to_4000(self):
        specification = NovelSpecificationCreate(data={"title": "A Novel"})

        self.assertEqual(specification.data.target_chapter_words, 4000)

    def test_populated_specification_validates_positive_target_words(self):
        specification = NovelSpecificationCreate(
            data={
                "title": "A Novel",
                "genre": "cultivation fantasy",
                "tone": "dark and gritty",
                "pov": "protagonist-focused",
                "target_chapter_words": 15000,
                "maturity": "adult",
                "content_preferences": {"violence": "high"},
                "custom_instructions": "Keep the prose immersive.",
            }
        )

        self.assertEqual(specification.data.target_chapter_words, 15000)
        with self.assertRaises(ValueError):
            NovelSpecificationCreate(data={"target_chapter_words": 0})

    def test_target_chapter_words_is_bounded_by_generation_contract(self):
        specification = NovelSpecificationCreate(data={"target_chapter_words": 100000})

        self.assertEqual(specification.data.target_chapter_words, 100000)
        with self.assertRaises(ValueError):
            NovelSpecificationCreate(data={"target_chapter_words": 100001})

    def test_target_chapter_words_rejects_boolean_values(self):
        with self.assertRaises(ValueError):
            NovelSpecificationCreate(data={"target_chapter_words": True})

    def test_unknown_custom_fields_round_trip_through_json(self):
        payload = {
            "schema_version": 2,
            "source": "user",
            "data": {
                "title": "Untitled",
                "custom_world_rule": {"moon": "never sets"},
                "custom_instructions": "Preserve this exact text.\nNo sanitizing.",
            },
            "provenance": {"note": "Imported from user notes"},
        }

        parsed = NovelSpecificationCreate.model_validate(payload)
        round_tripped = NovelSpecificationCreate.model_validate_json(
            parsed.model_dump_json()
        )

        dumped = round_tripped.model_dump(mode="json")
        self.assertEqual(
            dumped["data"]["custom_world_rule"], {"moon": "never sets"}
        )
        self.assertEqual(dumped["data"]["custom_instructions"], payload["data"]["custom_instructions"])
        self.assertEqual(dumped["provenance"], payload["provenance"])

    def test_specification_model_persists_json_and_versioned_provenance(self):
        data = {"title": "The novel title", "custom_requirement": ["keep", "order"]}
        provenance = {"source_file": "notes.txt", "mapping_version": 1}
        specification = NovelSpecification(
            story_id=3,
            schema_version=1,
            data=data,
            source="user notes",
            provenance=provenance,
        )

        self.assertEqual(specification.data, data)
        self.assertEqual(specification.schema_version, 1)
        self.assertEqual(specification.source, "user notes")
        self.assertEqual(specification.provenance, provenance)

    def test_schema_version_must_be_positive(self):
        with self.assertRaises(ValueError):
            NovelSpecificationCreate(schema_version=0, data={"title": "Novel"})

    def test_display_name_and_requested_title_have_length_bounds(self):
        with self.assertRaises(ValueError):
            StoryCreate(display_name="x" * 161)
        with self.assertRaises(ValueError):
            NovelSpecificationCreate(data={"title": "x" * 201})
        with self.assertRaises(ValueError):
            NovelSpecificationCreate(data={"title": ""})


if __name__ == "__main__":
    unittest.main()
