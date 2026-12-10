"""Atomic publication contracts and canonical-write safety checks."""

from pathlib import Path
import unittest

from ai_novel.models.main import Chapter, Faction
from ai_novel.services.generation.publication import _apply_entity_update, _entity_key_name


PUBLICATION = Path(__file__).parents[1] / "services" / "generation" / "publication.py"


class GenerationPublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = PUBLICATION.read_text(encoding="utf-8")

    def test_publication_is_single_transaction_and_locks_job_draft_and_story(self):
        self.assertIn("async with session.begin():", self.source)
        self.assertIn("with_for_update=True", self.source)
        self.assertIn("Chapter.generation_job_id == draft.generation_job_id", self.source)

    def test_publication_requires_current_passing_validation_and_no_cancel(self):
        self.assertIn("job.cancellation_requested", self.source)
        self.assertIn("draft.validation_revision != draft.content_revision", self.source)
        self.assertIn('validation.get("passed") is not True', self.source)
        # `passed` alone gates publication (see pipeline._HARD_BLOCKING_CODES
        # for what still makes it False); this must not re-derive its own,
        # stricter all-warnings-block rule from the raw findings list.
        self.assertNotIn('finding.get("severity") in {"warning", "blocking"}', self.source)

    def test_canonical_rows_share_story_and_real_chapter_foreign_key(self):
        self.assertIn("ChapterAppearance(\n                            story_id=job.story_id", self.source)
        self.assertIn("chapter_id=chapter.id", self.source)
        self.assertIn("ChapterChunk(\n                        story_id=job.story_id", self.source)
        self.assertIn("Character(\n                        story_id=job.story_id", self.source)

    def test_no_external_provider_or_embedding_call_inside_publication(self):
        self.assertNotIn("MiniRouter", self.source)
        self.assertNotIn("generate_embedding", self.source)
        self.assertNotIn("SentenceTransformer", self.source)

    def test_power_systems_and_species_are_persisted_story_scoped_and_deduped(self):
        self.assertIn("PowerSystem(\n                        story_id=job.story_id", self.source)
        self.assertIn("Species(\n                        story_id=job.story_id", self.source)
        self.assertIn('analysis.get("proposed_power_systems", [])', self.source)
        self.assertIn('analysis.get("proposed_species", [])', self.source)
        # Both new types participate in the same existing-entity dedup lookup
        # and unresolved-reference check as characters/factions/locations.
        self.assertIn("for model in (Character, Faction, Location, PowerSystem, Species, Ability):", self.source)
        self.assertIn("analysis.get(\"proposed_power_systems\", []),\n                analysis.get(\"proposed_species\", []),", self.source)

    def test_entity_key_name_strips_leading_article_before_matching(self):
        # Production incident: "Obsidian Consortium" and "The Obsidian
        # Consortium" were stored as two separate Faction rows because a
        # plain casefold treats them as different strings. Both variants
        # must normalize to the same identity key.
        self.assertEqual(_entity_key_name("The Obsidian Consortium"), _entity_key_name("Obsidian Consortium"))
        self.assertEqual(_entity_key_name("A Rogue Cultivator"), _entity_key_name("Rogue Cultivator"))
        self.assertEqual(_entity_key_name("An Ancient Eye"), _entity_key_name("Ancient Eye"))

    def test_entity_key_name_does_not_strip_articles_mid_name(self):
        self.assertEqual(_entity_key_name("Order of the Hollow Court"), "order of the hollow court")

    def test_entity_dedup_uses_the_normalized_key(self):
        self.assertIn("(Character, _entity_key_name(proposed[\"name\"]))", self.source)
        self.assertIn("(model, _entity_key_name(row.name))", self.source)

    def test_re_mentioned_entities_are_updated_not_left_frozen(self):
        # Production incident: when a proposed entity already existed,
        # nothing ever updated its fields -- a character's power level or a
        # faction's status could go stale forever and get fed into every
        # future prompt as outdated fact. Every existing-row branch must now
        # call _apply_entity_update instead of leaving an empty else.
        # One `def` plus 6 call sites (Character/Faction/Location/PowerSystem/Species/Ability).
        self.assertEqual(self.source.count("_apply_entity_update("), 7)
        self.assertIn(
            '"role": proposed.get("role"),\n                            "race": proposed.get("race"),\n'
            '                            "power_level": proposed.get("power_level"),',
            self.source,
        )

    def test_type_specific_entity_fields_are_wired_through_not_left_defaulted(self):
        # Production incident: ProposedEntity never declared type/race/
        # power_level/realm/stage_order/traits/meta_info at all, so every
        # proposed entity's type-specific columns silently stayed at their
        # construction-time default (or None) forever, regardless of what
        # the model actually knew -- e.g. every character defaulted to role
        # "side" and every faction to type "group", no matter the story.
        self.assertIn('pronoun=proposed.get("pronoun")', self.source)
        self.assertIn('age=proposed.get("age")', self.source)
        self.assertIn('realm=proposed.get("realm")', self.source)
        self.assertIn(
            'description=proposed.get("description"),\n                        meta_info=proposed.get("meta_info"),',
            self.source,
        )
        self.assertIn('stage_order=proposed.get("stage_order")', self.source)
        self.assertIn('traits=proposed.get("traits")', self.source)
        self.assertIn('"realm": proposed.get("realm"),', self.source)
        self.assertIn('"stage_order": proposed.get("stage_order"),', self.source)
        self.assertIn('"traits": proposed.get("traits"),', self.source)
        # meta_info now flows through the update path for all four
        # non-character entity types (Faction/Location/PowerSystem/Species).
        self.assertEqual(self.source.count('"meta_info": proposed.get("meta_info"),'), 4)

    def test_character_reference_resolves_to_a_real_faction_id_not_just_validated(self):
        # Production incident: a character's `reference` was validated --
        # publication blocked if it didn't resolve to a known entity name --
        # but the resolved relationship was never actually written, so
        # Character.faction_id stayed null forever no matter how many
        # chapters correctly named a character's faction.
        self.assertIn("pending_character_faction_refs.append((row, reference))", self.source)
        self.assertIn(
            "faction_row = existing_entities.get((Faction, _entity_key_name(reference)))",
            self.source,
        )
        self.assertIn("character_row.faction_id = faction_row.id", self.source)

    def test_chapter_appearance_role_reflects_the_proposed_role_not_a_constant(self):
        # Production incident: role_in_chapter was hardcoded to the literal
        # "appears" for every appearance ever recorded, even though this
        # exact value is fed into every future chapter's prompt context --
        # it was pure noise instead of a real signal the whole time.
        self.assertIn('role_in_chapter=proposed.get("role") or "appears"', self.source)

    def test_ability_and_location_ruler_parent_references_resolve_to_real_ids(self):
        # Production incident: Ability was an entire entity type never
        # created or read anywhere in the generation pipeline, and a
        # location's ruler had no matching field at all despite being a
        # documented reference use case.
        self.assertIn("Ability(\n                        story_id=job.story_id", self.source)
        self.assertIn("pending_location_parent_refs.append((row, parent_reference))", self.source)
        self.assertIn("pending_location_ruler_refs.append((row, ruler_reference))", self.source)
        self.assertIn("pending_ability_character_refs.append((row, character_reference))", self.source)
        self.assertIn(
            "pending_ability_power_system_refs.append((row, power_system_reference))", self.source
        )
        self.assertIn("location_row.parent_id = parent_row.id", self.source)
        self.assertIn("location_row.ruler_id = ruler_row.id", self.source)
        self.assertIn("ability_row.character_id = character_row.id", self.source)
        self.assertIn("ability_row.power_system_id = power_system_row.id", self.source)
        self.assertIn('"Proposed ability {field} is unresolved"', self.source)
        self.assertIn('"Proposed location ruler_reference is unresolved"', self.source)

    def test_apply_entity_update_overwrites_and_records_history(self):
        chapter = Chapter(id=7, number=7, story_id=1, text="x")
        row = Faction(id=1, story_id=1, name="Hollow Court", type="cult", description="A minor cult.")

        _apply_entity_update(
            row, {"type": "empire", "description": "Now rules half the sector."}, chapter
        )

        self.assertEqual(row.type, "empire")
        self.assertEqual(row.description, "Now rules half the sector.")
        self.assertEqual(len(row.history), 1)
        self.assertEqual(row.history[0]["chapter_id"], 7)
        self.assertEqual(row.history[0]["chapter_number"], 7)
        self.assertEqual(row.history[0]["type"], "cult")
        self.assertEqual(row.history[0]["description"], "A minor cult.")

    def test_apply_entity_update_never_blanks_a_known_fact(self):
        # An incomplete extraction (a chapter's analysis that omits a field
        # it doesn't happen to touch) must never erase a previously known
        # fact -- only a genuinely new, non-empty value can overwrite one.
        chapter = Chapter(id=8, number=8, story_id=1, text="x")
        row = Faction(id=2, story_id=1, name="Dusk Reapers", type="crew", description="Scavengers.")

        _apply_entity_update(row, {"type": None, "description": ""}, chapter)

        self.assertEqual(row.type, "crew")
        self.assertEqual(row.description, "Scavengers.")
        self.assertEqual(row.history, [])

    def test_apply_entity_update_is_a_noop_when_nothing_actually_changed(self):
        chapter = Chapter(id=9, number=9, story_id=1, text="x")
        row = Faction(id=3, story_id=1, name="Crimson Accord", type="empire", description="Same.")

        _apply_entity_update(row, {"type": "empire", "description": "Same."}, chapter)

        self.assertEqual(row.history, [])


if __name__ == "__main__":
    unittest.main()
