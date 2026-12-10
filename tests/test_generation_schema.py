"""Persistence and validation contracts for autonomous generation records."""

import unittest
from datetime import datetime, timezone

from pydantic import ValidationError
from sqlalchemy import CheckConstraint, ForeignKeyConstraint, UniqueConstraint

from ai_novel.models.main import (
    Chapter,
    ChapterAppearance,
    ChapterChunk,
    ChapterDraft,
    Character,
    Faction,
    GenerationJob,
    Location,
)
from ai_novel.schemas.generation import (
    ChapterAnalysis,
    ChapterContract,
    ChapterPlan,
    DraftEditInput,
    FindingCategory,
    FindingSeverity,
    GenerationInput,
    GenerationJobRead,
    GenerationStage,
    GenerationStatus,
    ProposedAbility,
    ProposedEntity,
    SectionArtifact,
    ValidationFinding,
)


class GenerationSchemaTests(unittest.TestCase):
    def test_chapter_analysis_defaults_new_proposed_entity_lists_to_empty(self):
        analysis = ChapterAnalysis(summary="No changes this chapter.")
        self.assertEqual(analysis.proposed_power_systems, [])
        self.assertEqual(analysis.proposed_species, [])

    def test_chapter_analysis_accepts_proposed_power_systems_and_species(self):
        analysis = ChapterAnalysis(
            summary="Introduces a new cultivation stage and a new race.",
            proposed_power_systems=[
                ProposedEntity(name="Void Ascension", description="A forbidden dark cultivation path.")
            ],
            proposed_species=[
                ProposedEntity(name="Mechanoids", description="Sentient constructs of living metal.")
            ],
        )
        self.assertEqual(analysis.proposed_power_systems[0].name, "Void Ascension")
        self.assertEqual(analysis.proposed_species[0].name, "Mechanoids")

    def test_proposed_entity_accepts_every_type_specific_field(self):
        # Production incident: these fields were entirely absent from
        # ProposedEntity, so every proposed entity's type-specific columns
        # (a character's role/race/power_level/age, a faction's
        # type/realm, a power system's stage_order, a species' traits, any
        # entity's meta_info) silently stayed at their construction-time
        # default forever, regardless of what the model actually knew.
        character = ProposedEntity(
            name="Xanther",
            role="MC",
            pronoun="he",
            race="Human",
            power_level="Nascent Soul",
            age=19,
        )
        self.assertEqual(character.role, "MC")
        self.assertEqual(character.pronoun, "he")
        self.assertEqual(character.age, 19)
        faction = ProposedEntity(
            name="Obsidian Consortium",
            type="cult",
            realm="Upper Plane",
            meta_info="Seeks the Void Ascension path.",
        )
        self.assertEqual(faction.type, "cult")
        self.assertEqual(faction.realm, "Upper Plane")
        power_system = ProposedEntity(name="Void Ascension", stage_order="Qi, Core, Nascent Soul")
        self.assertEqual(power_system.stage_order, "Qi, Core, Nascent Soul")
        species = ProposedEntity(name="Mechanoids", traits="Living metal, no need to eat or sleep")
        self.assertEqual(species.traits, "Living metal, no need to eat or sleep")
        location = ProposedEntity(name="Undermine Citadel", ruler_reference="Xanther")
        self.assertEqual(location.ruler_reference, "Xanther")

    def test_chapter_analysis_accepts_proposed_abilities_with_dual_references(self):
        # Production incident: Ability was an entire entity type never
        # created or read anywhere in the generation pipeline.
        analysis = ChapterAnalysis(
            summary="Xanther learns a new technique.",
            proposed_abilities=[
                ProposedAbility(
                    name="Void Step",
                    description="A short-range teleport through shadow.",
                    character_reference="Xanther",
                    power_system_reference="Void Ascension",
                )
            ],
        )
        self.assertEqual(analysis.proposed_abilities[0].character_reference, "Xanther")
        self.assertEqual(analysis.proposed_abilities[0].power_system_reference, "Void Ascension")

    def test_job_response_projection_does_not_access_lazy_draft_relationship(self):
        class JobWithoutLoadedDraft:
            id = 11
            story_id = 17
            status = "queued"
            stage = None
            steering = None
            created_at = updated_at = datetime.now(timezone.utc)
            started_at = finished_at = None
            attempt_count = 0
            provider_call_count = revision_count = 0
            writer_call_count = brain_call_count = analysis_call_count = 0
            reranker_call_count = 0
            stage_progress = {}
            cancellation_requested = False
            error_category = error_message = None
            recovery_metadata = {}

            @property
            def draft_id(self):
                raise AssertionError("draft relationship must not be accessed")

            @property
            def published_chapter_id(self):
                return None

            @property
            def recovery_attempt_count(self):
                return 0

            @property
            def total_cost_usd(self):
                return 0.0

        response = GenerationJobRead.from_job(JobWithoutLoadedDraft())

        self.assertEqual(response.id, 11)
        self.assertIsNone(response.draft_id)

    def test_job_response_projection_includes_draft_when_relationship_is_already_loaded(self):
        class LoadedDraftJob:
            id = 12
            story_id = 17
            status = "warning_review"
            stage = "validation"
            steering = None
            created_at = updated_at = datetime.now(timezone.utc)
            started_at = finished_at = None
            attempt_count = provider_call_count = revision_count = 0
            writer_call_count = brain_call_count = analysis_call_count = 0
            reranker_call_count = 0
            stage_progress = {}
            cancellation_requested = False
            error_category = error_message = None
            recovery_metadata = {}
            __dict__ = {"draft": type("Draft", (), {"id": 71})()}

            @property
            def draft_id(self):
                raise AssertionError("draft property must not be read")

            @property
            def published_chapter_id(self):
                return None

            @property
            def recovery_attempt_count(self):
                return 0

            @property
            def total_cost_usd(self):
                return 0.0

        response = GenerationJobRead.from_job(LoadedDraftJob())

        self.assertEqual(response.draft_id, 71)

    def test_lifecycle_statuses_and_stages_match_persisted_job_contract(self):
        self.assertEqual(
            {status.value for status in GenerationStatus},
            {"queued", "running", "published", "warning_review", "cancelled", "failed"},
        )
        self.assertIn(GenerationStage.VALIDATION.value, {stage.value for stage in GenerationStage})
        status_checks = {
            constraint.sqltext
            for constraint in GenerationJob.__table__.constraints
            if isinstance(constraint, CheckConstraint)
        }
        self.assertTrue(any("warning_review" in str(check) for check in status_checks))

    def test_job_and_draft_hold_story_ownership_and_json_stage_artifacts(self):
        job = GenerationJob(id=5, story_id=17, status="queued", writer_call_count=2)
        draft = ChapterDraft(
            id=9,
            story_id=17,
            generation_job_id=5,
            plan={"title": "Arrival"},
            contract={"required_beats": ["arrival"]},
            sections=[{"order": 0, "heading": "Arrival", "text": "The ship landed."}],
            validation_result={"passed": False, "findings": []},
            current_text="The ship landed.",
            content_revision=2,
            validation_revision=None,
        )
        job.draft = draft

        self.assertEqual(job.story_id, draft.story_id)
        self.assertEqual(job.writer_call_count, 2)
        self.assertEqual(job.draft_id, draft.id)
        self.assertEqual(GenerationJobRead.model_validate(job).draft_id, draft.id)
        self.assertEqual(draft.sections[0]["order"], 0)
        self.assertIsNone(draft.validation_revision)
        self.assertIn(
            "uq_chapterdraft_generation_job_id",
            {constraint.name for constraint in ChapterDraft.__table__.constraints},
        )
        draft_job_story_fk = next(
            constraint
            for constraint in ChapterDraft.__table__.constraints
            if isinstance(constraint, ForeignKeyConstraint)
            and constraint.name == "fk_chapterdraft_job_story_generationjob"
        )
        self.assertEqual(
            [column.name for column in draft_job_story_fk.columns],
            ["generation_job_id", "story_id"],
        )
        self.assertEqual(
            [element.column.name for element in draft_job_story_fk.elements],
            ["id", "story_id"],
        )
        self.assertIn(
            "uq_generationjob_id_story_id",
            {
                constraint.name
                for constraint in GenerationJob.__table__.constraints
                if isinstance(constraint, UniqueConstraint)
            },
        )

    def test_job_counters_are_explicit_and_nonnegative(self):
        checks = {
            constraint.name
            for constraint in GenerationJob.__table__.constraints
            if isinstance(constraint, CheckConstraint)
        }
        for role in ("writer", "brain", "analysis", "reranker"):
            self.assertIn(f"ck_generationjob_{role}_call_count_nonnegative", checks)
            self.assertIn(f"{role}_call_count", GenerationJob.__table__.c)

    def test_job_and_draft_counters_reject_negative_values(self):
        job_checks = {
            constraint.name
            for constraint in GenerationJob.__table__.constraints
            if isinstance(constraint, CheckConstraint)
        }
        draft_checks = {
            constraint.name
            for constraint in ChapterDraft.__table__.constraints
            if isinstance(constraint, CheckConstraint)
        }
        self.assertIn("ck_generationjob_attempt_count_nonnegative", job_checks)
        self.assertIn("ck_generationjob_provider_call_count_nonnegative", job_checks)
        self.assertIn("ck_generationjob_revision_count_nonnegative", job_checks)
        self.assertIn("ck_chapterdraft_content_revision_nonnegative", draft_checks)

    def test_steering_and_safe_error_storage_are_bounded(self):
        self.assertEqual(GenerationInput(steering="Keep the scene quiet.").steering, "Keep the scene quiet.")
        with self.assertRaises(ValidationError):
            GenerationInput(steering="x" * 2001)
        self.assertEqual(GenerationJob.__table__.c.steering.type.length, 2000)
        self.assertEqual(GenerationJob.__table__.c.error_message.type.length, 500)

    def test_draft_text_edit_uses_bounded_text_and_revision_precondition(self):
        edit = DraftEditInput(expected_revision=3, text="A revised ending.")
        self.assertEqual(edit.expected_revision, 3)
        with self.assertRaises(ValidationError):
            DraftEditInput(expected_revision=-1, text="A revised ending.")
        with self.assertRaises(ValidationError):
            DraftEditInput(expected_revision=3, text="x" * 100_001)
        draft_checks = {
            constraint.name
            for constraint in ChapterDraft.__table__.constraints
            if isinstance(constraint, CheckConstraint)
        }
        self.assertIn("ck_chapterdraft_validation_revision_not_stale", draft_checks)

    def test_typed_model_outputs_reject_unexpected_fields(self):
        plan = ChapterPlan(
            title="The Crossing",
            premise="The travelers reach the pass.",
            objectives=["cross the pass"],
        )
        contract = ChapterContract(
            target_word_count=3000,
            required_beats=["reach the pass"],
            sections=["Approach", "Crossing"],
        )
        section = SectionArtifact(order=0, heading="Approach", text="They climbed.")
        finding = ValidationFinding(
            severity=FindingSeverity.WARNING,
            category=FindingCategory.CONTINUITY,
            code="continuity.unclear_reference",
            message="The speaker is unclear.",
            blocking=False,
        )
        analysis = ChapterAnalysis(findings=[finding], summary="A warning remains.")

        self.assertEqual(plan.title, "The Crossing")
        self.assertEqual(contract.sections, ["Approach", "Crossing"])
        self.assertEqual(section.order, 0)
        self.assertFalse(analysis.findings[0].blocking)
        with self.assertRaises(ValidationError):
            ChapterPlan(
                title="The Crossing",
                premise="The travelers reach the pass.",
                objectives=["cross the pass"],
                hidden_reasoning="not an accepted output field",
            )

    def test_model_output_string_lists_require_bounded_nonempty_items(self):
        oversized = "x" * 1001
        valid_plan = {
            "title": "A title",
            "premise": "A premise",
            "objectives": ["A valid objective"],
        }
        for field in ("objectives", "developments"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                ChapterPlan(**{**valid_plan, field: [oversized]})

        valid_contract = {
            "target_word_count": 100,
            "required_beats": ["A valid beat"],
            "sections": ["A valid section"],
        }
        for field in ("required_beats", "sections", "continuity_constraints"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                ChapterContract(**{**valid_contract, field: [oversized]})

        with self.assertRaises(ValidationError):
            ChapterPlan(**{**valid_plan, "objectives": [""]})

    def test_story_ownership_remains_nullable_for_legacy_world_and_retrieval_rows(self):
        for model in (Character, Faction, Location, Chapter, ChapterAppearance, ChapterChunk):
            self.assertTrue(model.__table__.c.story_id.nullable, model.__name__)


        chapter_indexes = {index.name: index for index in Chapter.__table__.indexes}
        self.assertTrue(chapter_indexes["uq_chapter_story_number"].unique)
        self.assertEqual(
            str(chapter_indexes["uq_chapter_story_number"].dialect_options["postgresql"]["where"]),
            "story_id IS NOT NULL",
        )

    def test_chapter_publication_link_is_unique_and_nullable(self):
        generation_job_link = Chapter.__table__.c.generation_job_id
        self.assertTrue(generation_job_link.nullable)
        self.assertIn(
            "uq_chapter_generation_job_id",
            {constraint.name for constraint in Chapter.__table__.constraints},
        )


if __name__ == "__main__":
    unittest.main()
