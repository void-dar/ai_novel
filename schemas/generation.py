"""Bounded API and typed model-output schemas for chapter generation."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


OutputListItem = Annotated[str, Field(min_length=1, max_length=1000)]


class GenerationStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    PUBLISHED = "published"
    WARNING_REVIEW = "warning_review"
    CANCELLED = "cancelled"
    FAILED = "failed"


class GenerationStage(StrEnum):
    RETRIEVAL = "retrieval"
    PLAN = "plan"
    CONTRACT = "contract"
    WRITING = "writing"
    VALIDATION = "validation"
    REVISION = "revision"
    PUBLICATION = "publication"


class FindingSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    BLOCKING = "blocking"


class FindingCategory(StrEnum):
    CONTRACT = "contract"
    CONTINUITY = "continuity"
    STRUCTURE = "structure"
    LENGTH = "length"
    EXTRACTION = "extraction"
    OUTPUT = "output"


class GenerationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steering: str | None = Field(default=None, max_length=2000)
    chapter_count: int = Field(default=1, ge=1, le=100)
    use_style_reference: bool = Field(default=False)
    reference_book_id: int | None = Field(default=None)
    discard_previous_attempt: bool = Field(default=False)


class DraftEditInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=0)
    text: str = Field(min_length=1, max_length=100_000)


class RevalidationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=0)


class ValidationFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: FindingSeverity
    category: FindingCategory
    code: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=1000)
    # Often a section heading, which may be as long as any heading.
    location: str | None = Field(default=None, max_length=1000)
    blocking: bool


class ChapterPlan(BaseModel):
    """User-visible concise plan artifact; no hidden reasoning field is accepted."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    premise: str = Field(min_length=1, max_length=4000)
    objectives: list[OutputListItem] = Field(min_length=1, max_length=20)
    developments: list[OutputListItem] = Field(default_factory=list, max_length=30)


class ChapterContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_word_count: int = Field(gt=0, le=100_000)
    required_beats: list[OutputListItem] = Field(min_length=1, max_length=30)
    sections: list[OutputListItem] = Field(min_length=1, max_length=20)
    continuity_constraints: list[OutputListItem] = Field(default_factory=list, max_length=30)
    changes_to_validate: list[OutputListItem] = Field(default_factory=list, max_length=30)
    # Where each section starts and ends, and what the protagonist is after in it.
    # Optional guidance: a malformed outline is dropped, never a failed chapter.
    section_outlines: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("section_outlines", mode="before")
    @classmethod
    def _keep_usable_outlines(cls, value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        return [item if isinstance(item, dict) else {} for item in value[:20]]


class SectionArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order: int = Field(ge=0)
    heading: str = Field(min_length=1, max_length=1000)
    text: str = Field(min_length=1, max_length=50_000)
    summary: str | None = Field(default=None, max_length=1000)


class ProposedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    reference: str | None = Field(default=None, max_length=200)
    # Type-specific fields; the model leaves whichever don't apply to a
    # given entity type null. Previously absent from this schema entirely,
    # so every proposed entity's type-specific columns (a character's role,
    # race, power_level; a faction's type, realm; a location's type; a
    # power system's stage_order; a species' traits; any entity's
    # meta_info) silently stayed at their construction-time default
    # forever, regardless of what the model actually knew about them.
    role: str | None = Field(default=None, max_length=40)
    pronoun: str | None = Field(default=None, max_length=20)
    race: str | None = Field(default=None, max_length=100)
    power_level: str | None = Field(default=None, max_length=100)
    age: int | None = Field(default=None, ge=0, le=10_000)
    type: str | None = Field(default=None, max_length=40)
    realm: str | None = Field(default=None, max_length=200)
    stage_order: str | None = Field(default=None, max_length=1000)
    traits: str | None = Field(default=None, max_length=1000)
    meta_info: str | None = Field(default=None, max_length=1000)
    # Location-only: `reference` (inherited above) means the parent location
    # it belongs to; this second, distinct field means the character who
    # rules/leads it, since a location can have both at once.
    ruler_reference: str | None = Field(default=None, max_length=200)


class ProposedAbility(BaseModel):
    """A named ability/technique; distinct from ProposedEntity because it can
    link to *two* other entities at once (the character who has it and the
    power system it belongs to), which ProposedEntity's single shared
    `reference` field cannot express.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    character_reference: str | None = Field(default=None, max_length=200)
    power_system_reference: str | None = Field(default=None, max_length=200)


class ChapterAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[ValidationFinding] = Field(default_factory=list, max_length=100)
    summary: str = Field(min_length=1, max_length=4000)
    proposed_characters: list[ProposedEntity] = Field(default_factory=list, max_length=50)
    proposed_factions: list[ProposedEntity] = Field(default_factory=list, max_length=50)
    proposed_locations: list[ProposedEntity] = Field(default_factory=list, max_length=50)
    proposed_power_systems: list[ProposedEntity] = Field(default_factory=list, max_length=50)
    proposed_species: list[ProposedEntity] = Field(default_factory=list, max_length=50)
    proposed_abilities: list[ProposedAbility] = Field(default_factory=list, max_length=50)


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[ValidationFinding] = Field(default_factory=list, max_length=100)
    passed: bool
    summary: str = Field(min_length=1, max_length=4000)


class ChapterSummary(BaseModel):
    """The post-validation summarize stage's one-field response.

    Production incident: this call had no retry at all (unlike every other
    stage, which goes through _stage()'s built-in retry-once), so a single
    malformed-JSON response destroyed an entire chapter that had already
    passed validation and spent its revision budget getting there.
    """

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=4000)


class GenerationJobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: int
    story_id: int
    status: GenerationStatus
    stage: GenerationStage | None
    steering: str | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    attempt_count: int
    recovery_attempt_count: int
    provider_call_count: int
    revision_count: int
    writer_call_count: int
    brain_call_count: int
    analysis_call_count: int
    reranker_call_count: int
    stage_progress: dict[str, Any]
    cancellation_requested: bool
    error_category: str | None
    error_message: str | None
    draft_id: int | None = None
    published_chapter_id: int | None = None
    chain_remaining: int = 0
    total_cost_usd: float = 0.0

    @classmethod
    def from_job(cls, job: Any) -> "GenerationJobRead":
        """Project a job without triggering implicit async relationship loading."""
        loaded_relationships = getattr(job, "__dict__", {})
        loaded_draft = loaded_relationships.get("draft")
        chain_remaining = (job.stage_progress or {}).get("chain_remaining", 0)
        return cls(
            id=job.id,
            story_id=job.story_id,
            status=job.status,
            stage=job.stage,
            steering=job.steering,
            created_at=job.created_at,
            updated_at=job.updated_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            attempt_count=job.attempt_count,
            recovery_attempt_count=job.recovery_attempt_count,
            provider_call_count=job.provider_call_count,
            revision_count=job.revision_count,
            writer_call_count=job.writer_call_count,
            brain_call_count=job.brain_call_count,
            analysis_call_count=job.analysis_call_count,
            reranker_call_count=job.reranker_call_count,
            stage_progress=job.stage_progress,
            cancellation_requested=job.cancellation_requested,
            error_category=job.error_category,
            error_message=job.error_message,
            draft_id=loaded_draft.id if loaded_draft is not None else None,
            published_chapter_id=job.published_chapter_id,
            chain_remaining=chain_remaining if isinstance(chain_remaining, int) and not isinstance(chain_remaining, bool) else 0,
            total_cost_usd=job.total_cost_usd,
        )


class ChapterDraftRead(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: int
    story_id: int
    generation_job_id: int
    proposed_number: int | None
    proposed_title: str | None
    plan: ChapterPlan | None
    contract: ChapterContract | None
    sections: list[SectionArtifact]
    validation_result: ValidationResult | None
    current_text: str = Field(max_length=100_000)
    content_revision: int
    validation_revision: int | None
    created_at: datetime
    updated_at: datetime
    published_at: datetime | None


class RevalidationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job: GenerationJobRead
    draft: ChapterDraftRead
