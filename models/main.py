# app/models.py
from typing import Any, Optional, List, Dict
from sqlmodel import SQLModel, Field, Relationship, Column
from sqlalchemy.dialects.postgresql import ARRAY, FLOAT
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    JSON,
    Text,
    UniqueConstraint,
    text,
)
from datetime import datetime, timezone


# ------------------------
# Core Worldbuilding Models
# ------------------------

class Faction(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    type: str  # empire, sect, swarm, god_clan, guild, cult
    realm: Optional[str] = None  # can tie to a Location (e.g., "Upper Plane")
    description: Optional[str] = None
    meta_info: Optional[str] = None  # JSON for AI-generated traits, politics, goals
    universe_id: int = Field(default=1)  # NEW: multiverse tracking
    story_id: Optional[int] = Field(default=None, foreign_key="story.id", index=True)
    # Audit trail of superseded field values, appended to (never rewritten)
    # each time publish_draft overwrites a field with a newly-proposed
    # value; see _apply_entity_update in services/generation/publication.py.
    history: List[Dict[str, Any]] = Field(
        default_factory=list, sa_type=JSON, sa_column_kwargs={"server_default": text("'[]'::json")}
    )

    # Relationships
    characters: List["Character"] = Relationship(back_populates="faction")


class Character(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    role: str  # MC, ally, enemy, side, antihero
    race: Optional[str] = None
    power_level: Optional[str] = None  # short descriptor (e.g., "Nascent Soul", "Planetary")
    age: Optional[int] = None
    # Explicit pronoun (e.g. "he", "she", "they") so a model has an
    # unmissable anchor fact instead of inferring gender from a stray
    # pronoun buried in free-text description; see the gender-consistency
    # production incident in services/generation/prompts.py.
    pronoun: Optional[str] = None
    description: Optional[str] = None
    faction_id: Optional[int] = Field(default=None, foreign_key="faction.id")
    location_id: Optional[int] = Field(default=None, foreign_key="location.id")
    universe_id: int = Field(default=1)  # NEW: multiverse tracking
    story_id: Optional[int] = Field(default=None, foreign_key="story.id", index=True)
    # Audit trail of superseded field values; see Faction.history above.
    history: List[Dict[str, Any]] = Field(
        default_factory=list, sa_type=JSON, sa_column_kwargs={"server_default": text("'[]'::json")}
    )

    # Relationships. location/ruled_locations both link Character<->Location
    # through two distinct foreign keys (Character.location_id and
    # Location.ruler_id), so each side must pin its own foreign_keys or
    # SQLAlchemy cannot auto-detect which column a given relationship means.
    faction: Optional[Faction] = Relationship(back_populates="characters")
    location: Optional["Location"] = Relationship(
        back_populates="characters",
        sa_relationship_kwargs={"foreign_keys": "[Character.location_id]"},
    )
    ruled_locations: List["Location"] = Relationship(
        back_populates="ruler",
        sa_relationship_kwargs={"foreign_keys": "[Location.ruler_id]"},
    )
    abilities: List["Ability"] = Relationship(back_populates="character")
    appearances: List["ChapterAppearance"] = Relationship(back_populates="character")


class Location(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    type: str  # world, plane, dimension, city, dungeon
    description: Optional[str] = None
    parent_id: Optional[int] = Field(default=None, foreign_key="location.id")
    # The character who rules/leads this location, if the story establishes
    # one; resolved from a proposed location's ruler_reference. Distinct
    # foreign key from Character.location_id, so both sides of both
    # relationships below must pin foreign_keys explicitly.
    ruler_id: Optional[int] = Field(default=None, foreign_key="character.id")
    meta_info: Optional[str] = None  # climate, culture, resources
    universe_id: int = Field(default=1)  # NEW: multiverse tracking
    story_id: Optional[int] = Field(default=None, foreign_key="story.id", index=True)
    # Audit trail of superseded field values; see Faction.history above.
    history: List[Dict[str, Any]] = Field(
        default_factory=list, sa_type=JSON, sa_column_kwargs={"server_default": text("'[]'::json")}
    )

    # Relationships
    sub_locations: List["Location"] = Relationship(back_populates="parent")
    parent: Optional["Location"] = Relationship(back_populates="sub_locations",
        sa_relationship_kwargs={"remote_side": "Location.id"})
    characters: List[Character] = Relationship(
        back_populates="location",
        sa_relationship_kwargs={"foreign_keys": "[Character.location_id]"},
    )
    ruler: Optional[Character] = Relationship(
        back_populates="ruled_locations",
        sa_relationship_kwargs={"foreign_keys": "[Location.ruler_id]"},
    )


class Chapter(SQLModel, table=True):
    __table_args__ = (
        Index(
            "uq_chapter_story_number",
            "story_id",
            "number",
            unique=True,
            postgresql_where=text("story_id IS NOT NULL"),
        ),
        UniqueConstraint("generation_job_id", name="uq_chapter_generation_job_id"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    number: int
    title: Optional[str] = None
    text: str
    summary: Optional[str] = None  # NEW: short summary for AI context
    created_at: datetime = Field(default_factory=datetime.now)
    meta_info: Optional[str] = None  # JSON string with actions, AI expansion notes
    universe_id: int = Field(default=1)  # NEW: multiverse tracking
    story_id: Optional[int] = Field(default=None, foreign_key="story.id")
    generation_job_id: Optional[int] = Field(default=None, foreign_key="generationjob.id")
    # The whole relationship index as it stands at the end of this chapter.
    relationships: List[Dict[str, Any]] = Field(
        default_factory=list, sa_type=JSON, sa_column_kwargs={"server_default": text("'[]'::json")}
    )

    # Relationships
    appearances: List["ChapterAppearance"] = Relationship(back_populates="chapter")


# ------------------------
# Power System Models
# ------------------------

class PowerSystem(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    description: Optional[str] = None
    stage_order: Optional[str] = None  # JSON list of stage names (e.g., ["Qi", "Core", "Nascent"])
    meta_info: Optional[str] = None  # rules, laws, weaknesses
    story_id: Optional[int] = Field(default=None, foreign_key="story.id", index=True)
    # Audit trail of superseded field values; see Faction.history above.
    history: List[Dict[str, Any]] = Field(
        default_factory=list, sa_type=JSON, sa_column_kwargs={"server_default": text("'[]'::json")}
    )

    abilities: List["Ability"] = Relationship(back_populates="power_system")


class Ability(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    description: Optional[str] = None
    power_system_id: Optional[int] = Field(default=None, foreign_key="powersystem.id")
    character_id: Optional[int] = Field(default=None, foreign_key="character.id")
    story_id: Optional[int] = Field(default=None, foreign_key="story.id", index=True)
    # Audit trail of superseded field values; see Faction.history above.
    history: List[Dict[str, Any]] = Field(
        default_factory=list, sa_type=JSON, sa_column_kwargs={"server_default": text("'[]'::json")}
    )

    # Relationships
    power_system: Optional[PowerSystem] = Relationship(back_populates="abilities")
    character: Optional[Character] = Relationship(back_populates="abilities")


class Species(SQLModel, table=True):
    """Story-owned canonical record of a race/species so traits stay consistent."""

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    traits: Optional[str] = None
    description: Optional[str] = None
    meta_info: Optional[str] = None
    story_id: Optional[int] = Field(default=None, foreign_key="story.id", index=True)
    # Audit trail of superseded field values; see Faction.history above.
    history: List[Dict[str, Any]] = Field(
        default_factory=list, sa_type=JSON, sa_column_kwargs={"server_default": text("'[]'::json")}
    )


# ------------------------
# Style Reference Library (ingested epubs; prose inspiration only, never canon)
# ------------------------

class ReferenceBook(SQLModel, table=True):
    """An ingested epub used only as prose-style inspiration for the writer.

    A null story_id makes the book part of the shared global library, visible
    to every story; setting story_id scopes it to one story's runs only.
    """

    id: Optional[int] = Field(default=None, primary_key=True)
    title: str
    author: Optional[str] = None
    source_filename: Optional[str] = None
    story_id: Optional[int] = Field(default=None, foreign_key="story.id", index=True)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), sa_type=DateTime(timezone=True)
    )

    chunks: List["ReferenceChunk"] = Relationship(back_populates="book")


class ReferenceChunk(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    reference_book_id: int = Field(foreign_key="referencebook.id", index=True)
    chunk_number: int
    text: str = Field(sa_column=Column(Text))

    book: Optional[ReferenceBook] = Relationship(back_populates="chunks")


# ------------------------
# Linking Tables
# ------------------------

class ChapterAppearance(SQLModel, table=True):
    """Tracks which characters appear in which chapters, and their role there."""
    id: Optional[int] = Field(default=None, primary_key=True)
    chapter_id: int = Field(foreign_key="chapter.id")
    character_id: int = Field(foreign_key="character.id")
    role_in_chapter: Optional[str] = None  # e.g., protagonist, antagonist, cameo
    story_id: Optional[int] = Field(default=None, foreign_key="story.id", index=True)

    # Relationships
    chapter: Chapter = Relationship(back_populates="appearances")
    character: Character = Relationship(back_populates="appearances")



class ChapterChunk(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    chapter_id: int  # links to Chapter
    chunk_number: int
    text: str
    universe_id: int = Field(default=1)  # NEW: multiverse tracking
    created_at: datetime = Field(default_factory=datetime.now)
    embedding: Optional[list[float]] = Field(
        default=None, sa_column=Column(ARRAY(FLOAT))
    )
    story_id: Optional[int] = Field(default=None, foreign_key="story.id", index=True)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Story(SQLModel, table=True):
    """Workspace identity for a novel; its requested title belongs to its spec."""

    id: Optional[int] = Field(default=None, primary_key=True)
    display_name: str = Field(max_length=160)
    created_at: datetime = Field(
        default_factory=_utc_now, sa_type=DateTime(timezone=True)
    )
    updated_at: datetime = Field(
        default_factory=_utc_now,
        sa_type=DateTime(timezone=True),
        sa_column_kwargs={"onupdate": _utc_now},
    )


class NovelSpecification(SQLModel, table=True):
    """Flexible, versioned story requirements and their source provenance."""

    __table_args__ = (
        CheckConstraint(
            "schema_version > 0",
            name="ck_novelspecification_schema_version_positive",
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    story_id: int = Field(foreign_key="story.id", unique=True)
    schema_version: int = Field(default=1)
    data: Dict[str, Any] = Field(default_factory=dict, sa_type=JSON)
    source: Optional[str] = None
    provenance: Optional[Dict[str, Any]] = Field(default=None, sa_type=JSON)
    created_at: datetime = Field(
        default_factory=_utc_now, sa_type=DateTime(timezone=True)
    )
    updated_at: datetime = Field(
        default_factory=_utc_now,
        sa_type=DateTime(timezone=True),
        sa_column_kwargs={"onupdate": _utc_now},
    )


class GenerationJob(SQLModel, table=True):
    """Durable, story-scoped lifecycle state for one chapter generation run."""

    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'published', 'warning_review', 'cancelled', 'failed')",
            name="ck_generationjob_status",
        ),
        CheckConstraint(
            "stage IS NULL OR stage IN ('retrieval', 'plan', 'contract', 'writing', 'validation', 'revision', 'publication')",
            name="ck_generationjob_stage",
        ),
        CheckConstraint("attempt_count >= 0", name="ck_generationjob_attempt_count_nonnegative"),
        CheckConstraint("provider_call_count >= 0", name="ck_generationjob_provider_call_count_nonnegative"),
        CheckConstraint("revision_count >= 0", name="ck_generationjob_revision_count_nonnegative"),
        CheckConstraint("writer_call_count >= 0", name="ck_generationjob_writer_call_count_nonnegative"),
        CheckConstraint("brain_call_count >= 0", name="ck_generationjob_brain_call_count_nonnegative"),
        CheckConstraint("analysis_call_count >= 0", name="ck_generationjob_analysis_call_count_nonnegative"),
        CheckConstraint("reranker_call_count >= 0", name="ck_generationjob_reranker_call_count_nonnegative"),
        UniqueConstraint("id", "story_id", name="uq_generationjob_id_story_id"),
        Index(
            "uq_generationjob_active_story",
            "story_id",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    story_id: int = Field(foreign_key="story.id", index=True)
    status: str = Field(default="queued", max_length=32, index=True, sa_column_kwargs={"server_default": text("'queued'")})
    stage: Optional[str] = Field(default=None, max_length=32)
    steering: Optional[str] = Field(default=None, max_length=2000)
    created_at: datetime = Field(default_factory=_utc_now, sa_type=DateTime(timezone=True))
    updated_at: datetime = Field(
        default_factory=_utc_now,
        sa_type=DateTime(timezone=True),
        sa_column_kwargs={"onupdate": _utc_now},
    )
    started_at: Optional[datetime] = Field(default=None, sa_type=DateTime(timezone=True))
    finished_at: Optional[datetime] = Field(default=None, sa_type=DateTime(timezone=True))
    attempt_count: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    provider_call_count: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    revision_count: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    writer_call_count: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    brain_call_count: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    analysis_call_count: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    reranker_call_count: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    stage_progress: Dict[str, Any] = Field(default_factory=dict, sa_type=JSON, sa_column_kwargs={"server_default": text("'{}'::json")})
    cancellation_requested: bool = Field(default=False, sa_column_kwargs={"server_default": text("false")})
    error_category: Optional[str] = Field(default=None, max_length=80)
    error_message: Optional[str] = Field(default=None, max_length=500)
    recovery_metadata: Dict[str, Any] = Field(default_factory=dict, sa_type=JSON, sa_column_kwargs={"server_default": text("'{}'::json")})

    draft: Optional["ChapterDraft"] = Relationship(
        back_populates="generation_job",
        sa_relationship_kwargs={"uselist": False, "lazy": "selectin"},
    )

    @property
    def draft_id(self) -> Optional[int]:
        """Return the persisted draft link through ChapterDraft's unique job FK."""
        return self.draft.id if self.draft is not None else None

    @property
    def published_chapter_id(self) -> Optional[int]:
        """Expose the safe publication link stored in public stage progress."""
        value = (self.stage_progress or {}).get("published_chapter_id")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @property
    def recovery_attempt_count(self) -> int:
        """Expose a safe retry count without exposing recovery internals."""
        value = (self.recovery_metadata or {}).get("recovery_attempts", 0)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    @property
    def total_cost_usd(self) -> float:
        """Expose the running provider spend without exposing recovery internals."""
        value = (self.recovery_metadata or {}).get("total_cost_usd", 0.0)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


class ChapterDraft(SQLModel, table=True):
    """Editable, non-canonical generation artifact awaiting validation/publication."""

    __table_args__ = (
        CheckConstraint("content_revision >= 0", name="ck_chapterdraft_content_revision_nonnegative"),
        CheckConstraint(
            "validation_revision IS NULL OR validation_revision >= 0",
            name="ck_chapterdraft_validation_revision_nonnegative",
        ),
        CheckConstraint(
            "validation_revision IS NULL OR validation_revision = content_revision",
            name="ck_chapterdraft_validation_revision_not_stale",
        ),
        CheckConstraint(
            "proposed_number IS NULL OR proposed_number > 0",
            name="ck_chapterdraft_proposed_number_positive",
        ),
        UniqueConstraint("generation_job_id", name="uq_chapterdraft_generation_job_id"),
        ForeignKeyConstraint(
            ["generation_job_id", "story_id"],
            ["generationjob.id", "generationjob.story_id"],
            name="fk_chapterdraft_job_story_generationjob",
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    story_id: int = Field(foreign_key="story.id", index=True)
    generation_job_id: int
    proposed_number: Optional[int] = None
    proposed_title: Optional[str] = Field(default=None, max_length=200)
    plan: Optional[Dict[str, Any]] = Field(default=None, sa_type=JSON)
    contract: Optional[Dict[str, Any]] = Field(default=None, sa_type=JSON)
    sections: List[Dict[str, Any]] = Field(default_factory=list, sa_type=JSON, sa_column_kwargs={"server_default": text("'[]'::json")})
    validation_result: Optional[Dict[str, Any]] = Field(default=None, sa_type=JSON)
    current_text: str = Field(default="", sa_type=Text, sa_column_kwargs={"server_default": text("''")})
    content_revision: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    validation_revision: Optional[int] = None
    created_at: datetime = Field(default_factory=_utc_now, sa_type=DateTime(timezone=True))
    updated_at: datetime = Field(
        default_factory=_utc_now,
        sa_type=DateTime(timezone=True),
        sa_column_kwargs={"onupdate": _utc_now},
    )
    published_at: Optional[datetime] = Field(default=None, sa_type=DateTime(timezone=True))

    generation_job: GenerationJob = Relationship(back_populates="draft")
