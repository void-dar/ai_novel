"""Validated API schemas for story workspaces and novel specifications."""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field as PydanticField, StrictInt


class StoryCreate(BaseModel):
    display_name: str = PydanticField(min_length=1, max_length=160)


class StoryUpdate(BaseModel):
    display_name: str = PydanticField(min_length=1, max_length=160)


class StoryRead(StoryCreate):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    updated_at: datetime


class SpecificationData(BaseModel):
    """Known optional novel requirements; custom fields are preserved verbatim."""

    model_config = ConfigDict(extra="allow")

    title: Optional[str] = PydanticField(default=None, min_length=1, max_length=200)
    premise: Optional[str] = None
    genre: Optional[str] = None
    subgenre: Optional[str] = None
    tone: Optional[str] = None
    atmosphere: Optional[str] = None
    themes: Optional[list[str]] = None
    pov: Optional[str] = None
    tense: Optional[str] = None
    prose_preferences: Optional[str] = None
    dialogue_preferences: Optional[str] = None
    description_preferences: Optional[str] = None
    pacing: Optional[str] = None
    target_chapter_words: Optional[StrictInt] = PydanticField(default=4000, gt=0, le=100_000)
    maturity: Optional[str] = None
    content_preferences: Optional[dict[str, Any]] = None
    world_requirements: Optional[str] = None
    character_requirements: Optional[str] = None
    # Shown to the writer only, never the planner, so it shapes voice, not plot.
    protagonist_example: Optional[str] = None
    progression_requirements: Optional[str] = None
    plot_requirements: Optional[str] = None
    structure_requirements: Optional[str] = None
    avoidances: Optional[list[str]] = None
    reference_profile_ids: Optional[list[str]] = None
    custom_instructions: Optional[str] = None


class NovelSpecificationCreate(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = PydanticField(default=1, ge=1)
    data: SpecificationData
    source: Optional[str] = None
    provenance: Optional[dict[str, Any]] = None


class NovelSpecificationRead(NovelSpecificationCreate):
    model_config = ConfigDict(from_attributes=True, extra="allow")

    id: int
    story_id: int
    created_at: datetime
    updated_at: datetime
