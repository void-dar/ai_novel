"""Response contracts for the style-reference (ingested epub) library."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ReferenceBookRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    author: str | None
    source_filename: str | None
    story_id: int | None
    created_at: datetime
    chunk_count: int = 0
