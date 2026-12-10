"""Create the application schema and story foundation.

Revision ID: 0001_story_foundation
Revises:
Create Date: 2026-09-26
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "0001_story_foundation"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "faction",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("type", sa.String(), nullable=False),
        sa.Column("realm", sa.String(), nullable=True),
        sa.Column("description", sa.String(), nullable=True),
        sa.Column("meta_info", sa.String(), nullable=True),
        sa.Column("universe_id", sa.Integer(), nullable=False),
    )
    op.create_table(
        "location",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("type", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=True),
        sa.Column("parent_id", sa.Integer(), sa.ForeignKey("location.id"), nullable=True),
        sa.Column("meta_info", sa.String(), nullable=True),
        sa.Column("universe_id", sa.Integer(), nullable=False),
    )
    op.create_table(
        "powersystem",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=True),
        sa.Column("stage_order", sa.String(), nullable=True),
        sa.Column("meta_info", sa.String(), nullable=True),
    )
    op.create_table(
        "story",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("display_name", sa.String(length=160), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "chapter",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(), nullable=True),
        sa.Column("text", sa.String(), nullable=False),
        sa.Column("summary", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("meta_info", sa.String(), nullable=True),
        sa.Column("universe_id", sa.Integer(), nullable=False),
        sa.Column("story_id", sa.Integer(), sa.ForeignKey("story.id"), nullable=True),
    )
    op.create_table(
        "character",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("race", sa.String(), nullable=True),
        sa.Column("power_level", sa.String(), nullable=True),
        sa.Column("age", sa.Integer(), nullable=True),
        sa.Column("description", sa.String(), nullable=True),
        sa.Column("faction_id", sa.Integer(), sa.ForeignKey("faction.id"), nullable=True),
        sa.Column("location_id", sa.Integer(), sa.ForeignKey("location.id"), nullable=True),
        sa.Column("universe_id", sa.Integer(), nullable=False),
    )
    op.create_table(
        "ability",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=True),
        sa.Column("power_system_id", sa.Integer(), sa.ForeignKey("powersystem.id"), nullable=True),
        sa.Column("character_id", sa.Integer(), sa.ForeignKey("character.id"), nullable=True),
    )
    op.create_table(
        "chapterappearance",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("chapter_id", sa.Integer(), sa.ForeignKey("chapter.id"), nullable=False),
        sa.Column("character_id", sa.Integer(), sa.ForeignKey("character.id"), nullable=False),
        sa.Column("role_in_chapter", sa.String(), nullable=True),
    )
    op.create_table(
        "chapterchunk",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("chapter_id", sa.Integer(), nullable=False),
        sa.Column("chunk_number", sa.Integer(), nullable=False),
        sa.Column("text", sa.String(), nullable=False),
        sa.Column("universe_id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("embedding", postgresql.ARRAY(sa.Float()), nullable=True),
    )
    op.create_table(
        "novelspecification",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("story_id", sa.Integer(), sa.ForeignKey("story.id"), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
        sa.Column("source", sa.String(), nullable=True),
        sa.Column("provenance", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("story_id"),
        sa.CheckConstraint(
            "schema_version > 0",
            name="ck_novelspecification_schema_version_positive",
        ),
    )


def downgrade() -> None:
    op.drop_table("novelspecification")
    op.drop_table("chapterchunk")
    op.drop_table("chapterappearance")
    op.drop_table("ability")
    op.drop_table("character")
    op.drop_table("chapter")
    op.drop_table("story")
    op.drop_table("powersystem")
    op.drop_table("location")
    op.drop_table("faction")
