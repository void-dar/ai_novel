"""Add durable chapter generation jobs, drafts, and story ownership.

Revision ID: 0002_autonomous_generation
Revises: 0001_story_foundation
Create Date: 2026-09-26
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0002_autonomous_generation"
down_revision: Union[str, None] = "0001_story_foundation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "generationjob",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("story_id", sa.Integer(), sa.ForeignKey("story.id"), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="queued"),
        sa.Column("stage", sa.String(length=32), nullable=True),
        sa.Column("steering", sa.String(length=2000), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("provider_call_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("revision_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("writer_call_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("brain_call_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("analysis_call_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("stage_progress", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("cancellation_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("error_category", sa.String(length=80), nullable=True),
        sa.Column("error_message", sa.String(length=500), nullable=True),
        sa.Column("recovery_metadata", sa.JSON(), nullable=False, server_default="{}"),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'published', 'warning_review', 'cancelled', 'failed')",
            name="ck_generationjob_status",
        ),
        sa.CheckConstraint(
            "stage IS NULL OR stage IN ('retrieval', 'plan', 'contract', 'writing', 'validation', 'revision', 'publication')",
            name="ck_generationjob_stage",
        ),
        sa.CheckConstraint("attempt_count >= 0", name="ck_generationjob_attempt_count_nonnegative"),
        sa.CheckConstraint("provider_call_count >= 0", name="ck_generationjob_provider_call_count_nonnegative"),
        sa.CheckConstraint("revision_count >= 0", name="ck_generationjob_revision_count_nonnegative"),
        sa.CheckConstraint("writer_call_count >= 0", name="ck_generationjob_writer_call_count_nonnegative"),
        sa.CheckConstraint("brain_call_count >= 0", name="ck_generationjob_brain_call_count_nonnegative"),
        sa.CheckConstraint("analysis_call_count >= 0", name="ck_generationjob_analysis_call_count_nonnegative"),
        sa.UniqueConstraint("id", "story_id", name="uq_generationjob_id_story_id"),
    )
    op.create_index("ix_generationjob_story_id", "generationjob", ["story_id"])
    op.create_index("ix_generationjob_status", "generationjob", ["status"])
    op.create_index(
        "uq_generationjob_active_story",
        "generationjob",
        ["story_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )

    op.create_table(
        "chapterdraft",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("story_id", sa.Integer(), sa.ForeignKey("story.id"), nullable=False),
        sa.Column("generation_job_id", sa.Integer(), nullable=False),
        sa.Column("proposed_number", sa.Integer(), nullable=True),
        sa.Column("proposed_title", sa.String(length=200), nullable=True),
        sa.Column("plan", sa.JSON(), nullable=True),
        sa.Column("contract", sa.JSON(), nullable=True),
        sa.Column("sections", sa.JSON(), nullable=False, server_default="[]"),
        sa.Column("validation_result", sa.JSON(), nullable=True),
        sa.Column("current_text", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("content_revision", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("validation_revision", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("generation_job_id", name="uq_chapterdraft_generation_job_id"),
        sa.ForeignKeyConstraint(
            ["generation_job_id", "story_id"],
            ["generationjob.id", "generationjob.story_id"],
            name="fk_chapterdraft_job_story_generationjob",
        ),
        sa.CheckConstraint("content_revision >= 0", name="ck_chapterdraft_content_revision_nonnegative"),
        sa.CheckConstraint(
            "validation_revision IS NULL OR validation_revision >= 0",
            name="ck_chapterdraft_validation_revision_nonnegative",
        ),
        sa.CheckConstraint(
            "validation_revision IS NULL OR validation_revision = content_revision",
            name="ck_chapterdraft_validation_revision_not_stale",
        ),
        sa.CheckConstraint(
            "proposed_number IS NULL OR proposed_number > 0",
            name="ck_chapterdraft_proposed_number_positive",
        ),
    )
    op.create_index("ix_chapterdraft_story_id", "chapterdraft", ["story_id"])

    # Add the publication idempotency link only after generationjob exists.
    op.add_column("chapter", sa.Column("generation_job_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        "fk_chapter_generation_job_id_generationjob",
        "chapter",
        "generationjob",
        ["generation_job_id"],
        ["id"],
    )
    op.create_unique_constraint(
        "uq_chapter_generation_job_id", "chapter", ["generation_job_id"]
    )
    op.create_index(
        "uq_chapter_story_number",
        "chapter",
        ["story_id", "number"],
        unique=True,
        postgresql_where=sa.text("story_id IS NOT NULL"),
    )

    # Nullable story ownership keeps all pre-existing world/retrieval rows intact.
    for table in ("faction", "character", "location", "chapterappearance", "chapterchunk"):
        op.add_column(table, sa.Column("story_id", sa.Integer(), nullable=True))
        op.create_foreign_key(
            f"fk_{table}_story_id_story", table, "story", ["story_id"], ["id"]
        )
        op.create_index(f"ix_{table}_story_id", table, ["story_id"])


def downgrade() -> None:
    for table in ("chapterchunk", "chapterappearance", "location", "character", "faction"):
        op.drop_index(f"ix_{table}_story_id", table_name=table)
        op.drop_constraint(f"fk_{table}_story_id_story", table, type_="foreignkey")
        op.drop_column(table, "story_id")

    op.drop_index("uq_chapter_story_number", table_name="chapter")
    op.drop_constraint("uq_chapter_generation_job_id", "chapter", type_="unique")
    op.drop_constraint(
        "fk_chapter_generation_job_id_generationjob", "chapter", type_="foreignkey"
    )
    op.drop_column("chapter", "generation_job_id")

    op.drop_index("ix_chapterdraft_story_id", table_name="chapterdraft")
    op.drop_table("chapterdraft")

    op.drop_index("uq_generationjob_active_story", table_name="generationjob")
    op.drop_index("ix_generationjob_status", table_name="generationjob")
    op.drop_index("ix_generationjob_story_id", table_name="generationjob")
    op.drop_table("generationjob")
