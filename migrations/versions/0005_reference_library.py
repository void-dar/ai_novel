"""Style-reference library: ingested epubs used only as writer-prose inspiration.

Revision ID: 0005_reference_library
Revises: 0004_power_system_species
Create Date: 2026-09-28
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0005_reference_library"
down_revision: Union[str, None] = "0004_power_system_species"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "referencebook",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("author", sa.String(), nullable=True),
        sa.Column("source_filename", sa.String(), nullable=True),
        sa.Column("story_id", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.ForeignKeyConstraint(
            ["story_id"], ["story.id"], name="fk_referencebook_story_id_story"
        ),
    )
    op.create_index("ix_referencebook_story_id", "referencebook", ["story_id"])

    op.create_table(
        "referencechunk",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("reference_book_id", sa.Integer(), nullable=False),
        sa.Column("chunk_number", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["reference_book_id"],
            ["referencebook.id"],
            name="fk_referencechunk_book_id_referencebook",
            ondelete="CASCADE",
        ),
    )
    op.create_index(
        "ix_referencechunk_reference_book_id", "referencechunk", ["reference_book_id"]
    )


def downgrade() -> None:
    op.drop_index(
        "ix_referencechunk_reference_book_id", table_name="referencechunk"
    )
    op.drop_table("referencechunk")
    op.drop_index("ix_referencebook_story_id", table_name="referencebook")
    op.drop_table("referencebook")
