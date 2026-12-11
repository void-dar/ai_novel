"""Keep the relationship index as it stands at the end of each chapter.

Revision ID: 0009_chapter_relationships
Revises: 0008_ruler_ability_history
Create Date: 2026-12-11

Stored on the chapter so that discarding chapters rolls the index back too.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0009_chapter_relationships"
down_revision: Union[str, None] = "0008_ruler_ability_history"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "chapter",
        sa.Column("relationships", sa.JSON(), nullable=False, server_default=sa.text("'[]'::json")),
    )


def downgrade() -> None:
    op.drop_column("chapter", "relationships")
