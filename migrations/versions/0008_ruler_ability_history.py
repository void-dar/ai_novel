"""Add location.ruler_id and an audit-trail history column to ability.

Revision ID: 0008_ruler_ability_history
Revises: 0007_character_pronoun
Create Date: 2026-09-29

Two related gaps found while auditing entity wiring: a location's `ruler`
was already a documented use case for the analysis prompt's `reference`
field, but Location had no column to hold that relationship at all; and
Ability -- an entire entity type -- was never created or read anywhere in
the generation pipeline. Ability gets the same audit-trail `history` column
as every other extracted entity so `_apply_entity_update` can be reused for
it unmodified.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0008_ruler_ability_history"
down_revision: Union[str, None] = "0007_character_pronoun"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "location", sa.Column("ruler_id", sa.Integer(), sa.ForeignKey("character.id"), nullable=True)
    )
    op.add_column(
        "ability",
        sa.Column(
            "history",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'::json"),
        ),
    )


def downgrade() -> None:
    op.drop_column("ability", "history")
    op.drop_column("location", "ruler_id")
