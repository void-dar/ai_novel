"""Add an explicit pronoun column to the character table.

Revision ID: 0007_character_pronoun
Revises: 0006_entity_history
Create Date: 2026-09-29

Production incident: a chapter's flashback described the established male
protagonist as "the third daughter in a third-order family house" in the
same breath as calling him "he". The only place gender ever existed was a
stray pronoun buried inside the character's free-text description, which is
a weak, easy-to-miss anchor for a model to self-check against. This adds a
dedicated, explicit pronoun field so it is an unmissable fact in context
instead of an implicit one.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0007_character_pronoun"
down_revision: Union[str, None] = "0006_entity_history"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("character", sa.Column("pronoun", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("character", "pronoun")
