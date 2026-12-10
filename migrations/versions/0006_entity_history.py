"""Add an append-only history column to the 5 extracted-entity tables.

Revision ID: 0006_entity_history
Revises: 0005_reference_library
Create Date: 2026-09-29

Production incident: when a proposed character/faction/location/power
system/species already exists, publish_draft never updated its fields with
newly-proposed values -- a character's power level or a faction's status
could go stale forever and keep getting fed into every future prompt as
outdated fact. The fix overwrites the current field and appends the
superseded value here instead of discarding it, so a correction is both
applied and auditable.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0006_entity_history"
down_revision: Union[str, None] = "0005_reference_library"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLES = ("faction", "character", "location", "powersystem", "species")


def upgrade() -> None:
    for table in _TABLES:
        op.add_column(
            table,
            sa.Column(
                "history",
                sa.JSON(),
                nullable=False,
                server_default=sa.text("'[]'::json"),
            ),
        )


def downgrade() -> None:
    for table in _TABLES:
        op.drop_column(table, "history")
