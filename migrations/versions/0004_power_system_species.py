"""Story-scope power systems/abilities and add a species entity for continuity.

Revision ID: 0004_power_system_species
Revises: 0003_generation_reranker_budget
Create Date: 2026-09-27
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0004_power_system_species"
down_revision: Union[str, None] = "0003_generation_reranker_budget"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Nullable story ownership keeps all pre-existing global rows intact.
    for table in ("powersystem", "ability"):
        op.add_column(table, sa.Column("story_id", sa.Integer(), nullable=True))
        op.create_foreign_key(
            f"fk_{table}_story_id_story", table, "story", ["story_id"], ["id"]
        )
        op.create_index(f"ix_{table}_story_id", table, ["story_id"])

    op.create_table(
        "species",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("traits", sa.Text(), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("meta_info", sa.Text(), nullable=True),
        sa.Column("story_id", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(["story_id"], ["story.id"], name="fk_species_story_id_story"),
    )
    op.create_index("ix_species_story_id", "species", ["story_id"])


def downgrade() -> None:
    op.drop_index("ix_species_story_id", table_name="species")
    op.drop_table("species")

    for table in ("ability", "powersystem"):
        op.drop_index(f"ix_{table}_story_id", table_name=table)
        op.drop_constraint(f"fk_{table}_story_id_story", table, type_="foreignkey")
        op.drop_column(table, "story_id")
