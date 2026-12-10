"""Persist reranker calls as part of each generation job budget.

Revision ID: 0003_generation_reranker_budget
Revises: 0002_autonomous_generation
Create Date: 2026-09-26
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0003_generation_reranker_budget"
down_revision: Union[str, None] = "0002_autonomous_generation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "generationjob",
        sa.Column("reranker_call_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.create_check_constraint(
        "ck_generationjob_reranker_call_count_nonnegative",
        "generationjob",
        "reranker_call_count >= 0",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_generationjob_reranker_call_count_nonnegative",
        "generationjob",
        type_="check",
    )
    op.drop_column("generationjob", "reranker_call_count")
