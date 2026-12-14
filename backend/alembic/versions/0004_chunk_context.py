"""chunk context

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-14 19:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("chunks", sa.Column("context", sa.Text(), nullable=True))
    op.create_table(
        "chunk_contexts",
        sa.Column("key", sa.String(length=64), primary_key=True),
        sa.Column("context", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("chunk_contexts")
    op.drop_column("chunks", "context")
