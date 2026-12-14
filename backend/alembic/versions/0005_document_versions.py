"""document versions and chunk content hash (incremental re-index)

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-14 22:30:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("version", sa.Integer(), nullable=False, server_default="0"))
    # 已入库成功的文档，现有切片就是第 1 版
    op.execute("UPDATE documents SET version = 1 WHERE status = 'completed'")
    op.add_column("chunks", sa.Column("version", sa.Integer(), nullable=False, server_default="1"))
    op.add_column("chunks", sa.Column("content_hash", sa.String(length=64), nullable=True))
    op.create_index("ix_chunks_version", "chunks", ["version"])
    op.add_column("ingest_jobs", sa.Column("version", sa.Integer(), nullable=False, server_default="1"))
    op.add_column("ingest_jobs", sa.Column("source_path", sa.String(length=512), nullable=True))
    op.add_column("ingest_jobs", sa.Column("source_sha256", sa.String(length=64), nullable=True))
    op.add_column("ingest_jobs", sa.Column("source_size", sa.Integer(), nullable=True))


def downgrade() -> None:
    for col in ("source_size", "source_sha256", "source_path", "version"):
        op.drop_column("ingest_jobs", col)
    op.drop_index("ix_chunks_version", table_name="chunks")
    op.drop_column("chunks", "content_hash")
    op.drop_column("chunks", "version")
    op.drop_column("documents", "version")
