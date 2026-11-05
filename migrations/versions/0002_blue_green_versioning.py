"""Add blue/green versioning and admin authorization fields.

Revision ID: 0002_blue_green_versioning
Revises: 0001_initial
Create Date: 2026-11-05
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_blue_green_versioning"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Users: add is_superuser
    op.add_column("users", sa.Column("is_superuser", sa.Boolean(), nullable=False, server_default=sa.text("false")))

    # Documents: add active_version and staging_version
    op.add_column("documents", sa.Column("active_version", sa.Integer(), nullable=False, server_default=sa.text("1")))
    op.add_column("documents", sa.Column("staging_version", sa.Integer(), nullable=True))

    # Chunks: add doc_version and update unique constraint
    op.add_column("chunks", sa.Column("doc_version", sa.Integer(), nullable=False, server_default=sa.text("1")))
    try:
        op.drop_constraint("uq_chunks_document_index", "chunks", type_="unique")
    except Exception:
        pass
    op.create_unique_constraint("uq_chunks_document_index_version", "chunks", ["document_id", "chunk_index", "doc_version"])
    op.create_index("ix_chunks_document_version", "chunks", ["document_id", "doc_version"])


def downgrade() -> None:
    op.drop_index("ix_chunks_document_version", table_name="chunks")
    op.drop_constraint("uq_chunks_document_index_version", "chunks", type_="unique")
    op.create_unique_constraint("uq_chunks_document_index", "chunks", ["document_id", "chunk_index"])
    op.drop_column("chunks", "doc_version")
    op.drop_column("documents", "staging_version")
    op.drop_column("documents", "active_version")
    op.drop_column("users", "is_superuser")
