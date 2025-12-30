"""init

Revision ID: 0001_init
Revises:
Create Date: 2025-12-30
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0001_init"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "admin_users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_admin_users_email", "admin_users", ["email"], unique=True)

    op.create_table(
        "fatwas",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("fatwa_uid", sa.String(length=128), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False, server_default=""),
        sa.Column("category", sa.String(length=128), nullable=False, server_default=""),
        sa.Column("source_name", sa.String(length=256), nullable=False, server_default=""),
        sa.Column("url", sa.String(length=1024), nullable=True),
        sa.Column("page_or_time", sa.String(length=64), nullable=True),
        sa.Column("content_text", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_fatwas_fatwa_uid", "fatwas", ["fatwa_uid"], unique=True)

    op.create_table(
        "chunks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("fatwa_id", sa.Integer(), sa.ForeignKey("fatwas.id", ondelete="CASCADE"), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False, server_default=""),
        sa.Column("category", sa.String(length=128), nullable=False, server_default=""),
        sa.Column("source_name", sa.String(length=256), nullable=False, server_default=""),
        sa.Column("url", sa.String(length=1024), nullable=True),
        sa.Column("page_or_time", sa.String(length=64), nullable=True),
        sa.Column("chroma_id", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_chunks_fatwa_id", "chunks", ["fatwa_id"])
    op.create_index("ix_chunks_chroma_id", "chunks", ["chroma_id"], unique=True)

    op.create_table(
        "feedback",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("rating", sa.String(length=8), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_feedback_session_id", "feedback", ["session_id"])

    op.create_table(
        "failed_questions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("refusal_reason", sa.String(length=64), nullable=False, server_default="UNKNOWN"),
        sa.Column("confidence", sa.String(length=16), nullable=False, server_default="LOW"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_failed_questions_session_id", "failed_questions", ["session_id"])


def downgrade() -> None:
    op.drop_index("ix_failed_questions_session_id", table_name="failed_questions")
    op.drop_table("failed_questions")
    op.drop_index("ix_feedback_session_id", table_name="feedback")
    op.drop_table("feedback")
    op.drop_index("ix_chunks_chroma_id", table_name="chunks")
    op.drop_index("ix_chunks_fatwa_id", table_name="chunks")
    op.drop_table("chunks")
    op.drop_index("ix_fatwas_fatwa_uid", table_name="fatwas")
    op.drop_table("fatwas")
    op.drop_index("ix_admin_users_email", table_name="admin_users")
    op.drop_table("admin_users")

