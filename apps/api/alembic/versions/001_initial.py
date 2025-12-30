"""Initial migration

Revision ID: 001_initial
Revises: 
Create Date: 2024-01-01 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '001_initial'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Admin users table
    op.create_table(
        'admin_users',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('email', sa.String(255), nullable=False, unique=True),
        sa.Column('hashed_password', sa.String(255), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()')),
    )
    op.create_index(op.f('ix_admin_users_email'), 'admin_users', ['email'], unique=True)
    
    # Fatwas table
    op.create_table(
        'fatwas',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('fatwa_id', sa.String(255), nullable=False, unique=True),
        sa.Column('title', sa.String(500), nullable=False),
        sa.Column('category', sa.String(255)),
        sa.Column('source_name', sa.String(255), nullable=False),
        sa.Column('url', sa.Text()),
        sa.Column('page_or_time', sa.String(100)),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('metadata', postgresql.JSON),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()')),
        sa.Column('updated_at', sa.DateTime(timezone=True)),
    )
    op.create_index(op.f('ix_fatwas_fatwa_id'), 'fatwas', ['fatwa_id'], unique=True)
    
    # Chunks table
    op.create_table(
        'chunks',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('chunk_id', sa.String(255), nullable=False, unique=True),
        sa.Column('fatwa_id', sa.String(255), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('metadata', postgresql.JSON),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()')),
        sa.ForeignKeyConstraint(['fatwa_id'], ['fatwas.fatwa_id']),
    )
    op.create_index(op.f('ix_chunks_chunk_id'), 'chunks', ['chunk_id'], unique=True)
    op.create_index(op.f('ix_chunks_fatwa_id'), 'chunks', ['fatwa_id'])
    
    # Feedback table
    op.create_table(
        'feedback',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('session_id', sa.String(255)),
        sa.Column('message', sa.Text(), nullable=False),
        sa.Column('rating', sa.Integer(), nullable=False),
        sa.Column('note', sa.Text()),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()')),
    )
    op.create_index(op.f('ix_feedback_session_id'), 'feedback', ['session_id'])
    
    # Failed questions table
    op.create_table(
        'failed_questions',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('session_id', sa.String(255)),
        sa.Column('message', sa.Text(), nullable=False),
        sa.Column('refusal_reason', sa.Text()),
        sa.Column('confidence', sa.String(50)),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()')),
    )
    op.create_index(op.f('ix_failed_questions_session_id'), 'failed_questions', ['session_id'])


def downgrade() -> None:
    op.drop_table('failed_questions')
    op.drop_table('feedback')
    op.drop_table('chunks')
    op.drop_table('fatwas')
    op.drop_table('admin_users')
