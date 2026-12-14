"""add user + authsession tables (multi-user v1: login + roles)

Revision ID: a8q9r0s1t2u3
Revises: a8c9d0e1f2g3
Create Date: 2026-12-14 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

revision = "a8q9r0s1t2u3"
down_revision = "a8c9d0e1f2g3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "user",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("username", sa.String(), nullable=False),
        sa.Column("password_hash", sa.String(), nullable=False, server_default=""),
        sa.Column("role", sa.String(), nullable=False, server_default="user"),
        sa.Column("disabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.TIMESTAMP(timezone=True), nullable=False),
    )
    op.create_index("ix_user_username", "user", ["username"], unique=True)
    op.create_table(
        "authsession",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("token_hash", sa.String(), nullable=False),
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey("user.id"), nullable=False),
        sa.Column("created_at", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("expires_at", sa.TIMESTAMP(timezone=True), nullable=False),
    )
    op.create_index("ix_authsession_token_hash", "authsession", ["token_hash"], unique=True)
    op.create_index("ix_authsession_user_id", "authsession", ["user_id"])


def downgrade() -> None:
    op.drop_table("authsession")
    op.drop_table("user")
