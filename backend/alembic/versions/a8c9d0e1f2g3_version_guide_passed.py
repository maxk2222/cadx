"""version.guide_passed_at: manual "passed" mark on guide runs

AR visibility rule: a project's published guide is offered to headsets only
when its source version is user-accepted AND passed — status==succeeded or
this manual override (a needs_review run the user verified as shippable).

Revision ID: a8c9d0e1f2g3
Revises: z7p8q9r0s1t2
Create Date: 2026-12-02 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

revision = "a8c9d0e1f2g3"
down_revision = "z7p8q9r0s1t2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "version",
        sa.Column("guide_passed_at", sa.DateTime(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("version", "guide_passed_at")
