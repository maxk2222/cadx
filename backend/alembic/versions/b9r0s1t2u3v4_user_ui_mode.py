"""user ui_mode preference — per-user basic/advanced layout (ws-a.1).

The browser localStorage stays the pre-login layer; once authenticated
the preference follows the user across devices. empty = no preference
recorded yet (first login keeps whatever the browser already had).

Revision ID: b9r0s1t2u3v4
Revises: a8q9r0s1t2u3
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b9r0s1t2u3v4"
down_revision: str | Sequence[str] | None = "a8q9r0s1t2u3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("user", sa.Column("ui_mode", sa.String(), nullable=False, server_default=""))


def downgrade() -> None:
    op.drop_column("user", "ui_mode")
