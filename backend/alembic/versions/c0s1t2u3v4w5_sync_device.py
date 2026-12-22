"""sync_device table — paired AR headsets (F-026 device pairing)

One row per headset that ever registered: the device generates its own id and
high-entropy token, only the token's sha256 lives here, and the status column
is the admin's trust decision (pending → approved/rejected). See
kiara/sync_devices.py for the rules that make the flow sound.

Revision ID: c0s1t2u3v4w5
Revises: b9r0s1t2u3v4
Create Date: 2026-12-15 00:00:00.000000

"""

from alembic import op

revision = "c0s1t2u3v4w5"
down_revision = "b9r0s1t2u3v4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS syncdevice (
            id UUID PRIMARY KEY,
            device_id VARCHAR NOT NULL,
            name VARCHAR NOT NULL DEFAULT '',
            token_hash VARCHAR NOT NULL DEFAULT '',
            status VARCHAR NOT NULL DEFAULT 'pending',
            created_at TIMESTAMPTZ,
            decided_at TIMESTAMPTZ,
            last_seen_at TIMESTAMPTZ
        )
        """
    )
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ix_syncdevice_device_id ON syncdevice (device_id)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS syncdevice")
