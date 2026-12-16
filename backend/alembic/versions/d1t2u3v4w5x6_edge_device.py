"""edge_device table — paired kiara-edge workstations (edge auto-connect)

One row per edge workstation that ever registered: the edge generates its own
id and high-entropy token, only the token's sha256 lives here, and the status
column is the admin's trust decision (pending → approved/rejected). Mirrors
the syncdevice pairing model; machine_caps caches the untrusted hello payload
for display. See kiara/edge_devices.py for the rules that make the flow sound.

The tuple down_revision also merges the fork the syncdevice migration left
(main chain a8q9r0s1t2u3 + pairing branch c0s1t2u3v4w5) back into one head.

Revision ID: d1t2u3v4w5x6
Revises: a8q9r0s1t2u3, c0s1t2u3v4w5
Create Date: 2026-12-17 00:00:00.000000

"""

from alembic import op

revision = "d1t2u3v4w5x6"
down_revision = ("a8q9r0s1t2u3", "c0s1t2u3v4w5")
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS edgedevice (
            id UUID PRIMARY KEY,
            edge_id VARCHAR NOT NULL,
            name VARCHAR NOT NULL DEFAULT '',
            token_hash VARCHAR NOT NULL DEFAULT '',
            status VARCHAR NOT NULL DEFAULT 'pending',
            machine_caps JSON,
            created_at TIMESTAMPTZ,
            decided_at TIMESTAMPTZ,
            last_seen_at TIMESTAMPTZ
        )
        """
    )
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_edgedevice_edge_id ON edgedevice (edge_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_edgedevice_token_hash ON edgedevice (token_hash)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS edgedevice")
