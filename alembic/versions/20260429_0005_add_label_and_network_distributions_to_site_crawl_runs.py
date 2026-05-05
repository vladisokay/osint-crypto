"""Add label and network distributions to persisted site crawl runs."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20260429_0005"
down_revision = "20260429_0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "site_crawl_runs",
        sa.Column("labels_distribution", sa.JSON(), nullable=False, server_default="{}"),
    )
    op.add_column(
        "site_crawl_runs",
        sa.Column("networks_distribution", sa.JSON(), nullable=False, server_default="{}"),
    )


def downgrade() -> None:
    op.drop_column("site_crawl_runs", "networks_distribution")
    op.drop_column("site_crawl_runs", "labels_distribution")
