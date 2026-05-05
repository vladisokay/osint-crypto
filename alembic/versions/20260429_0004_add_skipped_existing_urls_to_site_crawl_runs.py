"""Add skipped-existing count to persisted site crawl runs."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20260429_0004"
down_revision = "20260429_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "site_crawl_runs",
        sa.Column(
            "skipped_existing_urls",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )


def downgrade() -> None:
    op.drop_column("site_crawl_runs", "skipped_existing_urls")
