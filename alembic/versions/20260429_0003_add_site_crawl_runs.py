"""Add persisted recursive site crawl run summaries."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20260429_0003"
down_revision = "20260429_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "site_crawl_runs",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("seed_urls", sa.JSON(), nullable=False),
        sa.Column("allow_domains", sa.JSON(), nullable=False),
        sa.Column("max_depth", sa.Integer(), nullable=False),
        sa.Column("max_pages", sa.Integer(), nullable=False),
        sa.Column("discovered_urls", sa.Integer(), nullable=False),
        sa.Column("duplicate_urls_skipped", sa.Integer(), nullable=False),
        sa.Column("requested_urls", sa.Integer(), nullable=False),
        sa.Column("accepted_urls", sa.Integer(), nullable=False),
        sa.Column("rejected_urls", sa.Integer(), nullable=False),
        sa.Column("fetched_pages", sa.Integer(), nullable=False),
        sa.Column("failed_urls", sa.Integer(), nullable=False),
        sa.Column("pages_with_mentions", sa.Integer(), nullable=False),
        sa.Column("total_mentions", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("site_crawl_runs")
