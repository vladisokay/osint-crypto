"""Add persisted discovery run summaries."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20260429_0002"
down_revision = "20260425_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "discovery_runs",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("registry_file", sa.String(length=2048), nullable=False),
        sa.Column("total_sources", sa.Integer(), nullable=False),
        sa.Column("enabled_sources", sa.Integer(), nullable=False),
        sa.Column("discovered_seed_urls", sa.Integer(), nullable=False),
        sa.Column("unique_candidate_urls", sa.Integer(), nullable=False),
        sa.Column("new_seed_urls", sa.Integer(), nullable=False),
        sa.Column("skipped_existing_urls", sa.Integer(), nullable=False),
        sa.Column("requested_urls", sa.Integer(), nullable=False),
        sa.Column("accepted_urls", sa.Integer(), nullable=False),
        sa.Column("rejected_urls", sa.Integer(), nullable=False),
        sa.Column("fetched_pages", sa.Integer(), nullable=False),
        sa.Column("failed_urls", sa.Integer(), nullable=False),
        sa.Column("total_mentions", sa.Integer(), nullable=False),
        sa.Column("refetch_existing", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("discovery_runs")
