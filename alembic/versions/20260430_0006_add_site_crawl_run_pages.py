"""Add persisted page-level summaries for recursive crawl runs."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20260430_0006"
down_revision = "20260429_0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "site_crawl_run_pages",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("site_crawl_run_id", sa.Integer(), nullable=False),
        sa.Column("url", sa.String(length=2048), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("source_type", sa.String(length=50), nullable=True),
        sa.Column("total_mentions", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("labels_distribution", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("networks_distribution", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["site_crawl_run_id"], ["site_crawl_runs.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_site_crawl_run_pages_site_crawl_run_id"),
        "site_crawl_run_pages",
        ["site_crawl_run_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_site_crawl_run_pages_site_crawl_run_id"),
        table_name="site_crawl_run_pages",
    )
    op.drop_table("site_crawl_run_pages")
