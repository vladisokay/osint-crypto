"""Add persisted failed and rejected URL trace for recursive crawl runs."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20260430_0007"
down_revision = "20260430_0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "site_crawl_run_issues",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("site_crawl_run_id", sa.Integer(), nullable=False),
        sa.Column("issue_type", sa.String(length=20), nullable=False),
        sa.Column("url", sa.String(length=2048), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("depth", sa.Integer(), nullable=True),
        sa.Column("discovered_from", sa.String(length=2048), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["site_crawl_run_id"], ["site_crawl_runs.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_site_crawl_run_issues_site_crawl_run_id"),
        "site_crawl_run_issues",
        ["site_crawl_run_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_site_crawl_run_issues_issue_type"),
        "site_crawl_run_issues",
        ["issue_type"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_site_crawl_run_issues_issue_type"),
        table_name="site_crawl_run_issues",
    )
    op.drop_index(
        op.f("ix_site_crawl_run_issues_site_crawl_run_id"),
        table_name="site_crawl_run_issues",
    )
    op.drop_table("site_crawl_run_issues")
