"""Initial storage schema."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20260425_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "sources",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("domain", sa.String(length=255), nullable=False),
        sa.Column("source_type", sa.String(length=50), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("domain"),
    )
    op.create_index("ix_sources_domain", "sources", ["domain"], unique=True)

    op.create_table(
        "pages",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("url", sa.String(length=2048), nullable=False),
        sa.Column("title", sa.String(length=500), nullable=True),
        sa.Column("fetched_at", sa.DateTime(), nullable=True),
        sa.Column("raw_text", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"]),
        sa.UniqueConstraint("url"),
    )
    op.create_index("ix_pages_source_id", "pages", ["source_id"], unique=False)

    op.create_table(
        "fetch_attempts",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=True),
        sa.Column("url", sa.String(length=2048), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("content_type", sa.String(length=255), nullable=True),
        sa.Column("source_type", sa.String(length=50), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("is_success", sa.Boolean(), nullable=False),
        sa.Column("is_policy_rejection", sa.Boolean(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"]),
    )
    op.create_index(
        "ix_fetch_attempts_source_id",
        "fetch_attempts",
        ["source_id"],
        unique=False,
    )
    op.create_index("ix_fetch_attempts_url", "fetch_attempts", ["url"], unique=False)

    op.create_table(
        "addresses",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("value", sa.String(length=255), nullable=False),
        sa.Column("normalized_value", sa.String(length=255), nullable=False),
        sa.Column("network", sa.String(length=20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("normalized_value"),
    )
    op.create_index(
        "ix_addresses_normalized_value",
        "addresses",
        ["normalized_value"],
        unique=True,
    )
    op.create_index("ix_addresses_network", "addresses", ["network"], unique=False)

    op.create_table(
        "mentions",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("page_id", sa.Integer(), nullable=False),
        sa.Column("address_id", sa.Integer(), nullable=False),
        sa.Column("evidence_text", sa.Text(), nullable=False),
        sa.Column("source_type", sa.String(length=50), nullable=False),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["address_id"], ["addresses.id"]),
        sa.ForeignKeyConstraint(["page_id"], ["pages.id"]),
        sa.UniqueConstraint(
            "page_id",
            "address_id",
            "start_offset",
            "end_offset",
            name="uq_mentions_page_address_offsets",
        ),
    )
    op.create_index("ix_mentions_page_id", "mentions", ["page_id"], unique=False)
    op.create_index("ix_mentions_address_id", "mentions", ["address_id"], unique=False)

    op.create_table(
        "labels",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("mention_id", sa.Integer(), nullable=False),
        sa.Column("label", sa.String(length=50), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("method", sa.String(length=50), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["mention_id"], ["mentions.id"]),
    )
    op.create_index("ix_labels_mention_id", "labels", ["mention_id"], unique=False)
    op.create_index("ix_labels_label", "labels", ["label"], unique=False)

    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("mention_id", sa.Integer(), nullable=False),
        sa.Column("label", sa.String(length=50), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=False),
        sa.Column("model_version", sa.String(length=50), nullable=True),
        sa.Column("explanation", sa.Text(), nullable=True),
        sa.Column("scores", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["mention_id"], ["mentions.id"]),
    )
    op.create_index(
        "ix_predictions_mention_id",
        "predictions",
        ["mention_id"],
        unique=False,
    )
    op.create_index("ix_predictions_label", "predictions", ["label"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_predictions_label", table_name="predictions")
    op.drop_index("ix_predictions_mention_id", table_name="predictions")
    op.drop_table("predictions")

    op.drop_index("ix_labels_label", table_name="labels")
    op.drop_index("ix_labels_mention_id", table_name="labels")
    op.drop_table("labels")

    op.drop_index("ix_mentions_address_id", table_name="mentions")
    op.drop_index("ix_mentions_page_id", table_name="mentions")
    op.drop_table("mentions")

    op.drop_index("ix_addresses_network", table_name="addresses")
    op.drop_index("ix_addresses_normalized_value", table_name="addresses")
    op.drop_table("addresses")

    op.drop_index("ix_fetch_attempts_url", table_name="fetch_attempts")
    op.drop_index("ix_fetch_attempts_source_id", table_name="fetch_attempts")
    op.drop_table("fetch_attempts")

    op.drop_index("ix_pages_source_id", table_name="pages")
    op.drop_table("pages")

    op.drop_index("ix_sources_domain", table_name="sources")
    op.drop_table("sources")
