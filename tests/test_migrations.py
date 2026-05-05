from pathlib import Path

from alembic.config import Config
from sqlalchemy import create_engine, inspect

from alembic import command


def test_alembic_upgrade_creates_expected_tables(tmp_path: Path) -> None:
    database_path = tmp_path / "alembic.sqlite3"
    config = Config("alembic.ini")
    config.set_main_option("script_location", str(Path("alembic").resolve()))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{database_path}")

    command.upgrade(config, "head")

    engine = create_engine(f"sqlite:///{database_path}")
    try:
        inspector = inspect(engine)
        table_names = set(inspector.get_table_names())
    finally:
        engine.dispose()

    assert {
        "sources",
        "pages",
        "fetch_attempts",
        "discovery_runs",
        "site_crawl_runs",
        "site_crawl_run_pages",
        "site_crawl_run_issues",
        "addresses",
        "mentions",
        "labels",
        "predictions",
    }.issubset(table_names)
