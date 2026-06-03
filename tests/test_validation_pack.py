import json
from pathlib import Path

from typer.testing import CliRunner

from cli.main import app
from report.validation_pack import (
    build_validation_pack_markdown,
    build_validation_pack_payload,
    generate_validation_pack,
)

runner = CliRunner()


def test_generate_validation_pack_writes_markdown_and_json(tmp_path: Path) -> None:
    output_markdown = tmp_path / "validation_pack.md"
    output_json = tmp_path / "validation_pack.json"

    summary = generate_validation_pack(
        output_markdown_path=output_markdown,
        output_json_path=output_json,
    )

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    markdown = output_markdown.read_text(encoding="utf-8")

    assert summary["output_markdown_path"] == str(output_markdown)
    assert summary["output_json_path"] == str(output_json)
    assert summary["demo_records_total"] == 69
    assert summary["processed_records_total"] == 63
    assert summary["crawl_fixture_seed_url"] == "https://fixture.example/index.html"
    assert payload["demo_validation"]["total_records"] == 69
    assert payload["processed_validation"]["total_records"] == 63
    assert payload["crawl_fixture"]["expected"]["fetched_pages"] == 5
    assert "baseline_model" in payload["benchmark_summary"]
    assert "# Сводка проверочных наборов" in markdown
    assert "## Сценарий обхода" in markdown


def test_build_validation_pack_markdown_contains_all_major_sections() -> None:
    payload = build_validation_pack_payload()

    markdown = build_validation_pack_markdown(payload)

    assert "## Локальные проверочные наборы" in markdown
    assert "## Данные для классификатора" in markdown
    assert "## Сценарий обхода" in markdown
    assert "## Замеры" in markdown


def test_validation_pack_command_writes_artifacts(tmp_path: Path) -> None:
    output_markdown = tmp_path / "validation_pack.md"
    output_json = tmp_path / "validation_pack.json"

    result = runner.invoke(
        app,
        [
            "validation-pack",
            "--output-markdown",
            str(output_markdown),
            "--output-json",
            str(output_json),
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["output_markdown_path"] == str(output_markdown)
    assert payload["output_json_path"] == str(output_json)
    assert payload["demo_records_total"] == 69
    assert payload["processed_records_total"] == 63
    assert output_markdown.exists()
    assert output_json.exists()
