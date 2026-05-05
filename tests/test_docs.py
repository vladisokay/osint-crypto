from pathlib import Path

from fastapi.routing import APIRoute

import cli.main
from api.main import app as api_app


def test_readme_documents_all_make_targets() -> None:
    makefile = Path("Makefile").read_text(encoding="utf-8")
    readme = Path("README.md").read_text(encoding="utf-8")
    phony_line = next(
        line for line in makefile.splitlines() if line.startswith(".PHONY:")
    )
    targets = phony_line.removeprefix(".PHONY:").split()

    missing = [
        target
        for target in targets
        if f"`make {target}`" not in readme
    ]

    assert missing == []


def test_cli_readme_documents_all_registered_commands() -> None:
    cli_readme = Path("cli/README.md").read_text(encoding="utf-8")
    command_names = [
        command.name or command.callback.__name__.replace("_", "-")
        for command in cli.main.app.registered_commands
    ]

    missing = [
        command_name
        for command_name in command_names
        if f"`osint-label {command_name}" not in cli_readme
    ]

    assert missing == []


def test_api_readme_documents_all_product_routes() -> None:
    api_readme = Path("api/README.md").read_text(encoding="utf-8")
    product_routes = [
        route
        for route in api_app.routes
        if isinstance(route, APIRoute) and route.include_in_schema
    ]

    missing = []
    for route in product_routes:
        methods = sorted(method for method in route.methods if method not in {"HEAD", "OPTIONS"})
        for method in methods:
            documented = f"`{method} {route.path}`" in api_readme
            if not documented:
                missing.append(f"{method} {route.path}")

    assert missing == []


def test_docs_readme_links_public_documents() -> None:
    docs_readme = Path("docs/README.md").read_text(encoding="utf-8")
    public_docs = [
        "architecture.md",
        "data_policy.md",
        "metrics.md",
        "operator_guide.md",
        "source_registry_guide.md",
    ]

    missing = [
        path
        for path in public_docs
        if not Path("docs", path).exists() or path not in docs_readme
    ]

    assert missing == []


def test_report_readme_links_public_artifacts() -> None:
    report_readme = Path("report/README.md").read_text(encoding="utf-8")
    public_artifacts = [
        "main.pdf",
        "vkr_defense_from_main_pdf.pptx",
        "benchmark.py",
        "validation.py",
        "validation_pack.py",
        "open_web_validation.py",
    ]

    missing = [
        path
        for path in public_artifacts
        if not Path("report", path).exists() or path not in report_readme
    ]

    assert missing == []


def test_release_readiness_files_exist() -> None:
    required_paths = [
        "README.md",
        "Makefile",
        "pyproject.toml",
        ".env.example",
        ".gitignore",
        ".gitattributes",
        "alembic.ini",
        "alembic/env.py",
        "alembic/versions/20260425_0001_initial_schema.py",
        "alembic/versions/20260429_0002_add_discovery_runs.py",
        "infra/docker-compose.yml",
        "crawler/source_registry.example.json",
        "docs/architecture.md",
        "docs/data_policy.md",
        "docs/metrics.md",
        "docs/source_registry_guide.md",
        "docs/operator_guide.md",
        "report/README.md",
        "report/main.pdf",
        "report/vkr_defense_from_main_pdf.pptx",
        "report/benchmark.py",
        "report/validation.py",
        "report/validation_pack.py",
        "datasets/demo/sample_contexts.jsonl",
        "datasets/demo/crawl_urls.txt",
        "datasets/processed/baseline_contexts.jsonl",
        "tests/test_integration.py",
    ]

    missing = [
        path
        for path in required_paths
        if not Path(path).exists()
    ]

    assert missing == []


def test_readme_positions_demo_commands_as_synthetic_fixtures() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")

    assert "Команды для синтетических фикстур:" in readme
    assert "синтетические фикстуры" in readme
    assert "`make demo`" in readme


def test_key_docs_preserve_probabilistic_osint_warning() -> None:
    required_docs = [
        Path("README.md"),
        Path("docs/data_policy.md"),
        Path("docs/operator_guide.md"),
    ]

    missing_warning = []
    for path in required_docs:
        content = path.read_text(encoding="utf-8").lower()
        has_probabilistic = "probabilistic" in content or "вероятност" in content
        has_osint_evidence = (
            "osint evidence" in content
            or "osint labels" in content
            or "osint-свидетель" in content
            or "osint evidence" in content
        )
        has_legal_boundary = (
            "not legal" in content
            or "legal proof" in content
            or "legal conclusion" in content
            or "legal conclusions" in content
            or "legal facts" in content
            or "юридичес" in content
        )
        if not (has_probabilistic and has_osint_evidence and has_legal_boundary):
            missing_warning.append(str(path))

    assert missing_warning == []


def test_product_docs_preserve_operator_workflow_commands() -> None:
    required_docs = [
        Path("README.md"),
        Path("docs/operator_guide.md"),
    ]
    required_commands = [
        "ingest",
        "storage-summary",
        "storage-breakdown",
        "report-smoke",
    ]

    missing_commands = []
    for path in required_docs:
        content = path.read_text(encoding="utf-8")
        for command in required_commands:
            if command not in content:
                missing_commands.append(f"{path}: {command}")

    assert missing_commands == []
