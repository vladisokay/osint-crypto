from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_required_project_files_exist() -> None:
    required_paths = [
        ROOT / "README.md",
        ROOT / "Makefile",
        ROOT / "pyproject.toml",
        ROOT / ".env.example",
        ROOT / "docs" / "architecture.md",
        ROOT / "docs" / "data_policy.md",
        ROOT / "docs" / "metrics.md",
        ROOT / "report" / "devlog.md",
        ROOT / "report" / "thesis_outline.md",
    ]
    assert all(path.exists() for path in required_paths)


def test_required_directories_exist() -> None:
    required_dirs = [
        "crawler",
        "extractors",
        "contexts",
        "classifier",
        "labeling",
        "storage",
        "api",
        "cli",
        "datasets",
        "artifacts",
        "notebooks",
        "report",
        "docs",
        "infra",
        "tests",
    ]
    assert all((ROOT / directory).is_dir() for directory in required_dirs)

