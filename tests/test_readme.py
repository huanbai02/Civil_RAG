"""Tests for README command coverage and project boundary documentation."""
from pathlib import Path


def test_readme_contains_required_stage_commands_and_boundaries():
    """README should document core run commands and legal-scope boundaries."""
    readme = Path("README.md").read_text(encoding="utf-8")

    required_snippets = [
        "python scripts/01_preprocess.py",
        "python scripts/02_build_vectorstore.py",
        "python scripts/03_run_single_query.py",
        "python scripts/04_run_evaluation.py",
        "python app/demo.py",
        "This system only retrieves and explains Civil Code articles",
        "Development-stage external API is only used as a temporary generator",
    ]
    for snippet in required_snippets:
        assert snippet in readme
