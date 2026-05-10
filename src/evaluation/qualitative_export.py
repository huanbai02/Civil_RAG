"""Qualitative case export helpers for evaluation outputs.

This module creates lightweight JSON exports that can be inspected when writing
the report. It does not run models or compute quantitative metrics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from src.utils.io import write_json


def export_qualitative_cases(prediction_records: Sequence[dict], output_path: Path, limit: int = 20) -> Path:
    """Export a small subset of prediction records for manual qualitative review.

    Args:
        prediction_records: Records produced by the evaluation runner.
        output_path: JSON output path.
        limit: Maximum number of records to include.

    Returns:
        The output path for convenience.
    """
    selected_records = list(prediction_records)[:limit]
    write_json(output_path, selected_records)
    return output_path
