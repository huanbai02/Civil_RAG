"""Filesystem and serialization helpers."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, List


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: Any, ensure_ascii: bool = False, indent: int = 2) -> None:
    ensure_parent_dir(path)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=ensure_ascii, indent=indent)


def read_json(path: Path) -> Any:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def write_csv(path: Path, rows: Iterable[dict], fieldnames: List[str]) -> None:
    ensure_parent_dir(path)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
