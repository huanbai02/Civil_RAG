"""文件系统和序列化辅助函数。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, List


def ensure_parent_dir(path: Path) -> None:
    """确保目标路径的父目录存在。"""
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: Any, ensure_ascii: bool = False, indent: int = 2) -> None:
    """将数据以 UTF-8 JSON 格式写入文件，并自动创建父目录。"""
    ensure_parent_dir(path)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=ensure_ascii, indent=indent)


def read_json(path: Path) -> Any:
    """从 UTF-8 JSON 文件读取数据。"""
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def write_csv(path: Path, rows: Iterable[dict], fieldnames: List[str]) -> None:
    """将字典行写入 UTF-8 CSV 文件，并自动创建父目录。"""
    ensure_parent_dir(path)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
