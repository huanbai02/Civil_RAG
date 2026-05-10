"""Load processed article data."""
from __future__ import annotations

from pathlib import Path
from typing import List

from src.schemas import CivilCodeArticle
from src.utils.io import read_json


def load_articles(path: Path) -> List[CivilCodeArticle]:
    records = read_json(path)
    return [CivilCodeArticle.model_validate(item) for item in records]
