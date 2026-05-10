"""Preprocessing entrypoint for the Civil Code source documents."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from src.config import get_settings
from src.schemas import CivilCodeArticle
from src.utils.article_parser import parse_civil_code_docx
from src.utils.io import write_csv, write_json


def preprocess_civil_code(docx_path: Path, output_json: Path, output_csv: Path) -> List[CivilCodeArticle]:
    parsed_articles = parse_civil_code_docx(docx_path)
    articles = [CivilCodeArticle.model_validate(article.__dict__) for article in parsed_articles]
    write_json(output_json, [article.model_dump(mode='json') for article in articles])
    write_csv(
        output_csv,
        [article.model_dump(mode='json') for article in articles],
        fieldnames=['article_id', 'law_name', 'book', 'chapter', 'section', 'article_number', 'article_number_int', 'article_text', 'metadata'],
    )
    return articles


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Preprocess the PRC Civil Code into article-level records.')
    parser.add_argument('--docx', type=Path, default=None, help='Path to the Civil Code DOCX source file.')
    parser.add_argument('--output-json', type=Path, default=None, help='Path to write article JSON output.')
    parser.add_argument('--output-csv', type=Path, default=None, help='Path to write article CSV output.')
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    settings = get_settings()
    docx_path = args.docx or settings.resolve_path(settings.preprocess.source_docx)
    output_json = args.output_json or settings.resolve_path(settings.preprocess.output_json)
    output_csv = args.output_csv or settings.resolve_path(settings.preprocess.output_csv)

    articles = preprocess_civil_code(docx_path, output_json, output_csv)
    print(f'parsed_articles={len(articles)}')
    if articles:
        print(f'first_article={articles[0].article_number} | last_article={articles[-1].article_number}')
        print(f'output_json={output_json}')
        print(f'output_csv={output_csv}')


if __name__ == '__main__':
    main()
