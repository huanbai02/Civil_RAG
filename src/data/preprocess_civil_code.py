"""民法典原始文档预处理入口。

本模块负责调用 DOCX 解析器，将《中华人民共和国民法典》整理为法条级结构化记录，
并写出 JSON / CSV 文件。本模块不构建向量库，也不执行检索或回答生成。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from src.config import get_settings
from src.schemas import CivilCodeArticle
from src.utils.article_parser import parse_civil_code_docx
from src.utils.io import write_csv, write_json


def preprocess_civil_code(docx_path: Path, output_json: Path, output_csv: Path) -> List[CivilCodeArticle]:
    """解析民法典 DOCX，并写出法条级 JSON / CSV 文件。

    参数：
        docx_path: 民法典 DOCX 源文件路径。
        output_json: 法条 JSON 输出路径。
        output_csv: 法条 CSV 输出路径。

    返回：
        已校验的民法典法条记录列表。
    """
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
    """创建民法典预处理命令的命令行参数。"""
    parser = argparse.ArgumentParser(description='将《中华人民共和国民法典》预处理为法条级结构化记录。')
    parser.add_argument('--docx', type=Path, default=None, help='民法典 DOCX 源文件路径。')
    parser.add_argument('--output-json', type=Path, default=None, help='法条 JSON 输出路径。')
    parser.add_argument('--output-csv', type=Path, default=None, help='法条 CSV 输出路径。')
    return parser


def main() -> None:
    """解析配置路径，执行预处理，并打印输出文件位置。"""
    args = build_arg_parser().parse_args()
    settings = get_settings()
    docx_path = args.docx or settings.resolve_path(settings.preprocess.source_docx)
    output_json = args.output_json or settings.resolve_path(settings.preprocess.output_json)
    output_csv = args.output_csv or settings.resolve_path(settings.preprocess.output_csv)

    articles = preprocess_civil_code(docx_path, output_json, output_csv)
    print(f'已解析法条数量={len(articles)}')
    if articles:
        print(f'首条={articles[0].article_number} | 末条={articles[-1].article_number}')
        print(f'JSON输出路径={output_json}')
        print(f'CSV输出路径={output_csv}')


if __name__ == '__main__':
    main()
