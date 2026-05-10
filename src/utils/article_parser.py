"""民法典原始文档解析辅助函数。

本模块负责从 DOCX 文件中读取段落，定位民法典正文，并按法条级别解析编号、层级和正文。
本模块不负责数据 schema 校验、向量化、检索或回答生成。
"""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from .chinese_number import chinese_numeral_to_int, normalize_article_number


NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
ARTICLE_PATTERN = re.compile(r"^(第[一二三四五六七八九十百千万零〇两0-9]+条)(.*)$")
BOOK_PATTERN = re.compile(r"^第[一二三四五六七八九十]+编")
CHAPTER_PATTERN = re.compile(r"^第[一二三四五六七八九十百千万零〇两0-9]+章")
SECTION_PATTERN = re.compile(r"^第[一二三四五六七八九十百千万零〇两0-9]+节")


@dataclass
class ParsedArticle:
    """从原始文档中解析出的单条民法典法条。"""

    article_id: str
    law_name: str
    book: Optional[str]
    chapter: Optional[str]
    section: Optional[str]
    article_number: str
    article_number_int: int
    article_text: str
    metadata: dict


def read_docx_paragraphs(path: Path) -> List[str]:
    """读取 DOCX 文档中的非空段落文本。"""
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read('word/document.xml'))
    paragraphs: List[str] = []
    for p in root.findall('.//w:p', NS):
        text = ''.join(t.text for t in p.findall('.//w:t', NS) if t.text)
        if text:
            paragraphs.append(text.strip())
    return paragraphs


def extract_civil_code_paragraphs_from_docx(path: Path) -> List[str]:
    """从 DOCX 中截取民法典正文段落。

    解析从“第一编”开始，跳过标题、目录或发布说明等正文前内容。
    """
    paragraphs = read_docx_paragraphs(path)
    start_idx = None
    for i, line in enumerate(paragraphs):
        if line.startswith('第一编'):
            start_idx = i
            break
    if start_idx is None:
        raise ValueError('未能在 DOCX 文件中定位民法典正文起点。')
    return paragraphs[start_idx:]


def parse_articles_from_paragraphs(paragraphs: Sequence[str], law_name: str = '中华人民共和国民法典') -> List[ParsedArticle]:
    """将民法典正文段落解析为法条级结构化记录。

    参数：
        paragraphs: 已截取的民法典正文段落。
        law_name: 写入每条法条记录的法律名称。

    返回：
        按原文顺序排列的法条记录。

    说明：
        解析器根据“编 / 章 / 节 / 第...条”标题维护当前层级状态。遇到新法条或新层级时，
        会先 flush 前一条法条，避免跨条合并正文。
    """
    articles: List[ParsedArticle] = []
    current_book: Optional[str] = None
    current_chapter: Optional[str] = None
    current_section: Optional[str] = None
    current_article_number: Optional[str] = None
    current_article_text: List[str] = []

    def flush_article() -> None:
        """将当前缓冲中的法条正文写入结果列表。"""
        nonlocal current_article_number, current_article_text
        if not current_article_number:
            return
        text = '\n'.join(line.strip() for line in current_article_text if line.strip()).strip()
        if not text:
            return
        article_num_norm = normalize_article_number(current_article_number)
        article_int = chinese_numeral_to_int(article_num_norm[1:-1]) or 0
        articles.append(
            ParsedArticle(
                article_id=f"article_{article_int:04d}" if article_int else f"article_{len(articles)+1:04d}",
                law_name=law_name,
                book=current_book,
                chapter=current_chapter,
                section=current_section,
                article_number=article_num_norm,
                article_number_int=article_int,
                article_text=text,
                metadata={"source": "docx"},
            )
        )
        current_article_number = None
        current_article_text = []

    for raw_line in paragraphs:
        line = raw_line.strip()
        if not line:
            continue
        if BOOK_PATTERN.match(line):
            flush_article()
            current_book = line
            current_chapter = None
            current_section = None
            continue
        if CHAPTER_PATTERN.match(line):
            flush_article()
            current_chapter = line
            current_section = None
            continue
        if SECTION_PATTERN.match(line):
            flush_article()
            current_section = line
            continue
        match = ARTICLE_PATTERN.match(line)
        if match:
            flush_article()
            current_article_number = match.group(1)
            rest = match.group(2).strip()
            current_article_text = [rest] if rest else []
            continue
        if current_article_number:
            current_article_text.append(line)

    flush_article()
    return articles


def parse_civil_code_docx(path: Path, law_name: str = '中华人民共和国民法典') -> List[ParsedArticle]:
    """解析民法典 DOCX 文件并返回法条级记录。"""
    paragraphs = extract_civil_code_paragraphs_from_docx(path)
    return parse_articles_from_paragraphs(paragraphs, law_name=law_name)
