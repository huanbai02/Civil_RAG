"""Parsing helpers for the Civil Code source documents."""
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
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read('word/document.xml'))
    paragraphs: List[str] = []
    for p in root.findall('.//w:p', NS):
        text = ''.join(t.text for t in p.findall('.//w:t', NS) if t.text)
        if text:
            paragraphs.append(text.strip())
    return paragraphs


def extract_civil_code_paragraphs_from_docx(path: Path) -> List[str]:
    paragraphs = read_docx_paragraphs(path)
    start_idx = None
    for i, line in enumerate(paragraphs):
        if line.startswith('第一编'):
            start_idx = i
            break
    if start_idx is None:
        raise ValueError('Could not locate the beginning of the Civil Code body in the docx file.')
    return paragraphs[start_idx:]


def parse_articles_from_paragraphs(paragraphs: Sequence[str], law_name: str = '中华人民共和国民法典') -> List[ParsedArticle]:
    articles: List[ParsedArticle] = []
    current_book: Optional[str] = None
    current_chapter: Optional[str] = None
    current_section: Optional[str] = None
    current_article_number: Optional[str] = None
    current_article_text: List[str] = []

    def flush_article() -> None:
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
    paragraphs = extract_civil_code_paragraphs_from_docx(path)
    return parse_articles_from_paragraphs(paragraphs, law_name=law_name)
