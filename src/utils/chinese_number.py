"""Utilities for converting Chinese legal article numerals to integers."""
from __future__ import annotations

from typing import Optional


CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

UNIT_MAP = {
    "十": 10,
    "百": 100,
    "千": 1000,
    "万": 10000,
    "亿": 100000000,
}


def chinese_numeral_to_int(text: str) -> Optional[int]:
    """Convert Chinese numerals such as '四百六十九' or '一千二百六十' to int."""
    if not text:
        return None
    text = text.strip()
    if text.isdigit():
        return int(text)

    total = 0
    section = 0
    number = 0
    has_value = False

    for char in text:
        if char in CHINESE_DIGITS:
            number = CHINESE_DIGITS[char]
            has_value = True
        elif char in UNIT_MAP:
            unit = UNIT_MAP[char]
            has_value = True
            if unit in (10000, 100000000):
                section = (section + number) * unit
                total += section
                section = 0
                number = 0
            else:
                if number == 0:
                    number = 1
                section += number * unit
                number = 0
        else:
            continue
    return total + section + number if has_value else None


def normalize_article_number(raw: str) -> str:
    """Normalize an article label to its compact form without trailing punctuation."""
    return raw.strip().rstrip("。．.；;、")
