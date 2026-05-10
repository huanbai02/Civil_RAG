"""中文法条编号和中文数字转换工具。"""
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
    """将“四百六十九”“一千二百六十”等中文数字转换为整数。"""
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
    """规范化法条编号标签，去除首尾空白和末尾标点。"""
    return raw.strip().rstrip("。．.；;、")
