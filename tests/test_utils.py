"""Smoke tests for Chinese numeral conversion and article parsing."""
from src.utils.chinese_number import chinese_numeral_to_int


def test_chinese_numeral_to_int_handles_common_civil_code_forms():
    """The parser must convert the article numbers used in the Civil Code."""
    assert chinese_numeral_to_int('一') == 1
    assert chinese_numeral_to_int('二十') == 20
    assert chinese_numeral_to_int('四百六十九') == 469
    assert chinese_numeral_to_int('一千二百六十') == 1260
