"""民法典预处理命令行入口。

核心实现位于 ``src.data.preprocess_civil_code``。本文件只保留稳定的用户命令入口，
便于 README、测试和 demo 文档统一引用。
"""
from __future__ import annotations

import sys
from pathlib import Path

# 支持在项目根目录直接运行 `python scripts/01_preprocess.py`，无需先安装为 Python 包。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess_civil_code import main


if __name__ == '__main__':
    main()
