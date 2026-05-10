"""民法典 FAISS 向量库构建命令行入口。

核心实现位于 ``src.retrieval.build_vectorstore``。本文件只保留稳定的用户命令入口，
便于 README 和演示文档使用同一条构建命令。
"""
from __future__ import annotations

import sys
from pathlib import Path

# 支持在项目根目录直接运行 `python scripts/02_build_vectorstore.py`，无需先安装为 Python 包。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.build_vectorstore import main


if __name__ == '__main__':
    main()
