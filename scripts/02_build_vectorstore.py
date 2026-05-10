"""Command-line wrapper for building the Civil Code vector store.

The implementation lives in ``src.retrieval.build_vectorstore``. Keeping this
thin wrapper makes the final README command simple and stable.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution via ``python scripts/02_build_vectorstore.py`` from the
# project root without installing the project as a package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.build_vectorstore import main


if __name__ == '__main__':
    main()
