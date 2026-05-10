"""Command-line wrapper for Civil Code preprocessing.

The real implementation lives in ``src.data.preprocess_civil_code``. This file
keeps the user-facing command required by the coursework brief stable.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution via ``python scripts/01_preprocess.py`` from the project
# root without requiring package installation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocess_civil_code import main


if __name__ == '__main__':
    main()
