"""KSM137 PDF layout analysis and RAG chunker."""

from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parent)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
