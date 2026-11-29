"""Ensure repository root is on sys.path during pytest collection."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Configured by Nimish Jain (S24CSEU1751, nimishhh25)
