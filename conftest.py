"""Expose the repository root on ``sys.path`` for the test suite.

Both the submission package (``cann_bench``) and the local tooling (``tools``)
live directly under the repository root, so tests must be able to import them
without setting ``PYTHONPATH`` manually.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
