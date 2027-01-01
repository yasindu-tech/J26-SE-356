"""Make models/fusion/src importable by name (e.g. ``import evidence_rule``)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
