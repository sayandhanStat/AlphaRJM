from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHASAGE_ROOT = ROOT / "third_party" / "alphasage"
ALPHASAGE_SRC = ALPHASAGE_ROOT / "src"
CUSTOM_ROOT = ROOT / "extensions" / "reward_jump_models"

for p in (str(ALPHASAGE_ROOT), str(ALPHASAGE_SRC), str(CUSTOM_ROOT), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
