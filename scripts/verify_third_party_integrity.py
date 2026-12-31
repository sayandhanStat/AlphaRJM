#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "third_party" / "alphasage"
MANIFEST = ROOT / "manifests" / "alphasage_runtime_sha256.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
actual = {
    str(path.relative_to(BASE)): sha256(path)
    for path in sorted(BASE.rglob("*"))
    if path.is_file()
    and path.name != ".DS_Store"
    and path.suffix != ".pyc"
    and "__pycache__" not in path.parts
}
missing = sorted(set(expected) - set(actual))
extra = sorted(set(actual) - set(expected))
mismatch = sorted(
    path for path in set(expected) & set(actual) if expected[path] != actual[path]
)
matches = not (missing or extra or mismatch)
print(
    json.dumps(
        {
            "missing": missing,
            "extra": extra,
            "hash_mismatches": mismatch,
            "curated_runtime_matches_manifest": matches,
        },
        indent=2,
    )
)
if not matches:
    raise SystemExit(1)
