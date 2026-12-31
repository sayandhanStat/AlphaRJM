#!/usr/bin/env python3
"""Verify the calendar, universe memberships, and optional Qlib feature tree."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "EXPECTED_SOURCE_SNAPSHOT.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nonempty_lines(path: Path) -> int:
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def feature_tree_sha256(features_root: Path) -> tuple[int, str]:
    files = sorted(
        (path for path in features_root.rglob("*.day.bin") if path.is_file()),
        key=lambda path: path.relative_to(features_root).as_posix(),
    )
    digest = hashlib.sha256()
    digest.update(b"qlib-feature-tree-v1\0")
    for path in files:
        relative = path.relative_to(features_root).as_posix().encode("utf-8")
        size = path.stat().st_size
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(size.to_bytes(8, "big"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return len(files), digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider-uri", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    provider = args.provider_uri.expanduser().resolve()
    expected = json.loads(SNAPSHOT.read_text())

    calendar = provider / "calendars" / "day.txt"
    actual = {
        "calendar": {
            "lines": nonempty_lines(calendar),
            "sha256": sha256(calendar),
        },
        "instruments": {},
    }
    failures = []
    for key in ("lines", "sha256"):
        if actual["calendar"][key] != expected["calendar"][key]:
            failures.append(f"calendar {key}")

    for universe, target in expected["instruments"].items():
        path = provider / "instruments" / f"{universe}.txt"
        found = {"lines": nonempty_lines(path), "sha256": sha256(path)}
        actual["instruments"][universe] = found
        for key in ("lines", "sha256"):
            if found[key] != target[key]:
                failures.append(f"{universe} {key}")

    if args.full:
        count, digest = feature_tree_sha256(provider / "features")
        actual["feature_tree"] = {"files": count, "sha256": digest}
        if actual["feature_tree"] != {
            "files": expected["feature_tree"]["files"],
            "sha256": expected["feature_tree"]["sha256"],
        }:
            failures.append("feature tree")

    print(json.dumps(actual, indent=2))
    if failures:
        raise SystemExit("Provider mismatch: " + ", ".join(failures))
    print("Provider matches the recorded paper snapshot.")


if __name__ == "__main__":
    main()
