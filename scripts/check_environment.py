#!/usr/bin/env python3
"""Validate the exact reference environment and optionally fingerprint data."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark import bootstrap  # noqa: E402,F401
from benchmark.provider import (  # noqa: E402
    SUPPORTED_UNIVERSES,
    fingerprint_provider,
    resolve_provider,
)


EXPECTED_DISTRIBUTIONS = {
    "torch": "2.13.0",
    "numpy": "2.5.1",
    "pandas": "2.3.3",
    "matplotlib": "3.11.1",
    "scipy": "1.18.0",
    "pyqlib": "0.9.8.dev32",
    "tqdm": "4.70.0",
    "pytest": "9.1.1",
    "PyYAML": "6.0.3",
    "gymnasium": "1.3.0",
    "torchgfn": "1.2.1",
    "torch-geometric": "2.8.0.post1",
    "torchtyping": "0.1.5",
    "tensorboard": "2.21.0",
    "scikit-learn": "1.9.0",
    "lightgbm": "4.7.0",
}

IMPORT_NAMES = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "scipy": "scipy",
    "pyqlib": "qlib",
    "tqdm": "tqdm",
    "pytest": "pytest",
    "PyYAML": "yaml",
    "gymnasium": "gymnasium",
    "torchgfn": "gfn",
    "torch-geometric": "torch_geometric",
    "torchtyping": "torchtyping",
    "tensorboard": "tensorboard",
    "scikit-learn": "sklearn",
    "lightgbm": "lightgbm",
}


def verify_packages() -> None:
    mismatches = []
    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info[:3] != (3, 12, 13):
        mismatches.append(
            f"Python: found {sys.version.split()[0]}, expected 3.12.13"
        )

    for distribution, expected in EXPECTED_DISTRIBUTIONS.items():
        try:
            found = metadata.version(distribution)
        except Exception as error:
            mismatches.append(f"{distribution}: metadata lookup failed: {error}")
            continue
        print(f"{distribution}: {found}")
        if found != expected:
            mismatches.append(
                f"{distribution}: found {found}, expected {expected}"
            )
            continue

        imported = subprocess.run(
            [sys.executable, "-I", "-c", f"import {IMPORT_NAMES[distribution]}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if imported.returncode != 0:
            message = imported.stderr.strip() or imported.stdout.strip()
            mismatches.append(f"{distribution}: isolated import failed: {message}")

    if mismatches:
        details = "\n  ".join(mismatches)
        raise SystemExit(f"Environment mismatch:\n  {details}")


def verify_action_contract() -> None:
    from benchmark.task import SIZE_ACTION
    from reward_jump_models.common.token_registry import DEFAULT_TOKEN_REGISTRY

    print("AlphaSAGE selectable actions:", SIZE_ACTION)
    print("AlphaRJM selectable actions:", DEFAULT_TOKEN_REGISTRY.n_actions)
    if SIZE_ACTION != DEFAULT_TOKEN_REGISTRY.n_actions or SIZE_ACTION != 62:
        raise SystemExit("Expression action-space mismatch")


def verify_macos_openmp() -> None:
    if sys.platform != "darwin":
        print("macOS OpenMP check: SKIPPED (non-macOS platform)")
        return
    from benchmark.runtime_safety import torch_openmp_library_dir

    library = torch_openmp_library_dir() / "libomp.dylib"
    print("macOS PyTorch OpenMP runtime:", library)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider-uri")
    parser.add_argument(
        "--universe",
        choices=SUPPORTED_UNIVERSES,
        default="csi300",
    )
    args = parser.parse_args()

    verify_packages()
    verify_action_contract()
    verify_macos_openmp()

    if args.provider_uri is None:
        print("Provider check: SKIPPED (pass --provider-uri to enable)")
    else:
        provider = resolve_provider(args.provider_uri, args.universe)
        print("Provider:", provider)
        print("Fingerprint:")
        print(json.dumps(fingerprint_provider(provider, args.universe), indent=2))

    print("Environment check: OK")


if __name__ == "__main__":
    main()
