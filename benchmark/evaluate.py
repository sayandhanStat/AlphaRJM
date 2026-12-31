from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

from .provider import get_protocol, validate_universe

ROOT = Path(__file__).resolve().parents[1]


def run_adaptive_evaluation(
    pool_json: Path,
    provider_uri: Path,
    seed: int,
    output_json: Path,
    universe: str = "csi300",
) -> dict:
    universe = validate_universe(universe)
    protocol = get_protocol(universe)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "benchmark.adaptive_combination_cpu",
        "--expressions_file", str(pool_json),
        "--provider-uri", str(provider_uri),
        "--device", "cpu",
        "--instruments", universe,
        "--train-start", protocol.train[0],
        "--train-end", protocol.train[1],
        "--validation-start", protocol.validation[0],
        "--validation-end", protocol.validation[1],
        "--test-start", protocol.test[0],
        "--test-end", protocol.test[1],
        "--label_days", str(protocol.label_days),
        "--seed", str(seed),
        "--window", "inf",
        "--n_factors", "10",
        "--chunk_size", "400",
        "--output-json", str(output_json),
    ]
    print("[adaptive-eval]", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    return json.loads(output_json.read_text())
