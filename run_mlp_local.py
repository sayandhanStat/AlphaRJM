#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark import bootstrap  # noqa: F401
from benchmark import provider as provider_config


MLP_QLIB_WORKERS = 1


def initialize_mlp_qlib(provider_uri: Path, universe: str) -> int:
    """Install and verify the macOS-safe Qlib loader before MLP imports."""

    metadata = provider_config.initialize_qlib(
        provider_uri,
        universe,
        kernels=MLP_QLIB_WORKERS,
    )
    active_workers = int(metadata["qlib_kernels"])
    if active_workers != MLP_QLIB_WORKERS:
        raise RuntimeError(
            "Qlib data-loader worker verification failed for MLP: "
            f"requested={MLP_QLIB_WORKERS}, active={active_workers}"
        )
    return active_workers



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider-uri")
    parser.add_argument(
        "--universe",
        choices=["csi300", "csi500", "csi800", "csi1000"],
        default="csi300",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = Path("results") / f"{args.universe}_mlp_local"

    provider_uri = provider_config.resolve_provider(
        args.provider_uri,
        args.universe,
    )
    active_workers = initialize_mlp_qlib(provider_uri, args.universe)
    print(f"MLP Qlib data-loader workers = {active_workers}")

    # Import only after controlled Qlib initialization so StockData cannot start
    # the machine-wide default joblib worker pool first.
    from benchmark.ml_baselines_local import run_ml_baseline

    for seed in args.seeds:
        result = run_ml_baseline(
            "mlp",
            provider_uri,
            seed,
            args.output_dir / f"seed_{seed}",
            smoke=args.smoke,
            universe=args.universe,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
