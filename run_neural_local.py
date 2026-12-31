from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ.setdefault(key, "1")

from qlib.config import C
from benchmark.neural_ode_sde_baselines_local import run_neural_baseline


def main(model_name: str):

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--provider-uri",
        required=True,
    )

    parser.add_argument(
        "--universe",
        default="csi300",
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    C.kernels = 1

    if args.output_dir is None:
        args.output_dir = Path(
            f"results/{args.universe}_{model_name}_local"
        )

    for seed in args.seeds:

        out_dir = (
            args.output_dir
            / f"seed_{seed}"
        )

        result = run_neural_baseline(
            model_name,
            Path(args.provider_uri),
            seed,
            out_dir,
            smoke=args.smoke,
            universe=args.universe,
        )

        print(
            json.dumps(
                result,
                indent=2,
            )
        )


if __name__ == "__main__":
    raise SystemExit(
        "Use run_neural_ode_local.py or run_neural_sde_local.py"
    )
