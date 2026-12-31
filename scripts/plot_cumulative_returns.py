#!/usr/bin/env python3
"""Plot mean cumulative-return curves from per-seed return arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DISPLAY = {
    "mlp": "MLP",
    "lightgbm": "LightGBM",
    "neural_ode": "Neural ODE",
    "neural_sde": "Neural SDE",
    "alphaqcm": "AlphaQCM",
    "alphasage": "AlphaSAGE",
    "reward_jump_memory_sde_crps": "AlphaRJM",
}


def infer_seed(path: Path) -> int:
    for parent in path.parents:
        if parent.name.startswith("seed_"):
            return int(parent.name.split("_", 1)[1])
    raise ValueError(path)


def infer_model(path: Path) -> str:
    lowered = "/".join(part.lower() for part in path.parts)
    for token, display in sorted(DISPLAY.items(), key=lambda item: -len(item[0])):
        if token in lowered:
            return display
    raise ValueError(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--title", default="CSI500")
    args = parser.parse_args()
    requested = set(args.seeds)

    arrays: dict[str, list[tuple[int, np.ndarray]]] = {}
    for filename in ("test_ret_s.npy", "ret_s.npy"):
        for path in args.input_root.expanduser().resolve().rglob(filename):
            seed = infer_seed(path)
            if seed not in requested:
                continue
            try:
                model = infer_model(path)
            except ValueError:
                continue
            values = np.asarray(np.load(path), dtype=np.float64).reshape(-1)
            if not np.isfinite(values).all():
                raise SystemExit(f"Non-finite return values in {path}")
            arrays.setdefault(model, []).append((seed, values))

    if not arrays:
        raise SystemExit("No return arrays found.")
    for model, values in arrays.items():
        found = {seed for seed, _ in values}
        if found != requested:
            raise SystemExit(f"{model}: found seeds {sorted(found)}, expected {sorted(requested)}")

    common_length = min(len(values) for runs in arrays.values() for _, values in runs)
    curves = {}
    for model, runs in arrays.items():
        per_seed = []
        for _, returns in sorted(runs):
            cumulative = np.cumprod(1.0 + returns[:common_length])
            per_seed.append(np.concatenate(([1.0], cumulative)))
        curves[model] = np.stack(per_seed).mean(axis=0)

    output = args.output_prefix.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"TradingDay": np.arange(common_length + 1), **curves})
    frame.to_csv(output.with_suffix(".csv"), index=False)

    fig, axis = plt.subplots(figsize=(10.2, 5.5))
    for model, curve in curves.items():
        axis.plot(
            frame.TradingDay,
            curve,
            label="AlphaRJM (ours)" if model == "AlphaRJM" else model,
            linewidth=2.8 if model == "AlphaRJM" else 1.8,
        )
    axis.axhline(1.0, linestyle="--", linewidth=0.8, alpha=0.55)
    axis.set_xlabel("Trading Day")
    axis.set_ylabel("Cumulative Return")
    axis.set_title(args.title)
    axis.grid(True, linestyle=":", linewidth=0.6, alpha=0.35)
    axis.legend(ncol=2, fontsize=8.5)
    axis.margins(x=0)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
