#!/usr/bin/env python3
"""Aggregate per-seed test metrics into mean and standard-deviation tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


METRICS = ("ic", "icir", "ric", "ricir")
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
    raise ValueError(f"Cannot infer seed from {path}")


def infer_model(path: Path, payload: dict) -> str:
    raw = str(payload.get("model", "")).lower()
    if raw in DISPLAY:
        return DISPLAY[raw]
    lowered = "/".join(part.lower() for part in path.parts)
    for token, display in sorted(DISPLAY.items(), key=lambda item: -len(item[0])):
        if token in lowered:
            return display
    raise ValueError(f"Cannot infer model from {path}")


def metric_payload(path: Path, payload: dict) -> dict | None:
    if path.name == "adaptive_metrics.json":
        return payload.get("test")
    if path.name == "metrics.json":
        return payload.get("test_metrics")
    return None


def load_rows(root: Path, seeds: set[int] | None) -> list[dict]:
    rows = []
    for name in ("adaptive_metrics.json", "metrics.json"):
        for path in root.rglob(name):
            payload = json.loads(path.read_text())
            metrics = metric_payload(path, payload)
            if not isinstance(metrics, dict):
                continue
            seed = infer_seed(path)
            if seeds is not None and seed not in seeds:
                continue
            row = {"Model": infer_model(path, payload), "Seed": seed, "Source": str(path)}
            for metric in METRICS:
                row[metric.upper()] = float(metrics[metric])
            rows.append(row)
    keys = [(row["Model"], row["Seed"]) for row in rows]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise SystemExit(
            "Multiple artifacts found for model/seed pairs; use a narrower --input-root: "
            + str(duplicates)
        )
    return sorted(rows, key=lambda row: (row["Model"], row["Seed"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--ddof", type=int, choices=[0, 1], default=1)
    args = parser.parse_args()

    requested = set(args.seeds) if args.seeds is not None else None
    rows = load_rows(args.input_root.expanduser().resolve(), requested)
    if not rows:
        raise SystemExit("No per-seed test metric artifacts found.")
    per_seed = pd.DataFrame(rows)

    aggregate_rows = []
    for model, group in per_seed.groupby("Model", sort=False):
        row = {"Model": model, "Seeds": " ".join(map(str, sorted(group.Seed)))}
        for metric in (name.upper() for name in METRICS):
            values = group[metric].to_numpy(dtype=float)
            row[metric] = float(values.mean())
            row[f"{metric}_std"] = (
                float(values.std(ddof=args.ddof))
                if len(values) > args.ddof
                else 0.0
            )
        aggregate_rows.append(row)
    aggregate = pd.DataFrame(aggregate_rows)

    pretty = aggregate[["Model"]].copy()
    for metric in (name.upper() for name in METRICS):
        pretty[metric] = aggregate.apply(
            lambda row: f"{row[metric]:.3f} ± {row[f'{metric}_std']:.3f}",
            axis=1,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    aggregate.to_csv(args.output_dir / "mean_std_metrics.csv", index=False)
    pretty.to_csv(args.output_dir / "paper_table.csv", index=False)
    (args.output_dir / "aggregation.json").write_text(
        json.dumps(
            {
                "input_root": str(args.input_root),
                "seeds": sorted(requested) if requested is not None else "all found",
                "ddof": args.ddof,
                "metrics": [name.upper() for name in METRICS],
            },
            indent=2,
        )
    )
    print(pretty.to_string(index=False))


if __name__ == "__main__":
    main()
