#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.provider import resolve_provider, fingerprint_provider
from benchmark.alphasage_local import run_alphasage_training
from benchmark.evaluate import run_adaptive_evaluation

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(
        description="Controlled local AlphaSAGE rerun for CSI300 or CSI500 using official model components."
    )
    ap.add_argument("--provider-uri", default=None)
    ap.add_argument("--universe", choices=["csi300", "csi500", "csi800", "csi1000"], default="csi300")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=10000)
    ap.add_argument("--pool-capacity", type=int, default=50)
    ap.add_argument("--device", choices=["cpu"], default="cpu")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--skip-adaptive-eval", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.output_dir is None:
        args.output_dir = (
            ROOT / "results" / "alphasage_local" / "seed_0"
            if args.universe == "csi300"
            else ROOT / "results" / "csi500_alphasage_local" / "seed_0"
        )

    provider = resolve_provider(args.provider_uri, args.universe)
    fp = fingerprint_provider(provider, args.universe)
    print(f"Using {args.universe.upper()} provider:", provider)
    print(json.dumps(fp, indent=2))
    if fp["calendar_last"] < "2024-12-31" or not fp["paper_stockdata_coverage_ok"]:
        raise RuntimeError("Provider does not cover the paper CSI300 task including StockData margins.")

    episodes = 20 if args.smoke else args.episodes
    out_dir = args.output_dir
    # Convenient default should follow the requested seed.
    if str(out_dir).endswith("seed_0") and args.seed != 0:
        out_dir = out_dir.parent / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_json = out_dir / "training_metrics.json"
    adaptive_json = out_dir / "adaptive_metrics.json"
    if args.resume and train_json.exists():
        training = json.loads(train_json.read_text())
        print("[resume] AlphaSAGE training already complete:", train_json)
    else:
        training = run_alphasage_training(
            provider, args.seed, out_dir,
            episodes=episodes,
            pool_capacity=args.pool_capacity,
            device="cpu",
            log_every=args.log_every,
            universe=args.universe,
        )

    print(json.dumps(training, indent=2))
    if args.smoke or args.skip_adaptive_eval:
        print("AlphaSAGE training/smoke complete; adaptive evaluation skipped.")
        return

    if args.resume and adaptive_json.exists():
        adaptive = json.loads(adaptive_json.read_text())
        print("[resume] AlphaSAGE adaptive evaluation already complete:", adaptive_json)
    else:
        adaptive = run_adaptive_evaluation(
            out_dir / "formula_pool.json", provider, args.seed, adaptive_json,
            universe=args.universe,
        )
    print("\n=== LOCAL ALPHASAGE FINAL METRICS ===")
    print(json.dumps(adaptive["test"], indent=2))


if __name__ == "__main__":
    main()
