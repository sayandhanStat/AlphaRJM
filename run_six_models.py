#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from benchmark.provider import (
    fingerprint_provider,
    get_protocol,
    resolve_provider,
    write_fingerprint,
)
from benchmark.task import CSI300DataBundle
from benchmark.train import run_training
from benchmark.alphasage_local import run_alphasage_training
from benchmark.evaluate import run_adaptive_evaluation

ROOT = Path(__file__).resolve().parent
MODELS = [
    "alphasage",
    "alphaqcm",
    "reward_jump_memory_sde_crps",
]
DEFAULT_MODELS = [
    "alphasage",
    "alphaqcm",
    "reward_jump_memory_sde_crps",
]
DISPLAY = {
    "alphasage": "AlphaSAGE",
    "alphaqcm": "AlphaQCM",
    "reward_jump_memory_sde_crps": "AlphaRJM",
}
METRICS = ["ic", "icir", "ric", "ricir", "ret", "ret_mdd", "ret_sharpe"]
PAPER_LABELS = {
    "ic": "IC", "icir": "ICIR", "ric": "RIC", "ricir": "RICIR",
    "ret": "AR", "ret_mdd": "MDD", "ret_sharpe": "SR",
}


def completed_training_matches(path: Path, model: str, episodes: int, universe: str) -> bool:
    """Only resume artifacts that match this universe and full requested budget."""
    if not path.exists():
        return False
    payload = json.loads(path.read_text())
    recorded_universe = payload.get("universe")
    if universe != "csi300" and recorded_universe != universe:
        return False
    if recorded_universe is not None and recorded_universe != universe:
        return False
    budget_keys = (
        ("trajectory_episode_count", "formula_episode_budget")
        if model in {"alphasage", "alphaqcm"}
        else ("formula_episode_budget", "trajectory_episode_count")
    )
    return any(int(payload.get(key, -1)) >= int(episodes) for key in budget_keys)


def completed_adaptive_matches(path: Path, universe: str) -> bool:
    if not path.exists():
        return False
    payload = json.loads(path.read_text())
    recorded_universe = payload.get("universe")
    return (
        (recorded_universe == universe or (universe == "csi300" and recorded_universe is None))
        and isinstance(payload.get("validation"), dict)
        and isinstance(payload.get("test"), dict)
    )


def aggregate(results: list[dict], out_dir: Path, universe: str = "csi300") -> None:
    rows = []
    for result in results:
        if "adaptive" not in result:
            continue
        test = result["adaptive"]["test"]
        row = {"model": DISPLAY[result["model"]], "seed": result["seed"]}
        for metric in METRICS:
            value = float(test[metric])
            if metric == "ret_mdd":
                value = -abs(value)
            row[PAPER_LABELS[metric]] = value
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "benchmark_per_seed.csv", index=False)

    agg_rows = []
    for model in [DISPLAY[m] for m in MODELS if DISPLAY[m] in set(df.model)]:
        sub = df[df.model == model]
        row = {"Model": model, "Seeds": len(sub)}
        for col in ["IC", "ICIR", "RIC", "RICIR", "AR", "MDD", "SR"]:
            vals = sub[col].to_numpy(dtype=float)
            row[col] = float(vals.mean())
            row[col + "_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        agg_rows.append(row)
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(out_dir / "benchmark_aggregate.csv", index=False)

    pretty = []
    for _, r in agg.iterrows():
        pretty.append({
            "Model": r["Model"],
            "IC": f"{r['IC']:.4f} ± {r['IC_std']:.4f}",
            "ICIR": f"{r['ICIR']:.4f} ± {r['ICIR_std']:.4f}",
            "RIC": f"{r['RIC']:.4f} ± {r['RIC_std']:.4f}",
            "RICIR": f"{r['RICIR']:.4f} ± {r['RICIR_std']:.4f}",
            "AR": f"{100*r['AR']:.2f}% ± {100*r['AR_std']:.2f}%",
            "MDD": f"{100*r['MDD']:.2f}% ± {100*r['MDD_std']:.2f}%",
            "SR": f"{r['SR']:.4f} ± {r['SR_std']:.4f}",
        })
    pretty_df = pd.DataFrame(pretty)
    pretty_df.to_csv(out_dir / "benchmark_paper_table.csv", index=False)
    try:
        (out_dir / "benchmark_paper_table.tex").write_text(
            pretty_df.to_latex(index=False, escape=False, column_format="lrrrrrrr")
        )
    except Exception as exc:
        (out_dir / "benchmark_paper_table.tex.error.txt").write_text(str(exc))

    print(f"\n=== CONTROLLED {universe.upper()} FORMULA-MODEL BENCHMARK ===")
    print(pretty_df.to_string(index=False))
    print(f"\nSaved: {out_dir / 'benchmark_paper_table.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider-uri", default=None)
    ap.add_argument("--universe", choices=["csi300", "csi500", "csi800", "csi1000"], default="csi300")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=DEFAULT_MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--episodes", type=int, default=10000, help="Terminal formula episodes, not primitive actions.")
    ap.add_argument("--pool-capacity", type=int, default=50)

    ap.add_argument("--pool-optimize-patience", type=int, default=500)
    ap.add_argument("--replay-warmup", type=int, default=2048)
    ap.add_argument("--train-every", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--device", choices=["cpu"], default="cpu")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--skip-adaptive-eval", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.output_dir is None:
        args.output_dir = ROOT / "results" / f"{args.universe}_six_models"
    provider = resolve_provider(args.provider_uri, args.universe)
    fp = fingerprint_provider(provider, args.universe)
    print(f"Using {args.universe.upper()} provider:", provider)
    print(json.dumps(fp, indent=2))
    if fp["calendar_last"] < "2024-12-31":
        raise RuntimeError(f"Provider ends at {fp['calendar_last']}; benchmark test requires 2024-12-31")
    if not fp["paper_stockdata_coverage_ok"]:
        raise RuntimeError("Qlib provider lacks required backtrack/future sessions for paper split.")

    episodes = 20 if args.smoke else args.episodes
    replay_warmup = min(args.replay_warmup, 32) if args.smoke else args.replay_warmup
    pool_patience = min(args.pool_optimize_patience, 5) if args.smoke else args.pool_optimize_patience
    batch_size = min(args.batch_size, 2) if args.smoke else args.batch_size
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = get_protocol(args.universe)
    manifest_path = args.output_dir / "experiment_manifest.json"
    expected_manifest = {
        "universe": args.universe,
        "provider_uri": str(provider),
        "train": list(protocol.train),
        "validation": list(protocol.validation),
        "test": list(protocol.test),
        "target": protocol.target,
        "label_days": protocol.label_days,
        "data_fingerprint": fp,
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("universe") != args.universe:
            raise RuntimeError(
                f"Refusing to mix {args.universe} with existing {previous.get('universe')} artifacts in {args.output_dir}"
            )
    manifest_path.write_text(json.dumps(expected_manifest, indent=2))
    write_fingerprint(provider, args.universe, args.output_dir / "data_fingerprint.json")

    # Train split is eager; 2021 validation and 2022-2024 test remain lazy.
    data = CSI300DataBundle(provider, device="cpu", universe=args.universe)
    all_results = []

    for model in args.models:
        for seed in args.seeds:
            run_dir = args.output_dir / model / f"seed_{seed}"
            train_json = run_dir / "training_metrics.json"
            final_json = run_dir / "adaptive_metrics.json"

            if args.resume and completed_training_matches(train_json, model, episodes, args.universe):
                training = json.loads(train_json.read_text())
                print(f"[resume] training exists: {model} seed={seed}")
            elif model == "alphasage":
                training = run_alphasage_training(
                    provider, seed, run_dir,
                    episodes=episodes,
                    pool_capacity=args.pool_capacity,
                    device="cpu",
                    log_every=max(args.log_every, 500) if not args.smoke else max(1, args.log_every),
                    universe=args.universe,
                )
            elif model == "alphaqcm":
                # Lazy import keeps AlphaQCM's TensorBoard dependency isolated.
                from benchmark.alphaqcm_local import run_alphaqcm_training
                training = run_alphaqcm_training(
                    data, seed, run_dir,
                    episodes=episodes,
                    pool_capacity=args.pool_capacity,
                    device="cpu",
                    log_every=args.log_every,
                )
            else:
                training = run_training(
                    model, data, seed, run_dir,
                    episodes=episodes,
                    pool_capacity=args.pool_capacity,
                    device="cpu",
                    pool_optimize_patience=pool_patience,
                    replay_warmup=replay_warmup,
                    train_every=args.train_every,
                    batch_size=batch_size,
                    log_every=args.log_every,
                )

            if args.skip_adaptive_eval or args.smoke:
                all_results.append({"model": model, "seed": seed, "training": training})
                continue

            if args.resume and completed_adaptive_matches(final_json, args.universe):
                adaptive = json.loads(final_json.read_text())
                print(f"[resume] adaptive eval exists: {model} seed={seed}")
            else:
                adaptive = run_adaptive_evaluation(
                    run_dir / "formula_pool.json", provider, seed, final_json,
                    universe=args.universe,
                )
            all_results.append({
                "model": model, "seed": seed,
                "training": training, "adaptive": adaptive,
            })

    (args.output_dir / "all_results.json").write_text(
        json.dumps(all_results, indent=2, default=str)
    )
    if not args.skip_adaptive_eval and not args.smoke:
        aggregate(all_results, args.output_dir, args.universe)
    else:
        print("Training/smoke completed. Adaptive paper table was intentionally skipped.")


if __name__ == "__main__":
    main()
