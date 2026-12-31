#!/usr/bin/env python3
"""H=42 launcher for the methods reported in the paper."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import runpy
import sys


SCRIPTS = {
    "mlp": "run_mlp_local.py",
    "lightgbm": "run_lightgbm_local.py",
    "neural_ode": "run_neural_ode_local.py",
    "neural_sde": "run_neural_sde_local.py",
    "alphaqcm": "run_alphaqcm_local.py",
    "alphasage": "run_alphasage_local.py",
}
MODELS = (*SCRIPTS, "alpharjm")
SINGLE_WORKER_QLIB_MODELS = frozenset({"mlp", "lightgbm"})
LONG_HORIZON_UNIVERSES = frozenset({"csi300", "csi500"})


def _extract_option(args: list[str], option: str) -> str | None:
    prefix = f"{option}="
    for index, value in enumerate(args):
        if value.startswith(prefix):
            return value[len(prefix) :]
        if value == option:
            if index + 1 >= len(args):
                raise SystemExit(f"{option} requires a value")
            return args[index + 1]
    return None


def _extract_universe(args: list[str]) -> str:
    return (_extract_option(args, "--universe") or "csi300").lower()


def qlib_data_loader_workers(model: str) -> int | None:
    """Return the process-local Qlib worker count for tabular baselines."""

    return 1 if model in SINGLE_WORKER_QLIB_MODELS else None


def initialize_qlib_data_loader(
    model: str,
    remaining: list[str],
    universe: str,
) -> int | None:
    """Initialize Qlib with the original macOS-safe tabular setting.

    The original long-horizon launcher used one Qlib/joblib data-loader worker
    for MLP and LightGBM. The worker count is passed into ``qlib.init`` so this
    Qlib version cannot reset it to the machine-wide default during startup.
    """

    workers = qlib_data_loader_workers(model)
    if workers is None:
        return None

    from benchmark import bootstrap  # noqa: F401
    from benchmark import provider as provider_config

    explicit_provider = _extract_option(remaining, "--provider-uri")
    provider_uri = provider_config.resolve_provider(explicit_provider, universe)
    metadata = provider_config.initialize_qlib(
        provider_uri,
        universe,
        kernels=workers,
    )
    active_workers = int(metadata["qlib_kernels"])
    if active_workers != workers:
        raise RuntimeError(
            "Qlib data-loader worker verification failed: "
            f"requested={workers}, active={active_workers}"
        )
    return active_workers


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Install the H=42 protocol in this process and forward remaining "
            "options to the selected paper-model launcher."
        )
    )
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--horizon", type=int, choices=[42], required=True)
    custom, remaining = parser.parse_known_args()
    universe = _extract_universe(remaining)
    if universe not in LONG_HORIZON_UNIVERSES:
        choices = ", ".join(sorted(LONG_HORIZON_UNIVERSES))
        raise SystemExit(
            f"Unsupported long-horizon universe {universe!r}; choose from: {choices}"
        )

    lightgbm_openmp_dir = None
    if custom.model == "lightgbm":
        from benchmark.runtime_safety import ensure_macos_lightgbm_openmp_runtime

        lightgbm_openmp_dir = ensure_macos_lightgbm_openmp_runtime()

    from benchmark.provider import set_runtime_horizon

    protocol = set_runtime_horizon(universe, custom.horizon)
    print("Long-horizon protocol:")
    for key, value in protocol.as_dict().items():
        print(f"  {key} = {value}")
    if lightgbm_openmp_dir is not None:
        print(
            "LightGBM OpenMP runtime = "
            f"{lightgbm_openmp_dir / 'libomp.dylib'}"
        )

    qlib_workers = initialize_qlib_data_loader(custom.model, remaining, universe)
    if qlib_workers is not None:
        print(f"Qlib data-loader workers = {qlib_workers}")

    if custom.model == "alpharjm":
        if "--models" in remaining:
            raise SystemExit("run_horizon.py selects AlphaRJM; do not pass --models")
        from run_alpharjm import MODEL, apply_preset

        apply_preset("default")
        sys.argv = [sys.argv[0], *remaining, "--models", MODEL]
        import run_six_models

        run_six_models.main()
        return

    script = SCRIPTS[custom.model]
    sys.argv = [script, *remaining]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    mp.freeze_support()
    main()
