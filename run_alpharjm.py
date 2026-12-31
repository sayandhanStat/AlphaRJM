#!/usr/bin/env python3
"""Run AlphaRJM with an explicit, process-local paper preset."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys


MODEL = "reward_jump_memory_sde_crps"

DEFAULT_PRESET = {
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "critic_hidden_dim": 64,
    "return_sde_particles": 16,
    "return_sde_steps": 4,
    "crps_weight": 1.0,
    "mean_huber_weight": 0.1,
    "beta_jump": 1e-4,
    "sigma_max": 0.20,
}

# These are the values used for CSI800 H=20 and CSI1000 H=20.
HISTORICAL_EFFECTIVE_PRESET = {
    **DEFAULT_PRESET,
    "learning_rate": 0.00014420143547184033,
    "weight_decay": 2.1435095535798564e-06,
    "critic_hidden_dim": 32,
    "return_sde_particles": 32,
}

PRESETS = {
    "default": DEFAULT_PRESET,
    "historical_effective": HISTORICAL_EFFECTIVE_PRESET,
}


def automatic_preset(universe: str) -> str:
    return (
        "historical_effective"
        if universe in {"csi800", "csi1000"}
        else "default"
    )


def apply_preset(preset_name: str) -> dict:
    """Install one preset in memory without editing model source files."""

    if preset_name not in PRESETS:
        raise ValueError(f"Unknown AlphaRJM preset: {preset_name}")
    values = dict(PRESETS[preset_name])

    import benchmark.learner as learner_module
    import benchmark.train as train_module
    from reward_jump_models.common.config import CommonConfig as OriginalCommonConfig
    from reward_jump_models.sde_crps.model import SDECRPSConfig as OriginalSDEConfig

    def PaperCommonConfig(*args, **kwargs):
        kwargs["learning_rate"] = values["learning_rate"]
        kwargs["weight_decay"] = values["weight_decay"]
        kwargs["beta_jump"] = values["beta_jump"]
        return OriginalCommonConfig(*args, **kwargs)

    def PaperSDEConfig(*args, **kwargs):
        for key in (
            "critic_hidden_dim",
            "return_sde_particles",
            "return_sde_steps",
            "crps_weight",
            "mean_huber_weight",
            "sigma_max",
        ):
            kwargs[key] = values[key]
        # The active jump coefficient lives in CommonConfig. Keep this mirrored
        # metadata field consistent even though the scorer does not consume it.
        kwargs["beta_jump"] = values["beta_jump"]
        return OriginalSDEConfig(*args, **kwargs)

    train_module.CommonConfig = PaperCommonConfig
    learner_module.SDECRPSConfig = PaperSDEConfig

    # Verify the exact active objects before handing control to the benchmark.
    common = PaperCommonConfig()
    sde = PaperSDEConfig()
    active = {
        "learning_rate": common.learning_rate,
        "weight_decay": common.weight_decay,
        "critic_hidden_dim": sde.critic_hidden_dim,
        "return_sde_particles": sde.return_sde_particles,
        "return_sde_steps": sde.return_sde_steps,
        "crps_weight": sde.crps_weight,
        "mean_huber_weight": sde.mean_huber_weight,
        "beta_jump": common.beta_jump,
        "sigma_max": sde.sigma_max,
    }
    if active != values:
        raise RuntimeError(
            f"AlphaRJM preset verification failed: active={active}, expected={values}"
        )
    print("AlphaRJM preset:", preset_name)
    for key, value in active.items():
        print(f"  {key} = {value}")
    return active


def _extract_universe(args: list[str]) -> str:
    if "--universe" not in args:
        return "csi300"
    index = args.index("--universe")
    if index + 1 >= len(args):
        raise SystemExit("--universe requires a value")
    return args[index + 1].lower()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select the paper AlphaRJM preset, then forward remaining options "
            "to run_six_models.py."
        )
    )
    parser.add_argument(
        "--preset",
        choices=["auto", *PRESETS],
        default="auto",
        help="Default: CSI300/500 default; CSI800/1000 historical_effective.",
    )
    custom, remaining = parser.parse_known_args()
    universe = _extract_universe(remaining)
    preset = automatic_preset(universe) if custom.preset == "auto" else custom.preset

    if "--models" in remaining:
        raise SystemExit("run_alpharjm.py selects AlphaRJM; do not pass --models")
    sys.argv = [sys.argv[0], *remaining, "--models", MODEL]
    apply_preset(preset)

    import run_six_models

    run_six_models.main()


if __name__ == "__main__":
    mp.freeze_support()
    main()
