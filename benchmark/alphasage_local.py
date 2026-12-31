from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LinearLR

from . import bootstrap  # noqa: F401
from .provider import get_protocol, validate_universe


PAPER_CONFIG = {
    "instrument": "csi300",
    "train": ["2010-01-01", "2020-12-31"],
    "validation": ["2021-01-01", "2021-12-31"],
    "test": ["2022-01-01", "2024-12-31"],
    "target": "Ref(CLOSE,-20)/CLOSE-1",
    "pool_capacity": 50,
    "episodes": 10000,
    "encoder_type": "gnn",
    "entropy_coef": 0.01,
    "entropy_temperature": 1.0,
    "mask_dropout_prob": 1.0,
    "ssl_weight": 1.0,
    "nov_weight": 0.3,
    "weight_decay_type": "linear",
    "final_weight_ratio": 0.0,
    "update_freq": 64,
    "learning_rate": 1e-4,
}


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


class _OfficialLinearWeightScheduler:
    """Mathematically identical to the linear scheduler used in official train_gfn.py.

    We keep this external because the official training entrypoint hard-codes data dates/path
    and imports a logger that reads the test set during training.  The model/reward/schedule
    mathematics are unchanged.
    """

    def __init__(self, initial_ssl_weight: float, initial_nov_weight: float,
                 final_ratio: float, total_steps: int):
        self.initial_ssl_weight = float(initial_ssl_weight)
        self.initial_nov_weight = float(initial_nov_weight)
        self.ssl_param = nn.Parameter(torch.tensor(float(initial_ssl_weight)))
        self.nov_param = nn.Parameter(torch.tensor(float(initial_nov_weight)))
        self.ssl_optimizer = Adam([self.ssl_param], lr=1.0)
        self.nov_optimizer = Adam([self.nov_param], lr=1.0)
        self.ssl_scheduler = LinearLR(
            self.ssl_optimizer, start_factor=1.0, end_factor=float(final_ratio),
            total_iters=int(total_steps)
        )
        self.nov_scheduler = LinearLR(
            self.nov_optimizer, start_factor=1.0, end_factor=float(final_ratio),
            total_iters=int(total_steps)
        )

    def step(self) -> None:
        # Official train_gfn.py steps only the schedulers.  Preserve that behavior.
        self.ssl_scheduler.step()
        self.nov_scheduler.step()

    def current(self) -> tuple[float, float]:
        ssl_lr = self.ssl_scheduler.get_last_lr()[0]
        nov_lr = self.nov_scheduler.get_last_lr()[0]
        return self.initial_ssl_weight * ssl_lr, self.initial_nov_weight * nov_lr


def run_alphasage_training(
    provider_uri: str | Path,
    seed: int,
    out_dir: Path,
    *,
    episodes: int = 10000,
    pool_capacity: int = 50,
    device: str = "cpu",
    log_every: int = 500,
    universe: str = "csi300",
) -> dict:
    """Run AlphaSAGE locally with official components on the paper CSI300 train split.

    Scientific identity preserved from the official release:
      SequenceEncoder(gnn), GFNEnvCore, AlphaPoolGFN, EntropyTBGFlowNet,
      one sampled trajectory per episode, update frequency 64, entropy=0.01,
      mask dropout=1.0, SA/SSL weight=1.0 -> 0, novelty=0.3 -> 0.

    Only plumbing differs from train_gfn.py:
      * Qlib provider is injected instead of hard-coded.
      * paper CSI300 train dates 2010-2020 are used.
      * CPU device is explicit.
      * test-set logging is removed; test is touched only by the frozen final evaluator.
    """
    universe = validate_universe(universe)
    protocol = get_protocol(universe)
    if device != "cpu":
        raise ValueError("This benchmark repository intentionally supports CPU only.")

    # Import the exact official implementation classes lazily so custom-model-only
    # commands do not require torchgfn/PyG until AlphaSAGE is actually requested.
    from src.alpha_gfn.config import (
        FEATURES, OPERATORS, DELTA_TIMES, CONSTANTS, HIDDEN_DIM, LEARNING_RATE
    )
    from src.alpha_gfn.env.core import GFNEnvCore
    from src.alpha_gfn.modules import SequenceEncoder
    from src.alpha_gfn.alpha_pool import AlphaPoolGFN
    from src.alpha_gfn.gflownet import EntropyTBGFlowNet
    from src.alphagen.data.expression import Feature, Ref
    from src.alphagen_qlib.stock_data import StockData, FeatureType
    from gfn.samplers import Sampler
    from gfn.modules import DiscretePolicyEstimator
    from gfn.utils.modules import NeuralNet

    seed_everything(seed)
    dev = torch.device("cpu")
    provider_uri = str(Path(provider_uri).expanduser().resolve())
    out_dir.mkdir(parents=True, exist_ok=True)

    # Train data only.  No validation/test object is instantiated here.
    data = StockData(
        instrument=universe,
        start_time=protocol.train[0],
        end_time=protocol.train[1],
        max_backtrack_days=protocol.max_backtrack_days,
        max_future_days=protocol.max_future_days,
        qlib_path=provider_uri,
        device=dev,
    )
    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -protocol.label_days) / close - 1
    pool = AlphaPoolGFN(capacity=int(pool_capacity), stock_data=data, target=target)

    n_tokens = len(FEATURES) + len(OPERATORS) + len(DELTA_TIMES) + len(CONSTANTS)
    backbone = SequenceEncoder(n_tokens, "gnn")
    env = GFNEnvCore(
        pool=pool,
        encoder=backbone,
        device=dev,
        mask_dropout_prob=1.0,
        ssl_weight=1.0,
        nov_weight=0.3,
    )

    pf_head = NeuralNet(input_dim=HIDDEN_DIM, output_dim=env.n_actions, n_hidden_layers=0)
    pb_head = NeuralNet(input_dim=HIDDEN_DIM, output_dim=env.n_actions - 1, n_hidden_layers=0)
    pf_module = nn.Sequential(backbone, pf_head)
    pb_module = nn.Sequential(backbone, pb_head)
    pf = DiscretePolicyEstimator(pf_module, n_actions=env.n_actions, preprocessor=env.preprocessor)
    pb = DiscretePolicyEstimator(
        pb_module, n_actions=env.n_actions,
        preprocessor=env.preprocessor, is_backward=True
    )
    loss_fn = EntropyTBGFlowNet(
        pf=pf, pb=pb, entropy_coef=0.01, entropy_temperature=1.0
    )
    loss_fn.to(dev)
    sampler = Sampler(estimator=pf)

    params = (
        list(backbone.parameters()) + list(pf_head.parameters()) +
        list(pb_head.parameters()) + [loss_fn.logZ]
    )
    optimizer = Adam(params, lr=LEARNING_RATE)
    scheduler = _OfficialLinearWeightScheduler(1.0, 0.3, 0.0, int(episodes))

    minibatch_loss = 0
    losses: list[float] = []
    primitive_action_count = 0
    optimizer_updates = 0
    start = time.perf_counter()

    print(
        f"[AlphaSAGE seed={seed}] controlled {universe.upper()} "
        f"train={protocol.train[0]}..{protocol.train[1]} "
        f"episodes={episodes} pool={pool_capacity} device=cpu"
    )

    for episode in range(int(episodes)):
        current_ssl_weight, current_nov_weight = scheduler.current()
        env.ssl_weight = current_ssl_weight
        env.nov_weight = current_nov_weight

        trajectories = sampler.sample_trajectories(
            env=env, n_trajectories=1, save_estimator_outputs=True
        )
        # `when_is_done` is the trajectory length in torchgfn's Trajectories container.
        try:
            primitive_action_count += int(trajectories.when_is_done.sum().item())
        except Exception:
            pass

        loss = loss_fn.loss(env=env, trajectories=trajectories)
        if loss is not None and torch.isfinite(loss):
            minibatch_loss += loss

        # Exact update cadence from the README's paper AlphaSAGE command.
        if episode > 0 and (episode + 1) % 64 == 0 and minibatch_loss != 0:
            losses.append(float(minibatch_loss.item()))
            minibatch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            minibatch_loss = 0
            optimizer_updates += 1

        if episode > 0 and (episode + 1) % int(log_every) == 0:
            elapsed = time.perf_counter() - start
            best_single = float(np.max(pool.single_ics[:pool.size])) if pool.size else float("nan")
            print(
                f"[AlphaSAGE seed={seed}] episodes={episode+1}/{episodes} "
                f"pool={pool.size} best_single_ic={best_single:.6f} "
                f"updates={optimizer_updates} SA={current_ssl_weight:.4f} "
                f"NOV={current_nov_weight:.4f} elapsed={elapsed:.1f}s"
            )
            # Checkpointing is output-only and does not alter training.
            (out_dir / f"pool_{episode+1}.json").write_text(
                json.dumps(pool.to_dict(), indent=2), encoding="utf-8"
            )
            torch.save(
                {
                    "backbone": backbone.state_dict(),
                    "pf_head": pf_head.state_dict(),
                    "pb_head": pb_head.state_dict(),
                    "logZ": loss_fn.logZ.detach().cpu(),
                    "episode": episode + 1,
                },
                out_dir / f"checkpoint_{episode+1}.pt",
            )

        scheduler.step()

    runtime = time.perf_counter() - start
    pool_path = out_dir / "formula_pool.json"
    pool_path.write_text(json.dumps(pool.to_dict(), indent=2), encoding="utf-8")
    torch.save(
        {
            "backbone": backbone.state_dict(),
            "pf_head": pf_head.state_dict(),
            "pb_head": pb_head.state_dict(),
            "logZ": loss_fn.logZ.detach().cpu(),
            "episodes": int(episodes),
        },
        out_dir / "checkpoint.pt",
    )

    train_ensemble_ic = float(pool.evaluate_ensemble()) if pool.size else 0.0
    metrics = {
        "model": "alphasage",
        "display_name": "AlphaSAGE",
        "seed": int(seed),
        "source": "local_rerun_paper_faithful_official_components",
        "protocol": f"AlphaSAGE-controlled-{universe.upper()}",
        "universe": universe,
        "train": list(protocol.train),
        "validation": list(protocol.validation),
        "test": list(protocol.test),
        "target": protocol.target,
        "trajectory_episode_count": int(episodes),
        "primitive_action_count": int(primitive_action_count),
        "optimizer_update_count": int(optimizer_updates),
        "final_pool_size": int(pool.size),
        "train_ensemble_ic": train_ensemble_ic,
        "best_single_train_ic": (
            float(np.max(pool.single_ics[:pool.size])) if pool.size else 0.0
        ),
        "runtime_seconds": float(runtime),
        "parameter_count": int(sum(p.numel() for p in params)),
        "last_training_loss": float(losses[-1]) if losses else None,
        "formula_pool_file": str(pool_path),
        "paper_command_settings": {
            **PAPER_CONFIG,
            "instrument": universe,
            "train": list(protocol.train),
            "validation": list(protocol.validation),
            "test": list(protocol.test),
            "target": protocol.target,
            "label_days": protocol.label_days,
            "episodes": int(episodes),
            "pool_capacity": int(pool_capacity),
            "device": "cpu",
        },
        "deviations_from_official_train_gfn_entrypoint": [
            "inject local Qlib provider path",
            f"use controlled {universe.upper()} train dates 2010-01-01 through 2020-12-31",
            "force CPU device",
            "remove validation/test access during training/logging",
            "write outputs to benchmark run directory",
        ],
    }
    (out_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics
