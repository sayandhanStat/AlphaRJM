from __future__ import annotations
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

from . import bootstrap  # noqa
from reward_jump_models.common.config import CommonConfig
from .task import AlphaSAGECSI300Task, CSI300DataBundle
from .learner import BenchmarkAgent, Transition


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_training(
    model_name: str,
    data: CSI300DataBundle,
    seed: int,
    out_dir: Path,
    *,
    episodes: int = 10000,
    pool_capacity: int = 50,
    device: str = "cpu",
    pool_optimize_patience: int = 500,
    replay_warmup: int = 2048,
    train_every: int = 4,
    batch_size: int = 16,
    log_every: int = 100,
) -> dict:
    seed_everything(seed)
    dev = torch.device(device)
    common_kwargs = dict(
        n_actions=62, beg_id=62, pad_id=63,
        pool_capacity=pool_capacity,
        num_formula_attempts=episodes,
        device=device,
        replay_warmup=replay_warmup,
        train_every=train_every,
        batch_size=batch_size,
    )
    cfg = CommonConfig(**common_kwargs)
    task = AlphaSAGECSI300Task(
        data, pool_capacity=pool_capacity, optimize_patience=pool_optimize_patience,
        mask_dropout_prob=1.0,
    )
    agent = BenchmarkAgent(model_name, cfg, dev)

    obs = task.observation()
    entries = task.pool_entries()
    pool_version = task.pool.version
    agent.initialize_stream(obs, pool_version, entries)

    accepted = replaced = rejected = invalid = 0
    start = time.perf_counter()
    last_log_episode = -1

    while task.formula_episode_count < episodes:
        progress = task.formula_episode_count / max(episodes, 1)
        epsilon = cfg.epsilon_greedy_start + (cfg.epsilon_greedy_end - cfg.epsilon_greedy_start) * progress
        agent.set_uncertainty_progress(task.formula_episode_count, episodes)

        current_obs = obs
        current_entries = entries
        current_pool_version = pool_version
        h_before = agent.H.detach().cpu().clone()

        action = agent.select_action(current_obs, current_pool_version, current_entries, epsilon)
        result = task.step(action)

        if result.done:
            assert result.event is not None
            event = result.event
            if event.outcome.value == "accepted":
                accepted += 1
            elif event.outcome.value == "replaced":
                replaced += 1
            elif event.outcome.value == "rejected":
                rejected += 1
            else:
                invalid += 1

            # Memory jumps exactly once at the terminal evaluation event and persists.
            agent.update_actor_memory(
                current_obs, current_pool_version,
                result.reward, event.outcome_idx, event.eval_event,
            )

            # The training pool may have changed during terminal evaluation.
            pool_version = task.pool.version
            entries = task.pool_entries()
            agent.pool_store.put(pool_version, entries)

            # New formula episode, but NOT a new memory stream.
            task.reset_formula()
            next_obs = task.observation()
        else:
            event = None
            next_obs = task.observation()
            pool_version = current_pool_version
            entries = current_entries

        transition = Transition(
            obs_tokens=current_obs["tokens"].clone(),
            obs_length=int(current_obs["length"]),
            valid_mask=current_obs["valid_mask"].clone(),
            pool_version=int(current_pool_version),
            action=int(action),
            reward=float(result.reward),
            next_obs_tokens=next_obs["tokens"].clone(),
            next_obs_length=int(next_obs["length"]),
            next_valid_mask=next_obs["valid_mask"].clone(),
            next_pool_version=int(pool_version),
            episode_done=bool(result.done),
            eval_event=bool(event.eval_event if event else False),
            outcome_idx=int(event.outcome_idx if event else 0),
            h_before=h_before,
        )
        agent.store_transition(transition, current_entries, entries)
        obs = next_obs

        if task.primitive_action_count % cfg.train_every == 0:
            for _ in range(cfg.gradient_steps_per_update):
                agent.train_step()

        if result.done and (
            task.formula_episode_count % log_every == 0
            and task.formula_episode_count != last_log_episode
        ):
            last_log_episode = task.formula_episode_count
            elapsed = time.perf_counter() - start
            pool_ic = task.pool._ensemble_ic_or_zero()
            print(
                f"[{model_name} seed={seed}] episodes={task.formula_episode_count}/{episodes} "
                f"actions={task.primitive_action_count} pool={task.pool.size} pool_ic={pool_ic:.6f} "
                f"accepted={accepted} replaced={replaced} updates={agent.optimizer_updates} "
                f"elapsed={elapsed:.1f}s"
            )

    runtime = time.perf_counter() - start
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = out_dir / "formula_pool.json"
    pool_path.write_text(json.dumps(task.pool.export_dict(), indent=2))
    torch.save(agent.checkpoint(), out_dir / "checkpoint.pt")

    # Training-time report intentionally uses training data only.  Validation/test
    # are loaded later by the frozen adaptive evaluator in a separate process.
    raw = {"train": task.evaluate_raw_pool("train")}
    metrics = {
        "model": model_name,
        "seed": seed,
        "protocol": f"AlphaSAGE-controlled-{data.universe.upper()}",
        "universe": data.universe,
        "train": list(data.protocol.train),
        "validation": list(data.protocol.validation),
        "test": list(data.protocol.test),
        "target": data.protocol.target,
        "formula_episode_budget": episodes,
        "primitive_action_count": task.primitive_action_count,
        "valid_formula_count": task.valid_formula_count,
        "invalid_formula_count": task.invalid_formula_count,
        "accepted_formula_count": accepted,
        "replaced_formula_count": replaced,
        "rejected_formula_count": rejected,
        "pool_state_change_count": task.pool.version,
        "final_pool_size": task.pool.size,
        "optimizer_update_count": agent.optimizer_updates,
        "mask_dropout_prob": task.mask_dropout_prob,
        "forced_early_stop_mask_count": task.forced_early_stop_mask_count,
        "sep_action_count": task.sep_action_count,
        "maxlen_invalid_terminal_count": task.maxlen_invalid_terminal_count,
        "runtime_seconds": runtime,
        "parameter_count": int(sum(p.numel() for p in agent.params)),
        "raw_frozen_pool_metrics": raw,
        "last_training_loss": agent.last_loss,
        "config": asdict(cfg),
        "formula_pool_file": str(pool_path),
    }
    if model_name == "reward_jump_memory_sde_crps":
        sde_config = asdict(agent.scorer.config)
        metrics["active_alpharjm_configuration"] = {
            "learning_rate": float(cfg.learning_rate),
            "weight_decay": float(cfg.weight_decay),
            "critic_hidden_dim": int(sde_config["critic_hidden_dim"]),
            "return_sde_particles": int(sde_config["return_sde_particles"]),
            "return_sde_steps": int(sde_config["return_sde_steps"]),
            "crps_weight": float(sde_config["crps_weight"]),
            "mean_huber_weight": float(sde_config["mean_huber_weight"]),
            "beta_jump": float(cfg.beta_jump),
            "sigma_max": float(sde_config["sigma_max"]),
        }
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return metrics
