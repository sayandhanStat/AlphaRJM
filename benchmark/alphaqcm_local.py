from __future__ import annotations

import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from . import bootstrap  # noqa: F401
from alphagen.config import MAX_EXPR_LENGTH
from alphagen.data.tree import ExpressionBuilder, OutOfDataRangeError
from alphagen.models.alpha_pool import AlphaPool

from .task import CSI300DataBundle, SIZE_ACTION, action2token


class _DiscreteSpace:
    def __init__(self, n: int):
        self.n = int(n)

    def sample(self) -> int:
        return int(np.random.randint(self.n))


class _ObservationSpace:
    def __init__(self, shape):
        self.shape = tuple(shape)


class SharedGrammarAlphaQCMEnv:
    """Official AlphaQCM learner/pool behind the shared AlphaSAGE grammar.

    The observation representation is kept identical to the released AlphaQCM
    wrapper: a length-20 uint8 vector of raw selectable action IDs padded by 0.
    Formula legality and the length-dependent forced-SEP rule are the same as
    the local AlphaSAGE/RJM controlled task.
    """

    metadata = {}

    def __init__(
        self,
        pool: AlphaPool,
        *,
        mask_dropout_prob: float = 1.0,
    ):
        self.pool = pool
        # BaseAgent expects env.env.pool because the official wrapper nests core env.
        self.env = SimpleNamespace(pool=pool)
        self.action_space = _DiscreteSpace(SIZE_ACTION)
        self.observation_space = _ObservationSpace((MAX_EXPR_LENGTH,))
        self.mask_dropout_prob = float(mask_dropout_prob)
        self.formula_episode_count = 0
        self.primitive_action_count = 0
        self.valid_formula_count = 0
        self.invalid_formula_count = 0
        self.pool_state_change_count = 0
        self.forced_early_stop_mask_count = 0
        self.sep_action_count = 0
        self.maxlen_invalid_terminal_count = 0
        self._cached_mask: np.ndarray | None = None
        self._reset_formula()

    def _reset_formula(self):
        self.builder = ExpressionBuilder()
        self.state = np.zeros(MAX_EXPR_LENGTH, dtype=np.uint8)
        self.counter = 0
        self._cached_mask = None

    def reset(self, *, seed=None, options=None):
        # Do not reseed at every formula boundary; BaseAgent/global seeds define
        # the single continuous training stream.
        self._reset_formula()
        return self.state.copy(), {}

    def _compute_action_masks(self) -> np.ndarray:
        mask = np.zeros(SIZE_ACTION, dtype=bool)
        at_max = self.counter >= MAX_EXPR_LENGTH
        for a in range(SIZE_ACTION):
            if a == SIZE_ACTION - 1:  # SEP
                mask[a] = bool(self.builder.is_valid() or at_max)
            elif not at_max:
                try:
                    mask[a] = bool(self.builder.validate(action2token(a)))
                except Exception:
                    mask[a] = False
        if not mask.any():
            mask[-1] = True

        if (not at_max) and bool(mask[-1]):
            # Match GFNEnvCore: expression length includes the initial BEG state.
            expr_length = self.counter + 1
            stop_prob = self.mask_dropout_prob * (expr_length / MAX_EXPR_LENGTH)
            if np.random.rand() < stop_prob:
                had_non_sep = bool(mask[:-1].any())
                mask[:-1] = False
                mask[-1] = True
                if had_non_sep:
                    self.forced_early_stop_mask_count += 1
        return mask

    def action_masks(self) -> np.ndarray:
        if self._cached_mask is None:
            self._cached_mask = self._compute_action_masks()
        return self._cached_mask.copy()

    @staticmethod
    def _pool_signature(pool: AlphaPool) -> tuple[str, ...]:
        return tuple(str(x) for x in pool.exprs[:pool.size])

    def step(self, action: int):
        self.primitive_action_count += 1
        action = int(action)
        mask = self.action_masks()
        if action < 0 or action >= SIZE_ACTION or not bool(mask[action]):
            raise ValueError(f"Illegal AlphaQCM action {action}")

        if action == SIZE_ACTION - 1:
            self.sep_action_count += 1
            self.formula_episode_count += 1
            self._cached_mask = None
            before = self._pool_signature(self.pool)

            if not self.builder.is_valid():
                self.invalid_formula_count += 1
                if self.counter >= MAX_EXPR_LENGTH:
                    self.maxlen_invalid_terminal_count += 1
                reward = -1.0
            else:
                try:
                    expr = self.builder.get_tree()
                    reward = float(self.pool.try_new_expr(expr))
                    self.valid_formula_count += 1
                except OutOfDataRangeError:
                    reward = 0.0
                    self.invalid_formula_count += 1

            after = self._pool_signature(self.pool)
            if after != before:
                self.pool_state_change_count += 1
            if not np.isfinite(reward):
                reward = 0.0
            return self.state.copy(), float(reward), True, False, {}

        self.builder.add_token(action2token(action))
        if self.counter < MAX_EXPR_LENGTH:
            self.state[self.counter] = np.uint8(action)
            self.counter += 1
        self._cached_mask = None
        return self.state.copy(), 0.0, False, False, {}

    def close(self):
        return None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_alphaqcm_training(
    data: CSI300DataBundle,
    seed: int,
    out_dir: Path,
    *,
    episodes: int = 10000,
    pool_capacity: int = 50,
    device: str = "cpu",
    log_every: int = 100,
) -> dict:
    """Controlled local AlphaQCM using unchanged official learner components.

    This is deliberately **not** labeled an exact AlphaQCM-paper reproduction.
    The released AlphaQCM learner, IQN/QCM exploration, prioritized replay,
    optimizer and AlphaPool reward are preserved, while the external benchmark
    supplies the shared AlphaSAGE grammar/MaxLen/forced-SEP semantics and a
    10,000 formula-episode budget.  No validation or test set is passed to the
    agent, and official periodic evaluation is disabled.
    """
    if device != "cpu":
        raise ValueError("This benchmark repository intentionally supports CPU only.")

    _seed_everything(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config_path = (
        bootstrap.ALPHASAGE_ROOT / "config" / "qcm_config" / "iqn.yaml"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    pool = AlphaPool(
        capacity=int(pool_capacity),
        stock_data=data.train,
        target=data.target,
        ic_lower_bound=None,
    )
    env = SharedGrammarAlphaQCMEnv(pool, mask_dropout_prob=1.0)

    # Preserve released IQN-QCM learner hyperparameters.  num_steps is retained
    # for PER beta scheduling even though the outer benchmark stops by formula
    # episodes.  Crucially, evaluation cannot touch 2021/2022-2024 here.
    agent_config = dict(config)
    agent_config["eval_interval"] = 10**18
    agent_config["log_interval"] = 10**18
    # Lazy import: only local AlphaQCM runs require the official DRL/TensorBoard stack.
    from fqf_iqn_qrdqn.agent import IQCMAgent

    agent = IQCMAgent(
        env=env,
        data_valid=None,
        data_test=None,
        target=data.target,
        log_dir=str(out_dir / "official_alphaqcm_logs"),
        seed=int(seed),
        std_lam=1.0,
        cuda=False,
        **agent_config,
    )

    start = time.perf_counter()
    last_log = -1
    print(
        f"[alphaqcm seed={seed}] controlled-local {data.universe.upper()} "
        f"train={data.protocol.train[0]}..{data.protocol.train[1]} "
        f"formula_episodes={episodes} pool={pool_capacity} device=cpu"
    )

    while env.formula_episode_count < int(episodes):
        agent.train_episode()
        ep = int(env.formula_episode_count)
        if ep % int(log_every) == 0 and ep != last_log:
            last_log = ep
            elapsed = time.perf_counter() - start
            pool_ic = float(pool.evaluate_ensemble()) if pool.size else 0.0
            print(
                f"[alphaqcm seed={seed}] episodes={ep}/{episodes} "
                f"actions={env.primitive_action_count} pool={pool.size} "
                f"pool_ic={pool_ic:.6f} updates={agent.learning_steps} "
                f"elapsed={elapsed:.1f}s"
            )

    runtime = time.perf_counter() - start
    pool_path = out_dir / "formula_pool.json"
    pool_path.write_text(json.dumps(pool.to_dict(), indent=2), encoding="utf-8")
    torch.save(
        {
            "online_iqn": agent.online_net.state_dict(),
            "target_iqn": agent.target_net.state_dict(),
            "online_mean": agent.online_mean_net.state_dict(),
            "target_mean": agent.target_mean_net.state_dict(),
            "iqn_optimizer": agent.optim.state_dict(),
            "mean_optimizer": agent.mean_optim.state_dict(),
            "primitive_steps": int(agent.steps),
            "learning_steps": int(agent.learning_steps),
            "formula_episodes": int(env.formula_episode_count),
        },
        out_dir / "checkpoint.pt",
    )

    trainable_params = list(agent.online_net.parameters()) + list(agent.online_mean_net.parameters())
    metrics = {
        "model": "alphaqcm",
        "display_name": "AlphaQCM (controlled local)",
        "seed": int(seed),
        "source": "controlled_local_official_alphaqcm_components",
        "exact_paper_reproduction": False,
        "protocol": f"AlphaSAGE-controlled-{data.universe.upper()}-local",
        "universe": data.universe,
        "train": list(data.protocol.train),
        "validation": list(data.protocol.validation),
        "test": list(data.protocol.test),
        "target": data.protocol.target,
        "test_access_during_training": False,
        "validation_access_during_training": False,
        "trajectory_episode_count": int(env.formula_episode_count),
        "formula_episode_budget": int(episodes),
        "primitive_action_count": int(env.primitive_action_count),
        "valid_formula_count": int(env.valid_formula_count),
        "invalid_formula_count": int(env.invalid_formula_count),
        "pool_state_change_count": int(env.pool_state_change_count),
        "optimizer_update_count": int(agent.learning_steps),
        "final_pool_size": int(pool.size),
        "train_ensemble_ic": float(pool.evaluate_ensemble()) if pool.size else 0.0,
        "runtime_seconds": float(runtime),
        "parameter_count": int(sum(p.numel() for p in trainable_params if p.requires_grad)),
        "mask_dropout_prob": float(env.mask_dropout_prob),
        "forced_early_stop_mask_count": int(env.forced_early_stop_mask_count),
        "sep_action_count": int(env.sep_action_count),
        "maxlen_invalid_terminal_count": int(env.maxlen_invalid_terminal_count),
        "official_iqn_yaml": config,
        "formula_pool_file": str(pool_path),
        "controlled_local_deviations_from_alphaqcm_release_entrypoint": [
            "shared AlphaSAGE grammar/MaxLen/length-dependent forced-SEP environment",
            "common pool capacity supplied by benchmark (50 by default)",
            "stop after 10,000 terminal formula episodes rather than released primitive-step budget",
            "CPU execution",
            "local paper-date Qlib provider supplied externally",
            "periodic validation/test evaluation disabled; no validation/test object passed to learner",
        ],
    }
    (out_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )

    # Explicitly close TensorBoard writer owned by official BaseAgent.
    try:
        agent.writer.close()
    except Exception:
        pass
    return metrics
