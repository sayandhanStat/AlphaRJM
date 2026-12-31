from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class CommonConfig:
    """Shared RJM configuration for the paper-faithful CSI300 task."""
    # Official AlphaSAGE selectable grammar: 62 actions. BEG=62, PAD=63 are input-only.
    n_actions: int = 62
    beg_id: int = 62
    pad_id: int = 63
    max_expression_length: int = 20

    token_embedding_dim: int = 32
    position_embedding_dim: int = 32
    expression_dim: int = 32
    formula_embedding_dim: int = 24
    pool_item_dim: int = 32
    pool_dim: int = 32

    latent_dim: int = 8
    event_mark_dim: int = 32
    jump_hidden_dim: int = 96
    jump_max: float = 0.02
    persistent: bool = True
    stochastic_initialization: bool = False

    # Benchmark replay/training defaults.  The external benchmark runner uses
    # contiguous sequence replay so the pure jump memory can be trained by TBPTT.
    burn_in: int = 8
    unroll_length: int = 8
    sequence_length: int = 16
    replay_capacity: int = 50000
    replay_warmup: int = 2048
    train_every: int = 4
    gradient_steps_per_update: int = 1
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 10.0
    optimizer: str = "AdamW"

    epsilon_greedy_start: float = 1.0
    epsilon_greedy_end: float = 0.05
    uncertainty_coefficient_start: float = 1.0
    uncertainty_coefficient_end: float = 0.0
    decay_horizon: int = 10000

    target_update_interval: int = 50
    beta_jump: float = 1e-4
    gamma: float = 0.99

    pool_capacity: int = 50
    forecast_horizon: int = 20
    max_backtrack_days: int = 100
    max_future_days: int = 30
    l1_alpha: float = 0.005
    reward_mode: str = "incremental_ensemble_ic"

    # Latest paper Chinese-market split.
    train_start: str = "2010-01-01"
    train_end: str = "2020-12-31"
    valid_start: str = "2021-01-01"
    valid_end: str = "2021-12-31"
    test_start: str = "2022-01-01"
    test_end: str = "2024-12-31"

    device: str = "cpu"
    seeds: Tuple[int, ...] = (0, 1, 2, 3, 4)
    num_formula_attempts: int = 10000


DEFAULT_COMMON_CONFIG = CommonConfig()
