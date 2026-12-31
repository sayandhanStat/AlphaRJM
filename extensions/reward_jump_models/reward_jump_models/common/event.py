"""Shared event definitions and encoding."""

import torch
import torch.nn as nn
from torch import Tensor
from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class PoolOutcome(str, Enum):
    ACCEPTED = "accepted"
    REPLACED = "replaced"
    REJECTED = "rejected"
    INVALID = "invalid"
    TERMINAL_ZERO = "terminal_zero"


POOL_OUTCOMES = tuple(PoolOutcome)

OUTCOME_TO_IDX = {o: i for i, o in enumerate(POOL_OUTCOMES)}


@dataclass(frozen=True)
class FormulaEvent:
    """Canonical event schema for terminal formula attempts."""
    eval_event: bool
    pool_outcome: PoolOutcome

    candidate_valid: bool
    candidate_finite: bool
    candidate_accepted: bool
    candidate_replaced_existing: bool

    candidate_ic: float
    candidate_redundancy: float

    old_pool_ic: float
    new_pool_ic: float
    incremental_ic: float

    pool_state_changed: bool
    removed_formula_tokens: Tuple[int, ...] = ()


class EventEncoder(nn.Module):
    """
    Encodes terminal events into event marks.
    
    ξ_n = [r_n, onehot(o_n)] ∈ R^6
    m_n = ψ_η(ξ_n) ∈ R^32
    
    Architecture:
    LayerNorm(6) → Linear(6→96) → SiLU → Linear(96→32) → Tanh
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.encoder = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, config.jump_hidden_dim),  # 96
            nn.SiLU(),
            nn.Linear(config.jump_hidden_dim, config.event_mark_dim),  # 32
            nn.Tanh(),
        )

    def forward(self, reward: Tensor, outcome: Tensor) -> Tensor:
        """
        Args:
            reward: [batch] scalar reward r_n
            outcome: [batch] outcome index 0-4
        Returns:
            [batch, event_mark_dim] event marks
        """
        batch_size = reward.shape[0]
        device = reward.device

        # One-hot outcome
        outcome_onehot = torch.zeros(batch_size, 5, device=device)
        outcome_onehot[torch.arange(batch_size, device=device), outcome] = 1.0

        # Concatenate reward + onehot
        xi = torch.cat([reward.unsqueeze(-1), outcome_onehot], dim=-1)  # [batch, 6]

        return self.encoder(xi)  # [batch, 32]


def encode_event_formula(
    event: FormulaEvent,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Tensor, Tensor]:
    """Convert FormulaEvent to (reward, outcome_idx) tensors."""
    reward = torch.tensor([event.incremental_ic], dtype=torch.float32, device=device)
    outcome = torch.tensor([OUTCOME_TO_IDX[event.pool_outcome]], dtype=torch.long, device=device)
    return reward, outcome