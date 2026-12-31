"""RJM-SDE-CRPS model components."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from dataclasses import dataclass
from typing import Optional

from reward_jump_models.common.config import CommonConfig
from reward_jump_models.common.expression_encoder import ExpressionEncoder
from reward_jump_models.common.formula_encoder import FormulaEncoder
from reward_jump_models.common.pool_encoder import PoolEncoder, PoolTensorBatch
from reward_jump_models.common.jump_memory import JumpMemory
from reward_jump_models.common.event import EventEncoder, FormulaEvent, PoolOutcome


@dataclass
class SDECRPSConfig:
    """RJM-SDE-CRPS specific configuration."""
    # Action embedding
    action_embedding_dim: int = 16
    
    # SDE return critic
    critic_hidden_dim: int = 64
    return_sde_particles: int = 16
    return_sde_steps: int = 4
    sigma_min: float = 0.001
    sigma_max: float = 0.20
    kappa_epsilon: float = 0.0001
    
    # Losses
    crps_weight: float = 1.0
    mean_huber_weight: float = 0.1
    beta_jump: float = 1e-4
    
    # Action scoring
    uncertainty_coefficient_start: float = 1.0
    uncertainty_coefficient_end: float = 0.0
    
    # Device
    device: str = "cpu"


class SDEReturnCritic(nn.Module):
    """Action-conditioned scalar return SDE critic."""
    
    def __init__(self, config: SDECRPSConfig, common: CommonConfig):
        super().__init__()
        self.config = config
        self.common = common
        
        # State context dimension: e_t + p_t + H_t = 32 + 32 + 8 = 72
        # + action embedding = 88
        context_dim = common.expression_dim + common.pool_dim + common.latent_dim
        self.context_dim = context_dim + config.action_embedding_dim
        
        # Action embedding
        self.action_embedding = nn.Embedding(common.n_actions, config.action_embedding_dim)
        
        # Conditioning network
        self.conditioning_net = nn.Sequential(
            nn.Linear(self.context_dim, config.critic_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.critic_hidden_dim, config.critic_hidden_dim),
            nn.SiLU(),
        )
        
        # SDE parameter heads
        self.initial_head = nn.Linear(config.critic_hidden_dim, 1)
        self.mean_head = nn.Linear(config.critic_hidden_dim, 1)
        self.kappa_head = nn.Linear(config.critic_hidden_dim, 1)
        self.sigma_head = nn.Linear(config.critic_hidden_dim, 1)
        
        # Target network
        self.target_critic = None

    def forward(
        self,
        e_t: Tensor,
        p_t: Tensor,
        H_t: Tensor,
        action: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Args:
            e_t: [batch, expression_dim]
            p_t: [batch, pool_dim]
            H_t: [batch, latent_dim]
            action: [batch] action indices
        Returns:
            Z_0, mu, kappa, sigma, Z_K samples
        """
        batch_size = e_t.shape[0]
        device = e_t.device
        
        # Action embedding
        a_emb = self.action_embedding(action)  # [batch, 16]
        
        # Conditioning input
        v = torch.cat([e_t, p_t, H_t, a_emb], dim=-1)  # [batch, 88]
        h = self.conditioning_net(v)  # [batch, 64]
        
        # SDE parameters
        Z_0 = self.initial_head(h).squeeze(-1)  # [batch]
        mu = self.mean_head(h).squeeze(-1)      # [batch]
        kappa = F.softplus(self.kappa_head(h)).squeeze(-1) + self.config.kappa_epsilon  # [batch], >0
        sigma = self.config.sigma_min + (self.config.sigma_max - self.config.sigma_min) * \
                torch.sigmoid(self.sigma_head(h)).squeeze(-1)  # [batch], in [sigma_min, sigma_max]
        
        # Euler-Maruyama integration
        K = self.config.return_sde_steps
        M = self.config.return_sde_particles
        dt = 1.0 / K
        
        # Initialize particles
        Z = Z_0.unsqueeze(-1).expand(batch_size, M)  # [batch, M]
        
        for _ in range(K):
            eps = torch.randn(batch_size, M, device=device)
            Z = Z + kappa.unsqueeze(-1) * (mu.unsqueeze(-1) - Z) * dt + \
                sigma.unsqueeze(-1) * torch.sqrt(torch.tensor(dt, device=device)) * eps
        
        return Z_0, mu, kappa, sigma, Z

    def sample_returns(
        self,
        e_t: Tensor,
        p_t: Tensor,
        H_t: Tensor,
        action: Tensor,
        n_samples: Optional[int] = None,
    ) -> Tensor:
        """Sample return particles for given state-action."""
        _, _, _, _, Z = self.forward(e_t, p_t, H_t, action)
        return Z  # [batch, M]


class ActionScorerSDE(nn.Module):
    """Action scoring for RJM-SDE-CRPS: mean + c_n * sqrt(var)."""
    
    def __init__(self, config: SDECRPSConfig, common: CommonConfig):
        super().__init__()
        self.config = config
        self.common = common
        
        self.critic = SDEReturnCritic(config, common)
        self.target_critic = SDEReturnCritic(config, common)
        self.target_critic.load_state_dict(self.critic.state_dict())
        for p in self.target_critic.parameters():
            p.requires_grad = False
        
        # Uncertainty coefficient
        self.register_buffer("uncertainty_coeff", torch.tensor(common.uncertainty_coefficient_start))

    def forward(
        self,
        e_t: Tensor,
        p_t: Tensor,
        H_t: Tensor,
        valid_mask: Tensor,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Vectorized action scoring: sample the same SDE critic for all actions."""
        batch_size = e_t.shape[0]
        n_actions = self.common.n_actions
        device = e_t.device

        action_ids = torch.arange(n_actions, device=device).view(1, n_actions).expand(batch_size, -1)
        flat_actions = action_ids.reshape(-1)
        flat_e = e_t.unsqueeze(1).expand(-1, n_actions, -1).reshape(-1, e_t.shape[-1])
        flat_p = p_t.unsqueeze(1).expand(-1, n_actions, -1).reshape(-1, p_t.shape[-1])
        flat_h = H_t.unsqueeze(1).expand(-1, n_actions, -1).reshape(-1, H_t.shape[-1])

        Z = self.critic.sample_returns(flat_e, flat_p, flat_h, flat_actions)
        Z = Z.view(batch_size, n_actions, -1)
        mean_returns = Z.mean(dim=-1)
        variances = Z.var(dim=-1, unbiased=False)

        unc_coeff = 0.0 if deterministic else self.uncertainty_coeff
        scores = mean_returns + unc_coeff * torch.sqrt(variances + 1e-8)
        scores = scores.masked_fill(~valid_mask, -float('inf'))
        mean_returns = mean_returns.masked_fill(~valid_mask, -float('inf'))
        variances = variances.masked_fill(~valid_mask, 0.0)
        return scores, mean_returns, variances

    def update_target(self):
        self.target_critic.load_state_dict(self.critic.state_dict())

    def decay_uncertainty(self, step: int, total_steps: int):
        progress = min(step / total_steps, 1.0)
        start = self.common.uncertainty_coefficient_start
        end = self.common.uncertainty_coefficient_end
        self.uncertainty_coeff.fill_(start + (end - start) * progress)


def energy_distance_loss(X: Tensor, Y: Tensor) -> Tensor:
    """Empirical 1-D two-sample energy distance (CRPS/Cramer-style)."""
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must have shape [batch, particles]")
    xy = (X.unsqueeze(-1) - Y.unsqueeze(-2)).abs().mean(dim=(-2, -1))
    xx = (X.unsqueeze(-1) - X.unsqueeze(-2)).abs().mean(dim=(-2, -1))
    yy = (Y.unsqueeze(-1) - Y.unsqueeze(-2)).abs().mean(dim=(-2, -1))
    return (2.0 * xy - xx - yy).mean()

def mean_huber_loss(X: Tensor, Y: Tensor, delta: float = 1.0) -> Tensor:
    """Huber loss on means."""
    X_mean = X.mean(dim=-1)
    Y_mean = Y.mean(dim=-1)
    diff = X_mean - Y_mean
    return F.huber_loss(diff, torch.zeros_like(diff), delta=delta)