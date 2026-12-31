"""Shared persistent pure jump memory."""

import torch
import torch.nn as nn
from torch import Tensor

from ..common.config import CommonConfig
from .event import EventEncoder


class JumpMemory(nn.Module):
    """
    Persistent pure jump memory (identical for both models).
    
    H_0 = tanh(W_0[e_0, p_0] + b_0) ∈ R^8
    
    No drift, no diffusion, no Brownian noise.
    
    z_n = [H_n, m_n] ∈ R^40
    g_n = σ(W_g z_n + b_g) ∈ (0,1)^8
    d_n = J_max * tanh(W_d z_n + b_d)
    J_n = g_n ⊙ d_n
    |J_{n,k}| ≤ J_max = 0.02
    
    H_{n+1} = H_n + 1_{eval} J_n
    """

    def __init__(self, config: CommonConfig):
        super().__init__()
        self.config = config

        self.event_encoder = EventEncoder(config)

        # Memory-event context projection: [H_n, m_n] → context
        context_dim = config.latent_dim + config.event_mark_dim  # [H_n, event mark] = 40
        self.context_projection = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, config.jump_hidden_dim),  # 96
            nn.SiLU(),
            nn.Linear(config.jump_hidden_dim, config.jump_hidden_dim),
            nn.SiLU(),
        )

        # Gate: σ(W_g z_n + b_g)
        self.gate = nn.Sequential(
            nn.Linear(config.jump_hidden_dim, config.latent_dim),
            nn.Sigmoid(),
        )

        # Direction: J_max * tanh(W_d z_n + b_d)
        self.direction = nn.Sequential(
            nn.Linear(config.jump_hidden_dim, config.latent_dim),
            nn.Tanh(),
        )

        # Initial memory from first state
        self.initial_projection = nn.Sequential(
            nn.Linear(config.expression_dim + config.pool_dim, config.latent_dim),
            nn.Tanh(),
        )

        self.register_buffer("jump_max", torch.tensor(config.jump_max))

    def initial_memory(self, e_0: Tensor, p_0: Tensor) -> Tensor:
        """Initialize H_0 from first expression and pool embeddings."""
        x = torch.cat([e_0, p_0], dim=-1)
        return self.initial_projection(x)

    def forward(
        self,
        H_n: Tensor,
        e_t: Tensor,
        p_n: Tensor,
        reward: Tensor,
        outcome: Tensor,
        is_eval_event: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            H_n: [batch, latent_dim] current memory
            e_t: [batch, expression_dim] current expression embedding
            p_n: [batch, pool_dim] current pool embedding
            reward: [batch] scalar reward r_n
            outcome: [batch] outcome index
            is_eval_event: [batch] bool, true for terminal formula events
        Returns:
            J_n: [batch, latent_dim] jump
            H_{n+1}: [batch, latent_dim] updated memory
            m_n: [batch, event_mark_dim] event mark
        """
        batch_size = H_n.shape[0]
        device = H_n.device

        # Event mark
        m_n = self.event_encoder(reward, outcome)  # [batch, 32]

        # Context for jump
        z_n = torch.cat([H_n, m_n], dim=-1)  # [batch, 40]
        context = self.context_projection(z_n)  # [batch, 96]

        # Gate and direction
        g_n = self.gate(context)  # [batch, 8]
        d_n = self.direction(context)  # [batch, 8]

        # Bounded jump
        J_n = g_n * d_n * self.jump_max  # [batch, 8], |J| ≤ 0.02

        # Persistent update only on eval events
        H_next = H_n + is_eval_event.unsqueeze(-1).float() * J_n

        return J_n, H_next, m_n

    def step_memory(
        self,
        H_n: Tensor,
        e_t: Tensor,
        p_n: Tensor,
        event: "FormulaEvent | None",
        is_eval_event: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Convenience method for single step with optional event."""
        device = H_n.device
        if event is not None and is_eval_event:
            from .event import encode_event_formula
            reward, outcome = encode_event_formula(event, device)
            is_eval = torch.tensor([True], device=device)
        else:
            reward = torch.zeros(1, device=device)
            outcome = torch.zeros(1, dtype=torch.long, device=device)
            is_eval = torch.tensor([False], device=device)

        J_n, H_next, m_n = self.forward(
            H_n.unsqueeze(0) if H_n.dim() == 1 else H_n,
            e_t.unsqueeze(0) if e_t.dim() == 1 else e_t,
            p_n.unsqueeze(0) if p_n.dim() == 1 else p_n,
            reward, outcome, is_eval,
        )
        return J_n.squeeze(0), H_next.squeeze(0), m_n.squeeze(0)