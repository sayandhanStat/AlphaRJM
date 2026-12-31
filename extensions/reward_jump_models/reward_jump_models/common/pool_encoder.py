"""Shared permutation-invariant pool encoder."""

import torch
import torch.nn as nn
from torch import Tensor
from dataclasses import dataclass

from ..common.config import CommonConfig
from .formula_encoder import FormulaEncoder


@dataclass(frozen=True)
class PoolTensorBatch:
    """Permutation-invariant pool representation."""
    formula_tokens: Tensor          # [batch, pool_size, max_formula_len]
    formula_lengths: Tensor         # [batch, pool_size]
    coefficients: Tensor            # [batch, pool_size]
    standalone_ic: Tensor           # [batch, pool_size]
    complexities: Tensor            # [batch, pool_size]
    redundancy: Tensor              # [batch, pool_size]
    item_mask: Tensor               # [batch, pool_size] bool


class PoolEncoder(nn.Module):
    """
    Permutation-invariant pool encoder.
    
    For each pool entry: u_j = φ_θ([f_j, w_j, IC_j, c_j, ρ_j])
    s_n = Σ u_j
    p_n = ρ_θ(s_n) ∈ R^32
    """

    def __init__(
        self,
        config: CommonConfig,
        formula_encoder: FormulaEncoder,
    ):
        super().__init__()
        self.config = config
        self.formula_encoder = formula_encoder

        # Input: formula_emb + coeff + ic + complexity + redundancy = 24 + 5 = 29
        input_dim = config.formula_embedding_dim + 5
        hidden_dim = config.pool_item_dim  # 32

        self.item_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        # Pool aggregation: sum → pool_dim
        self.pool_aggregator = nn.Sequential(
            nn.Linear(hidden_dim, config.pool_dim),
            nn.LayerNorm(config.pool_dim),
            nn.SiLU(),
        )

        # Learned empty pool embedding
        self.empty_pool_embedding = nn.Parameter(torch.zeros(config.pool_dim))

    def forward(self, pool: PoolTensorBatch) -> Tensor:
        """
        Args:
            pool: PoolTensorBatch with batch dimension
        Returns:
            [batch, pool_dim] pool embeddings
        """
        batch_size, pool_size, max_formula_len = pool.formula_tokens.shape

        # Encode each formula in the pool
        formula_tokens_flat = pool.formula_tokens.view(batch_size * pool_size, max_formula_len)
        formula_lengths_flat = pool.formula_lengths.view(batch_size * pool_size)

        # Only encode valid formulas
        valid_mask_flat = pool.item_mask.view(batch_size * pool_size)
        formula_emb_flat = torch.zeros(
            batch_size * pool_size, self.config.formula_embedding_dim,
            device=pool.formula_tokens.device
        )

        if valid_mask_flat.any():
            valid_tokens = formula_tokens_flat[valid_mask_flat]
            valid_lengths = formula_lengths_flat[valid_mask_flat]
            formula_emb_flat[valid_mask_flat] = self.formula_encoder(valid_tokens, valid_lengths)

        formula_emb = formula_emb_flat.view(batch_size, pool_size, -1)  # [batch, pool, 24]

        # Concatenate scalar features
        scalar_features = torch.stack([
            pool.coefficients,
            pool.standalone_ic,
            pool.complexities,
            pool.redundancy,
            pool.item_mask.float(),
        ], dim=-1)  # [batch, pool, 5]

        item_input = torch.cat([formula_emb, scalar_features], dim=-1)  # [batch, pool, 29]

        # Encode each item
        item_emb = self.item_encoder(item_input)  # [batch, pool, 32]

        # Mask out invalid items
        item_emb = item_emb * pool.item_mask.unsqueeze(-1)

        # Sum aggregation (permutation invariant)
        pool_sum = item_emb.sum(dim=1)  # [batch, 32]

        # Handle empty pools
        empty_mask = pool.item_mask.any(dim=1)
        pool_emb = torch.where(
            empty_mask.unsqueeze(-1),
            self.pool_aggregator(pool_sum),
            self.empty_pool_embedding.unsqueeze(0).expand(batch_size, -1)
        )

        return pool_emb