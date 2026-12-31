"""Shared formula encoder for pool entries."""

import torch
import torch.nn as nn
from torch import Tensor

from ..common.config import CommonConfig
from .expression_encoder import ExpressionEncoder


class FormulaEncoder(nn.Module):
    """
    Encodes completed formulas in the alpha pool.
    
    Uses the same token encoder family as ExpressionEncoder.
    Formula F_j → f_j ∈ R^24
    """

    def __init__(
        self,
        config: CommonConfig,
        shared_encoder: ExpressionEncoder | None = None,
    ):
        super().__init__()
        self.config = config

        if shared_encoder is not None:
            # Reuse the expression encoder's embeddings and GRU
            self.token_embedding = shared_encoder.token_embedding
            self.position_embedding = shared_encoder.position_embedding
            self.gru = shared_encoder.gru
            self.input_projection = shared_encoder.input_projection
        else:
            # Independent encoder (should not happen in unified setup)
            from ..common.token_registry import DEFAULT_TOKEN_REGISTRY
            self.token_embedding = nn.Embedding(
                DEFAULT_TOKEN_REGISTRY.vocabulary_size,
                config.token_embedding_dim,
                padding_idx=DEFAULT_TOKEN_REGISTRY.pad_id,
            )
            self.position_embedding = nn.Embedding(
                config.max_expression_length, config.position_embedding_dim
            )
            self.gru = nn.GRU(
                input_size=config.token_embedding_dim + config.position_embedding_dim,
                hidden_size=config.expression_dim,
                batch_first=True,
            )
            self.input_projection = nn.Identity()

        # Project to formula_embedding_dim
        self.output_projection = nn.Linear(config.expression_dim, config.formula_embedding_dim)

    def forward(self, token_ids: Tensor, lengths: Tensor) -> Tensor:
        """
        Args:
            token_ids: [batch, seq_len] token indices
            lengths: [batch] valid lengths
        Returns:
            [batch, formula_embedding_dim] formula embeddings
        """
        batch_size, seq_len = token_ids.shape

        token_emb = self.token_embedding(token_ids)
        pos_ids = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embedding(pos_ids)

        x = torch.cat([token_emb, pos_emb], dim=-1)
        x = self.input_projection(x)

        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.gru(packed)

        h = h_n.squeeze(0)  # [batch, expression_dim]
        return self.output_projection(h)  # [batch, formula_embedding_dim]