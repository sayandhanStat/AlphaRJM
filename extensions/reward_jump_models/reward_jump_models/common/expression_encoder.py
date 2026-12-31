"""Shared partial-expression encoder (GRU-based)."""

import torch
import torch.nn as nn
from torch import Tensor

from ..common.config import CommonConfig
from ..common.token_registry import TokenRegistry, DEFAULT_TOKEN_REGISTRY


class ExpressionEncoder(nn.Module):
    """
    Encodes partial formula token sequences into fixed-dimension embeddings.
    
    Architecture:
    - TokenEmbedding(vocab+PAD, 32, padding_idx=PAD_ID)
    - PositionEmbedding(max_expression_length, 32)
    - GRU
    - Final valid hidden state → expression embedding e_t ∈ R^32
    """

    def __init__(
        self,
        config: CommonConfig,
        registry: TokenRegistry = DEFAULT_TOKEN_REGISTRY,
    ):
        super().__init__()
        self.config = config
        self.registry = registry

        vocab_size = registry.vocabulary_size
        pad_id = registry.pad_id
        max_len = config.max_expression_length

        self.token_embedding = nn.Embedding(
            vocab_size, config.token_embedding_dim, padding_idx=pad_id
        )
        self.position_embedding = nn.Embedding(
            max_len, config.position_embedding_dim
        )

        self.gru = nn.GRU(
            input_size=config.expression_dim,
            hidden_size=config.expression_dim,
            batch_first=True,
        )

        # Projection to expression_dim if needed
        if config.token_embedding_dim + config.position_embedding_dim != config.expression_dim:
            self.input_projection = nn.Linear(
                config.token_embedding_dim + config.position_embedding_dim,
                config.expression_dim,
            )
        else:
            self.input_projection = nn.Identity()

    def forward(self, token_ids: Tensor, lengths: Tensor) -> Tensor:
        """
        Args:
            token_ids: [batch, seq_len] token indices
            lengths: [batch] valid lengths (number of non-pad tokens)
        Returns:
            [batch, expression_dim] final valid hidden states
        """
        batch_size, seq_len = token_ids.shape

        # Token + position embeddings
        token_emb = self.token_embedding(token_ids)  # [batch, seq, 32]
        pos_ids = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embedding(pos_ids)  # [batch, seq, 32]

        x = torch.cat([token_emb, pos_emb], dim=-1)  # [batch, seq, 64]
        x = self.input_projection(x)  # [batch, seq, 32]

        # Pack for GRU
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.gru(packed)

        return h_n.squeeze(0)  # [batch, expression_dim]

    def encode_single(self, token_ids: Tensor) -> Tensor:
        """Encode a single formula (no batch dim)."""
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
            lengths = torch.tensor([token_ids.size(1)], device=token_ids.device)
            return self.forward(token_ids, lengths).squeeze(0)
        return self.forward(token_ids, torch.full((token_ids.size(0),), token_ids.size(1), device=token_ids.device))