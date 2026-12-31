"""Core reward-jump components used by the paper AlphaRJM runtime."""

from .common.config import CommonConfig, DEFAULT_COMMON_CONFIG
from .common.token_registry import TokenRegistry, DEFAULT_TOKEN_REGISTRY, ActionToken, TokenKind
from .common.expression_encoder import ExpressionEncoder
from .common.formula_encoder import FormulaEncoder
from .common.pool_encoder import PoolEncoder, PoolTensorBatch
from .common.jump_memory import JumpMemory
from .common.event import FormulaEvent, PoolOutcome, EventEncoder

__version__ = "0.2.0"

__all__ = [
    # Config
    "CommonConfig",
    "DEFAULT_COMMON_CONFIG",
    # Registry
    "TokenRegistry",
    "DEFAULT_TOKEN_REGISTRY",
    "ActionToken",
    "TokenKind",
    # Encoders
    "ExpressionEncoder",
    "FormulaEncoder",
    "PoolEncoder",
    "PoolTensorBatch",
    # Jump memory
    "JumpMemory",
    # Events
    "FormulaEvent",
    "PoolOutcome",
    "EventEncoder",
]
