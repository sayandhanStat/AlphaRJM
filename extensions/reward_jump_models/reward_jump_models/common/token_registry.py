"""Token registry matching the official AlphaSAGE/AlphaGen selectable grammar.

The official environment has a non-selectable BEG state token.  The custom
agents expose only the 62 selectable actions (operators/features/windows/
constants/SEP).  BEG and PAD are input-only IDs.
"""
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Tuple


class TokenKind(IntEnum):
    OPERATOR = 0
    FEATURE = 1
    DELTA_TIME = 2
    CONSTANT = 3
    SPECIAL = 4


@dataclass(frozen=True)
class ActionToken:
    action_id: int
    kind: TokenKind
    name: str
    value: float | None = None


class TokenRegistry:
    """Canonical task-facing registry for the paper AlphaSAGE grammar."""

    OPERATORS: List[str] = [
        "Abs", "SLog1p", "Inv", "Sign", "Log", "Rank",
        "Add", "Sub", "Mul", "Div", "Pow", "Greater", "Less",
        "Ref", "TsMean", "TsSum", "TsStd", "TsIr", "TsMinMaxDiff",
        "TsMaxDiff", "TsMinDiff", "TsVar", "TsSkew", "TsKurt",
        "TsMax", "TsMin", "TsMed", "TsMad", "TsRank", "TsDelta",
        "TsDiv", "TsPctChange", "TsWMA", "TsEMA", "TsCov", "TsCorr",
    ]
    FEATURES: List[str] = ["$open", "$close", "$high", "$low", "$volume", "$vwap"]
    DELTA_TIMES: List[int] = [10, 20, 30, 40, 50]
    CONSTANTS: List[float] = [
        -30.0, -10.0, -5.0, -2.0, -1.0, -0.5, -0.01,
        0.01, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0,
    ]
    SEP_TOKEN = "SEP"
    BEG_TOKEN = "BEG"
    PAD_TOKEN = "PAD"

    def __init__(self):
        self._action_tokens: List[ActionToken] = []
        self._build()

    def _build(self):
        action_id = 0
        for op in self.OPERATORS:
            self._action_tokens.append(ActionToken(action_id, TokenKind.OPERATOR, op))
            action_id += 1
        for feat in self.FEATURES:
            self._action_tokens.append(ActionToken(action_id, TokenKind.FEATURE, feat))
            action_id += 1
        for dt in self.DELTA_TIMES:
            self._action_tokens.append(ActionToken(action_id, TokenKind.DELTA_TIME, str(dt), float(dt)))
            action_id += 1
        for const in self.CONSTANTS:
            self._action_tokens.append(ActionToken(action_id, TokenKind.CONSTANT, str(const), const))
            action_id += 1
        self._action_tokens.append(ActionToken(action_id, TokenKind.SPECIAL, self.SEP_TOKEN))
        action_id += 1

        self.n_actions = action_id                    # 62 selectable actions
        self.beg_id = self.n_actions                  # input-only BEG = 62
        self.pad_id = self.n_actions + 1              # input-only PAD = 63
        self.vocabulary_size = self.n_actions + 2     # 64 embeddings

    def token(self, action_id: int) -> ActionToken:
        if not 0 <= action_id < self.n_actions:
            raise ValueError(f"Invalid action_id: {action_id}")
        return self._action_tokens[action_id]

    @property
    def action_tokens(self) -> Tuple[ActionToken, ...]:
        return tuple(self._action_tokens)

    @property
    def sep_id(self) -> int:
        return self.n_actions - 1


DEFAULT_TOKEN_REGISTRY = TokenRegistry()
