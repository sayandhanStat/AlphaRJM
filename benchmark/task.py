from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import math
import numpy as np
import torch

from . import bootstrap  # noqa: F401 -- establishes official/custom import paths
from .provider import get_protocol, validate_universe

from alphagen.config import MAX_EXPR_LENGTH, OPERATORS, FEATURES, DELTA_TIMES, CONSTANTS
from alphagen.data.expression import Feature, Ref
from alphagen.data.tree import ExpressionBuilder, OutOfDataRangeError
from alphagen.models.alpha_pool import AlphaPool
from alphagen.data.tokens import OperatorToken, FeatureToken, DeltaTimeToken, ConstantToken, SEP_TOKEN
from alphagen_qlib.stock_data import StockData, FeatureType
from reward_jump_models.common.event import PoolOutcome, OUTCOME_TO_IDX
from reward_jump_models.common.token_registry import DEFAULT_TOKEN_REGISTRY

SIZE_ACTION = len(OPERATORS) + len(FEATURES) + len(DELTA_TIMES) + len(CONSTANTS) + 1

def action2token(action: int):
    """Exact selectable action ordering used by official alphagen.rl.env.wrapper, without importing Gym."""
    if action < 0 or action >= SIZE_ACTION:
        raise ValueError(action)
    x = action
    if x < len(OPERATORS):
        return OperatorToken(OPERATORS[x])
    x -= len(OPERATORS)
    if x < len(FEATURES):
        return FeatureToken(FEATURES[x])
    x -= len(FEATURES)
    if x < len(DELTA_TIMES):
        return DeltaTimeToken(DELTA_TIMES[x])
    x -= len(DELTA_TIMES)
    if x < len(CONSTANTS):
        return ConstantToken(CONSTANTS[x])
    return SEP_TOKEN


@dataclass(frozen=True)
class PoolEntryView:
    formula_tokens: tuple[int, ...]
    coefficient: float
    standalone_ic: float
    redundancy: float


@dataclass(frozen=True)
class CandidateEvent:
    eval_event: bool
    outcome: PoolOutcome
    candidate_valid: bool
    candidate_finite: bool
    candidate_ic: float
    candidate_redundancy: float
    old_pool_ic: float
    new_pool_ic: float
    incremental_ic: float
    pool_state_changed: bool
    removed_formula_tokens: tuple[int, ...] = ()

    @property
    def outcome_idx(self) -> int:
        return OUTCOME_TO_IDX[self.outcome]


@dataclass
class StepResult:
    reward: float
    done: bool
    event: CandidateEvent | None


class CSI300DataBundle:
    """Loads the paper Chinese-market split once and reuses it across runs."""
    def __init__(self, provider_uri: str | Path, device: str = "cpu", universe: str = "csi300"):
        universe = validate_universe(universe)
        self.provider_uri = str(Path(provider_uri).expanduser().resolve())
        self.universe = universe
        self.protocol = get_protocol(universe)
        self.device = torch.device(device)
        close = Feature(FeatureType.CLOSE)
        self.target = Ref(close, -self.protocol.label_days) / close - 1
        self.train = StockData(
            instrument=self.universe,
            start_time=self.protocol.train[0], end_time=self.protocol.train[1],
            max_backtrack_days=self.protocol.max_backtrack_days,
            max_future_days=self.protocol.max_future_days,
            qlib_path=self.provider_uri, device=self.device,
        )
        # Validation/test are deliberately lazy: the mining loop never loads them.
        self._valid = None
        self._test = None

    @property
    def valid(self):
        if self._valid is None:
            self._valid = StockData(
                instrument=self.universe,
                start_time=self.protocol.validation[0], end_time=self.protocol.validation[1],
                max_backtrack_days=self.protocol.max_backtrack_days,
                max_future_days=self.protocol.max_future_days,
                qlib_path=self.provider_uri, device=self.device,
            )
        return self._valid

    @property
    def test(self):
        if self._test is None:
            self._test = StockData(
                instrument=self.universe,
                start_time=self.protocol.test[0], end_time=self.protocol.test[1],
                max_backtrack_days=self.protocol.max_backtrack_days,
                max_future_days=self.protocol.max_future_days,
                qlib_path=self.provider_uri, device=self.device,
            )
        return self._test


class RJMIncrementalPool(AlphaPool):
    """Custom-model training pool; deliberately NOT AlphaPoolGFN.

    It reuses the official base AlphaPool combination machinery and returns the
    incremental training-ensemble IC as the RJM reward.  Both RJM critics use
    this exact same pool, making the third-model comparison controlled.
    """
    def __init__(self, capacity, stock_data, target, optimize_patience: int = 500):
        super().__init__(capacity=capacity, stock_data=stock_data, target=target)
        self.token_seqs: list[tuple[int, ...]] = [() for _ in range(capacity + 1)]
        self.optimize_patience = int(optimize_patience)
        self.version = 0
        self._pending_tokens: tuple[int, ...] = ()

    def _add_factor(self, expr, value, ic_ret, ic_mut):
        n = self.size
        super()._add_factor(expr, value, ic_ret, ic_mut)
        self.token_seqs[n] = self._pending_tokens

    def _swap_idx(self, i, j):
        if i == j:
            return
        super()._swap_idx(i, j)
        self.token_seqs[i], self.token_seqs[j] = self.token_seqs[j], self.token_seqs[i]

    def _ensemble_ic_or_zero(self) -> float:
        if self.size == 0:
            return 0.0
        return float(self.evaluate_ensemble())

    def evaluate_candidate(self, expr, tokens: Sequence[int]) -> CandidateEvent:
        """Evaluate one terminal formula transactionally on TRAIN data only.

        The RJM reward is the change in training ensemble IC.  If a candidate is
        rejected (including when optimization assigns it the smallest absolute
        coefficient in a full pool), the old pool is restored exactly so a
        rejected event cannot silently change old coefficients.
        """
        old_ic = self._ensemble_ic_or_zero()
        old_size = self.size
        self._pending_tokens = tuple(int(x) for x in tokens)

        try:
            raw_value = expr.evaluate(self.data)
        except OutOfDataRangeError:
            return CandidateEvent(True, PoolOutcome.INVALID, False, False, 0.0, 1.0,
                                  old_ic, old_ic, 0.0, False)
        finite_any = bool(torch.isfinite(raw_value).any().item())
        if not finite_any:
            return CandidateEvent(True, PoolOutcome.INVALID, False, False, 0.0, 1.0,
                                  old_ic, old_ic, 0.0, False)

        value = self._normalize_by_day(raw_value)
        ic_ret, ic_mut = self._calc_ics(value, ic_mut_threshold=0.99)
        if ic_ret is None or ic_mut is None or not math.isfinite(float(ic_ret)):
            return CandidateEvent(True, PoolOutcome.REJECTED, True, finite_any, 0.0, 1.0,
                                  old_ic, old_ic, 0.0, False)

        redundancy = max((abs(float(v)) for v in ic_mut), default=0.0)

        # Snapshot the mutable pool state so rejection is genuinely a no-op.
        old_exprs = list(self.exprs)
        old_values = list(self.values)
        old_single = self.single_ics.copy()
        old_mutual = self.mutual_ics.copy()
        old_weights = self.weights.copy()
        old_tokens = list(self.token_seqs)

        self._add_factor(expr, value, float(ic_ret), ic_mut)
        candidate_index = old_size
        removed_tokens: tuple[int, ...] = ()

        if self.size > 1:
            new_weights = self._optimize(alpha=5e-3, lr=5e-4, n_iter=self.optimize_patience)
            if self.size > self.capacity:
                worst_idx = int(np.argmin(np.abs(new_weights)))
                if worst_idx == candidate_index:
                    # Candidate contributes least after joint optimization: reject and
                    # restore the pre-candidate pool bit-for-bit at the Python/NumPy level.
                    self.exprs = old_exprs
                    self.values = old_values
                    self.single_ics[...] = old_single
                    self.mutual_ics[...] = old_mutual
                    self.weights[...] = old_weights
                    self.token_seqs = old_tokens
                    self.size = old_size
                    self.record_reward.append(0.0)
                    return CandidateEvent(
                        True, PoolOutcome.REJECTED, True, finite_any, float(ic_ret), redundancy,
                        old_ic, old_ic, 0.0, False, (),
                    )

                removed_tokens = tuple(self.token_seqs[worst_idx])
                self.weights[:self.size] = new_weights
                # Move the factor to remove to the temporary capacity slot, then
                # truncate.  _swap_idx also keeps token_seqs aligned.
                self._swap_idx(worst_idx, self.capacity)
                self.size = self.capacity
            else:
                self.weights[:self.size] = new_weights

        new_ic = self._ensemble_ic_or_zero()
        increment = new_ic - old_ic
        outcome = PoolOutcome.ACCEPTED if old_size < self.capacity else PoolOutcome.REPLACED
        self.version += 1
        self.record_reward.append(increment)
        return CandidateEvent(
            True, outcome, True, finite_any, float(ic_ret), redundancy,
            old_ic, new_ic, increment, True, removed_tokens,
        )

    def entries(self) -> list[PoolEntryView]:
        out = []
        for i in range(self.size):
            mutual = [abs(float(self.mutual_ics[i, j])) for j in range(self.size) if i != j]
            out.append(PoolEntryView(
                formula_tokens=tuple(self.token_seqs[i]),
                coefficient=float(self.weights[i]),
                standalone_ic=float(self.single_ics[i]),
                redundancy=max(mutual, default=0.0),
            ))
        return out

    def export_dict(self) -> dict:
        return {
            "exprs": [str(x) for x in self.exprs[:self.size]],
            "weights": [float(x) for x in self.weights[:self.size]],
        }


class AlphaSAGECSI300Task:
    """Official AlphaSAGE grammar/termination semantics with an RJM-specific pool.

    AlphaSAGE's released GFN environment applies length-dependent mask dropout:
    once a prefix is already a valid expression, with probability
    ``mask_dropout_prob * len(state) / MaxLen`` all non-SEP legal actions are
    masked, forcing the terminal SEP action.  The paper command uses
    ``mask_dropout_prob=1.0``.  We reproduce that environment behavior here so
    all RJM agents face the same expression-construction protocol while keeping
    their own action scorer, replay, reward and critic.

    The stochastic mask is cached per state.  This matters because the runner
    asks for the observation mask and then calls ``step``; re-sampling the mask
    in ``step`` could invalidate an action that was legal when selected.
    """
    def __init__(
        self,
        data: CSI300DataBundle,
        pool_capacity: int = 50,
        optimize_patience: int = 500,
        mask_dropout_prob: float = 1.0,
    ):
        if SIZE_ACTION != DEFAULT_TOKEN_REGISTRY.n_actions:
            raise RuntimeError(
                f"Action mismatch: official selectable={SIZE_ACTION}, RJM={DEFAULT_TOKEN_REGISTRY.n_actions}"
            )
        self.data = data
        self.pool = RJMIncrementalPool(pool_capacity, data.train, data.target, optimize_patience)
        self.max_len = MAX_EXPR_LENGTH
        self.registry = DEFAULT_TOKEN_REGISTRY
        self.mask_dropout_prob = float(mask_dropout_prob)
        if not 0.0 <= self.mask_dropout_prob <= 1.0:
            raise ValueError("mask_dropout_prob must be in [0,1]")

        self.formula_episode_count = 0
        self.primitive_action_count = 0
        self.valid_formula_count = 0
        self.invalid_formula_count = 0
        self.forced_early_stop_mask_count = 0
        self.sep_action_count = 0
        self.maxlen_invalid_terminal_count = 0
        self.reset_formula()

    def reset_formula(self):
        self.builder = ExpressionBuilder()
        self.tokens: list[int] = [self.registry.beg_id]
        self._cached_valid_mask: torch.Tensor | None = None

    def observation(self) -> dict:
        ids = torch.full((self.max_len,), self.registry.pad_id, dtype=torch.long)
        n = min(len(self.tokens), self.max_len)
        ids[:n] = torch.tensor(self.tokens[:n], dtype=torch.long)
        return {
            "tokens": ids,
            "length": n,
            "valid_mask": self.valid_action_mask(),
        }

    def _compute_valid_action_mask(self) -> torch.Tensor:
        # First reproduce the official ExpressionBuilder legality mask.
        mask = torch.zeros(self.registry.n_actions, dtype=torch.bool)
        at_max = len(self.tokens) >= self.max_len
        for a in range(self.registry.n_actions):
            if a == self.registry.sep_id:
                # Official GFNEnvCore enables SEP whenever the expression is
                # complete, and unconditionally at MaxLen.
                mask[a] = self.builder.is_valid() or at_max
            elif not at_max:
                try:
                    mask[a] = bool(self.builder.validate(action2token(a)))
                except Exception:
                    mask[a] = False

        if not mask.any():
            mask[self.registry.sep_id] = True

        # Exact released AlphaSAGE early-stop/mask-dropout semantics.  The
        # expression length includes the BEG state token, as in GFNEnvCore.
        if (not at_max) and bool(mask[self.registry.sep_id]):
            expr_length = len(self.tokens)
            stop_prob = self.mask_dropout_prob * (expr_length / self.max_len)
            if np.random.rand() < stop_prob:
                non_sep_was_available = bool(mask[:-1].any())
                mask[:-1] = False
                mask[self.registry.sep_id] = True
                if non_sep_was_available:
                    self.forced_early_stop_mask_count += 1

        return mask

    def valid_action_mask(self) -> torch.Tensor:
        if self._cached_valid_mask is None:
            self._cached_valid_mask = self._compute_valid_action_mask()
        return self._cached_valid_mask.clone()

    def step(self, action: int) -> StepResult:
        self.primitive_action_count += 1
        if action < 0 or action >= self.registry.n_actions:
            raise ValueError(f"Invalid action {action}")
        # Use exactly the mask exposed in observation(); do not re-sample the
        # stochastic early-stop decision for the same state.
        mask = self.valid_action_mask()
        if not bool(mask[action]):
            raise ValueError(f"Action {action} is grammar-invalid in current state")

        if action == self.registry.sep_id:
            self.sep_action_count += 1
            self.formula_episode_count += 1
            self._cached_valid_mask = None
            if not self.builder.is_valid():
                self.invalid_formula_count += 1
                if len(self.tokens) >= self.max_len:
                    self.maxlen_invalid_terminal_count += 1
                ev = CandidateEvent(True, PoolOutcome.INVALID, False, False, 0.0, 1.0,
                                    self.pool._ensemble_ic_or_zero(), self.pool._ensemble_ic_or_zero(),
                                    0.0, False)
                return StepResult(0.0, True, ev)
            try:
                expr = self.builder.get_tree()
                expr_tokens = tuple(self.tokens[1:])  # exclude input-only BEG
                ev = self.pool.evaluate_candidate(expr, expr_tokens)
                self.valid_formula_count += int(ev.candidate_valid)
                self.invalid_formula_count += int(not ev.candidate_valid)
                return StepResult(float(ev.incremental_ic), True, ev)
            except OutOfDataRangeError:
                self.invalid_formula_count += 1
                old = self.pool._ensemble_ic_or_zero()
                ev = CandidateEvent(True, PoolOutcome.INVALID, False, False, 0.0, 1.0,
                                    old, old, 0.0, False)
                return StepResult(0.0, True, ev)

        token = action2token(action)
        self.builder.add_token(token)
        self.tokens.append(int(action))
        self._cached_valid_mask = None
        return StepResult(0.0, False, None)

    def pool_entries(self) -> list[PoolEntryView]:
        return self.pool.entries()

    def evaluate_raw_pool(self, split: str) -> dict:
        data = {"train": self.data.train, "valid": self.data.valid, "test": self.data.test}[split]
        if self.pool.size == 0:
            return {"pearson_ic": 0.0, "rank_ic": 0.0}
        ic, ric = self.pool.test_ensemble(data, self.data.target)
        return {"pearson_ic": float(ic), "rank_ic": float(ric)}
