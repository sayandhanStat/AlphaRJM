from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import random
from typing import Sequence
import numpy as np
import torch

from . import bootstrap  # noqa
from reward_jump_models.common.config import CommonConfig
from reward_jump_models.common.token_registry import DEFAULT_TOKEN_REGISTRY
from reward_jump_models.common.expression_encoder import ExpressionEncoder
from reward_jump_models.common.formula_encoder import FormulaEncoder
from reward_jump_models.common.pool_encoder import PoolEncoder, PoolTensorBatch
from reward_jump_models.common.jump_memory import JumpMemory
from reward_jump_models.sde_crps.model import ActionScorerSDE, SDECRPSConfig, energy_distance_loss, mean_huber_loss

from .task import PoolEntryView


@dataclass
class Transition:
    obs_tokens: torch.Tensor
    obs_length: int
    valid_mask: torch.Tensor
    pool_version: int
    action: int
    reward: float
    next_obs_tokens: torch.Tensor
    next_obs_length: int
    next_valid_mask: torch.Tensor
    next_pool_version: int
    episode_done: bool
    eval_event: bool
    outcome_idx: int
    h_before: torch.Tensor


class PoolSnapshotStore:
    def __init__(self):
        self.snapshots: dict[int, tuple[PoolEntryView, ...]] = {}

    def put(self, version: int, entries: Sequence[PoolEntryView]):
        if version not in self.snapshots:
            self.snapshots[version] = tuple(entries)

    def tensor_batch(self, versions: Sequence[int], cfg: CommonConfig, device: torch.device) -> PoolTensorBatch:
        B = len(versions); P = cfg.pool_capacity; L = cfg.max_expression_length
        formula_tokens = torch.full((B, P, L), cfg.pad_id, dtype=torch.long, device=device)
        formula_lengths = torch.zeros((B, P), dtype=torch.long, device=device)
        coefficients = torch.zeros((B, P), dtype=torch.float32, device=device)
        standalone_ic = torch.zeros((B, P), dtype=torch.float32, device=device)
        complexities = torch.zeros((B, P), dtype=torch.float32, device=device)
        redundancy = torch.zeros((B, P), dtype=torch.float32, device=device)
        item_mask = torch.zeros((B, P), dtype=torch.bool, device=device)
        for b, v in enumerate(versions):
            entries = self.snapshots[int(v)]
            for j, e in enumerate(entries[:P]):
                toks = tuple(int(x) for x in e.formula_tokens[:L])
                n = len(toks)
                if n:
                    formula_tokens[b, j, :n] = torch.tensor(toks, dtype=torch.long, device=device)
                formula_lengths[b, j] = n
                coefficients[b, j] = float(e.coefficient)
                standalone_ic[b, j] = float(e.standalone_ic)
                complexities[b, j] = float(n)
                redundancy[b, j] = float(e.redundancy)
                item_mask[b, j] = True
        return PoolTensorBatch(
            formula_tokens, formula_lengths, coefficients, standalone_ic,
            complexities, redundancy, item_mask,
        )


class SequenceReplay:
    """Contiguous replay used for truncated BPTT through persistent jump memory."""
    def __init__(self, capacity: int, sequence_length: int):
        self.capacity = int(capacity)
        self.sequence_length = int(sequence_length)
        self.buffer: deque[Transition] = deque(maxlen=self.capacity)

    def __len__(self):
        return len(self.buffer)

    def add(self, t: Transition):
        self.buffer.append(t)

    def sample(self, batch_size: int) -> list[list[Transition]]:
        n = len(self.buffer)
        L = self.sequence_length
        if n < L:
            raise RuntimeError("Replay has fewer transitions than sequence length")
        data = list(self.buffer)
        max_start = n - L
        starts = [random.randint(0, max_start) for _ in range(batch_size)]
        return [data[s:s+L] for s in starts]


def _unique_parameters(*modules):
    seen = set(); out = []
    for module in modules:
        for p in module.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p)); out.append(p)
    return out


class BenchmarkAgent:
    """AlphaRJM scorer, replay and persistent jump memory."""

    MODEL_NAMES = (
        "reward_jump_memory_sde_crps",
    )

    def __init__(
        self,
        model_name: str,
        cfg: CommonConfig,
        device: torch.device,
    ):
        if model_name not in self.MODEL_NAMES:
            raise ValueError(model_name)
        self.model_name = model_name
        self.cfg = cfg
        self.device = device
        self.registry = DEFAULT_TOKEN_REGISTRY
        self.expression_encoder = ExpressionEncoder(cfg, self.registry).to(device)
        self.formula_encoder = FormulaEncoder(cfg, self.expression_encoder).to(device)
        self.pool_encoder = PoolEncoder(cfg, self.formula_encoder).to(device)
        self.jump_memory = JumpMemory(cfg).to(device)

        sde_config = SDECRPSConfig(device=str(device))
        self.scorer = ActionScorerSDE(sde_config, cfg).to(device)

        self.params = _unique_parameters(
            self.expression_encoder, self.pool_encoder, self.jump_memory, self.scorer
        )
        self.optimizer = torch.optim.AdamW(
            self.params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        self.replay = SequenceReplay(cfg.replay_capacity, cfg.sequence_length)
        self.pool_store = PoolSnapshotStore()
        self.H: torch.Tensor | None = None
        self.optimizer_updates = 0
        self.last_loss: dict[str, float] = {}

    def _encode_obs(self, obs_tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.expression_encoder(obs_tokens.to(self.device), lengths.to(self.device))

    def _encode_pool_versions(self, versions: Sequence[int]) -> torch.Tensor:
        return self.pool_encoder(self.pool_store.tensor_batch(versions, self.cfg, self.device))

    def initialize_stream(self, obs: dict, pool_version: int, entries: Sequence[PoolEntryView]):
        self.pool_store.put(pool_version, entries)
        with torch.no_grad():
            e = self._encode_obs(obs["tokens"].unsqueeze(0), torch.tensor([obs["length"]]))
            p = self._encode_pool_versions([pool_version])
            self.H = self.jump_memory.initial_memory(e, p).squeeze(0).detach()

    @torch.no_grad()
    def select_action(self, obs: dict, pool_version: int, entries: Sequence[PoolEntryView], epsilon: float) -> int:
        assert self.H is not None
        self.pool_store.put(pool_version, entries)
        valid = obs["valid_mask"].to(self.device)
        if random.random() < epsilon:
            idx = torch.where(valid)[0]
            return int(idx[torch.randint(len(idx), (1,), device=self.device)].item())
        e = self._encode_obs(obs["tokens"].unsqueeze(0), torch.tensor([obs["length"]]))
        p = self._encode_pool_versions([pool_version])
        scores, _, _ = self.scorer(e, p, self.H.unsqueeze(0), valid.unsqueeze(0), deterministic=False)
        return int(torch.argmax(scores[0]).item())

    @torch.no_grad()
    def update_actor_memory(self, obs: dict, pool_version: int, reward: float, outcome_idx: int, eval_event: bool):
        assert self.H is not None
        e = self._encode_obs(obs["tokens"].unsqueeze(0), torch.tensor([obs["length"]]))
        p = self._encode_pool_versions([pool_version])
        _, Hn, _ = self.jump_memory(
            self.H.unsqueeze(0), e, p,
            torch.tensor([reward], dtype=torch.float32, device=self.device),
            torch.tensor([outcome_idx], dtype=torch.long, device=self.device),
            torch.tensor([eval_event], dtype=torch.bool, device=self.device),
        )
        self.H = Hn.squeeze(0).detach()

    def store_transition(self, t: Transition, pool_entries: Sequence[PoolEntryView], next_pool_entries: Sequence[PoolEntryView]):
        self.pool_store.put(t.pool_version, pool_entries)
        self.pool_store.put(t.next_pool_version, next_pool_entries)
        self.replay.add(t)

    def set_uncertainty_progress(self, formula_episodes: int, total_episodes: int):
        progress = min(formula_episodes / max(total_episodes, 1), 1.0)
        value = self.cfg.uncertainty_coefficient_start + (
            self.cfg.uncertainty_coefficient_end - self.cfg.uncertainty_coefficient_start
        ) * progress
        self.scorer.uncertainty_coeff.fill_(float(value))

    def _step_batch(self, seqs: list[list[Transition]], t: int, H: torch.Tensor):
        B = len(seqs)
        trans = [s[t] for s in seqs]
        obs = torch.stack([x.obs_tokens for x in trans]).to(self.device)
        lengths = torch.tensor([x.obs_length for x in trans], dtype=torch.long, device=self.device)
        valid = torch.stack([x.valid_mask for x in trans]).to(self.device)
        pool_versions = [x.pool_version for x in trans]
        actions = torch.tensor([x.action for x in trans], dtype=torch.long, device=self.device)
        rewards = torch.tensor([x.reward for x in trans], dtype=torch.float32, device=self.device)
        done = torch.tensor([x.episode_done for x in trans], dtype=torch.bool, device=self.device)
        eval_event = torch.tensor([x.eval_event for x in trans], dtype=torch.bool, device=self.device)
        outcome = torch.tensor([x.outcome_idx for x in trans], dtype=torch.long, device=self.device)

        next_obs = torch.stack([x.next_obs_tokens for x in trans]).to(self.device)
        next_lengths = torch.tensor([x.next_obs_length for x in trans], dtype=torch.long, device=self.device)
        next_valid = torch.stack([x.next_valid_mask for x in trans]).to(self.device)
        next_pool_versions = [x.next_pool_version for x in trans]

        e = self._encode_obs(obs, lengths)
        p = self._encode_pool_versions(pool_versions)
        next_e = self._encode_obs(next_obs, next_lengths)
        next_p = self._encode_pool_versions(next_pool_versions)

        J, H_next, _ = self.jump_memory(H, e, p, rewards, outcome, eval_event)
        return (e, p, valid, actions, rewards, done, eval_event, J,
                H_next, next_e, next_p, next_valid)

    def _sde_loss(self, e, p, actions, rewards, done, H, H_next, next_e, next_p, next_valid):
        Z = self.scorer.critic.sample_returns(e, p, H, actions)
        with torch.no_grad():
            next_scores, _, _ = self.scorer(next_e, next_p, H_next.detach(), next_valid)
            next_actions = next_scores.argmax(dim=1)
            Zt = self.scorer.target_critic.sample_returns(next_e, next_p, H_next.detach(), next_actions)
            Y = rewards[:, None] + self.cfg.gamma * (~done)[:, None].float() * Zt
        ed = energy_distance_loss(Z, Y)
        mu = mean_huber_loss(Z, Y)
        cfgm = self.scorer.config
        crps_weight = float(cfgm.crps_weight)
        mean_huber_weight = float(cfgm.mean_huber_weight)
        if crps_weight == 1.0 and mean_huber_weight == 0.1:
            # Preserve the exact computational path of the established main baseline.
            total = ed + 0.1 * mu
        else:
            total = crps_weight * ed + mean_huber_weight * mu
        parts = {"energy_loss": ed, "mean_huber_loss": mu}
        return total, parts

    def train_step(self) -> dict[str, float]:
        if len(self.replay) < max(self.cfg.replay_warmup, self.cfg.sequence_length):
            return {}
        seqs = self.replay.sample(self.cfg.batch_size)
        B = len(seqs)
        H = torch.stack([s[0].h_before for s in seqs]).to(self.device).detach()

        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        diag_acc: dict[str, list[torch.Tensor]] = {}
        jump_terms = []

        for t in range(self.cfg.sequence_length):
            (e, p, valid, actions, rewards, done, eval_event, J, H_next,
             next_e, next_p, next_valid) = self._step_batch(seqs, t, H)

            if eval_event.any():
                jump_terms.append((J.square().sum(dim=-1) * eval_event.float()).sum() / eval_event.float().sum().clamp_min(1.0))

            if t >= self.cfg.burn_in:
                loss, parts = self._sde_loss(e, p, actions, rewards, done, H, H_next, next_e, next_p, next_valid)
                losses.append(loss)
                for k, v in parts.items():
                    diag_acc.setdefault(k, []).append(v if torch.is_tensor(v) else torch.tensor(v, device=self.device))
            H = H_next

        if not losses:
            return {}
        model_loss = torch.stack(losses).mean()
        jump_loss = torch.stack(jump_terms).mean() if jump_terms else torch.zeros((), device=self.device)
        total = model_loss + self.cfg.beta_jump * jump_loss
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.params, self.cfg.gradient_clip_norm)
        self.optimizer.step()
        self.optimizer_updates += 1

        if self.optimizer_updates % self.cfg.target_update_interval == 0:
            self.scorer.update_target()

        result = {"total_loss": float(total.detach()), "jump_loss": float(jump_loss.detach())}
        for k, vs in diag_acc.items():
            result[k] = float(torch.stack([v.detach().float() for v in vs]).mean())
        self.last_loss = result
        return result

    def checkpoint(self) -> dict:
        return {
            "model_name": self.model_name,
            "expression_encoder": self.expression_encoder.state_dict(),
            "pool_encoder": self.pool_encoder.state_dict(),
            "jump_memory": self.jump_memory.state_dict(),
            "scorer": self.scorer.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "optimizer_updates": self.optimizer_updates,
        }
