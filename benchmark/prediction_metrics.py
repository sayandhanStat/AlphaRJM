from __future__ import annotations

import numpy as np
import torch

from benchmark import bootstrap  # noqa: F401
from alphagen.utils.correlation import (
    batch_pearsonr,
    batch_spearmanr,
    batch_ret,
    batch_sharpe_ratio,
    batch_max_drawdown,
)


def chunk_batch_spearmanr(x: torch.Tensor, y: torch.Tensor, chunk_size: int = 400) -> torch.Tensor:
    chunks = []
    for i in range(0, len(x), chunk_size):
        chunks.append(batch_spearmanr(x[i:i + chunk_size], y[i:i + chunk_size]))
    return torch.cat(chunks, dim=0)


def get_tensor_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    label_days: int = 20,
    chunk_size: int = 400,
    risk_free_rate: float = 0.0,
) -> tuple[dict, np.ndarray]:
    """Same metric definitions as the controlled AlphaSAGE CPU evaluator.

    Input shape is [days, instruments]. No test data are used by this function
    until the caller explicitly invokes it after training.
    """
    if pred.dim() > 2:
        pred = pred.squeeze(-1)
    if target.dim() > 2:
        target = target.squeeze(-1)

    ic_s = torch.nan_to_num(batch_pearsonr(pred, target), nan=0.0, posinf=0.0, neginf=0.0)
    ric_s = torch.nan_to_num(
        chunk_batch_spearmanr(pred, target, chunk_size=chunk_size),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    ret_s = torch.nan_to_num(batch_ret(pred, target), nan=0.0, posinf=0.0, neginf=0.0) / label_days

    def _mean_std(x: torch.Tensor) -> tuple[float, float]:
        mean = float(x.mean().item())
        std = float(x.std().item())
        if std <= 1e-6 or not np.isfinite(std):
            std = 1.0
        return mean, std

    ic_mean, ic_std = _mean_std(ic_s)
    ric_mean, ric_std = _mean_std(ric_s)
    ret_mean, ret_std = _mean_std(ret_s)

    result = {
        "ic": ic_mean,
        "ic_std": ic_std,
        "icir": ic_mean / ic_std,
        "ric": ric_mean,
        "ric_std": ric_std,
        "ricir": ric_mean / ric_std,
        "ret": ret_mean * len(ret_s) / 3,
        "ret_std": ret_std,
        "retir": ret_mean / ret_std,
        "ret_sharpe": float(batch_sharpe_ratio(ret_s, risk_free_rate).item()),
        "ret_mdd": float(batch_max_drawdown(ret_s).item()),
    }
    return result, ret_s.detach().cpu().numpy()
