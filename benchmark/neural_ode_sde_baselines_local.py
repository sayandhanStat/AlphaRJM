from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from benchmark.ml_baselines_local import (
    _pivot_metrics,
    _seed,
    get_ml_data,
    normalize_data,
)
from benchmark.provider import (
    get_protocol,
    initialize_qlib,
    run_metadata,
    validate_universe,
)
from alphagen.data.expression import Feature, FeatureType, Ref, StockData


# ============================================================
# Neural ODE
# ============================================================

class ODEFunc(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        tcol = torch.full(
            (z.shape[0], 1),
            float(t),
            dtype=z.dtype,
            device=z.device,
        )

        return self.net(torch.cat([z, tcol], dim=1))


class NeuralODERegressor(nn.Module):
    """
    Self-contained Neural ODE baseline.

    Numerical solver: fixed-step RK4.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        solver_steps: int = 4,
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
        )

        self.func = ODEFunc(hidden_dim)

        self.decoder = nn.Linear(hidden_dim, 1)

        self.solver_steps = solver_steps

    def _rk4_step(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:

        k1 = self.func(t, z)
        k2 = self.func(t + dt / 2.0, z + dt * k1 / 2.0)
        k3 = self.func(t + dt / 2.0, z + dt * k2 / 2.0)
        k4 = self.func(t + dt, z + dt * k3)

        return z + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        z = self.encoder(x)

        dt = 1.0 / float(self.solver_steps)
        t = torch.tensor(0.0, dtype=x.dtype, device=x.device)

        for _ in range(self.solver_steps):
            z = self._rk4_step(z, t, dt)
            t = t + dt

        return self.decoder(z).squeeze(-1)


# ============================================================
# Neural SDE
# ============================================================

class NeuralSDERegressor(nn.Module):
    """
    Latent Neural SDE baseline

        dZ_t = f_theta(t,Z_t) dt
             + g_phi(t,Z_t) dW_t

    Solver:
        Euler-Maruyama

    Training:
        stochastic latent path

    Evaluation:
        zero-noise drift path for deterministic point forecasts.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        solver_steps: int = 4,
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
        )

        self.drift = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.diffusion = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.decoder = nn.Linear(hidden_dim, 1)

        self.solver_steps = solver_steps

    def _time_input(
        self,
        t: float,
        z: torch.Tensor,
    ) -> torch.Tensor:

        tcol = torch.full(
            (z.shape[0], 1),
            float(t),
            dtype=z.dtype,
            device=z.device,
        )

        return torch.cat([z, tcol], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        *,
        stochastic: bool = True,
    ) -> torch.Tensor:

        z = self.encoder(x)

        dt = 1.0 / float(self.solver_steps)
        sqrt_dt = math.sqrt(dt)

        for step in range(self.solver_steps):

            t = step * dt

            inp = self._time_input(t, z)

            drift = self.drift(inp)

            # Positive bounded diagonal diffusion.
            sigma = 0.05 * torch.sigmoid(self.diffusion(inp))

            if stochastic:
                noise = torch.randn_like(z)
                z = z + drift * dt + sigma * sqrt_dt * noise
            else:
                z = z + drift * dt

        return self.decoder(z).squeeze(-1)


# ============================================================
# Training
# ============================================================

def _build_model(
    model_name: str,
    input_dim: int,
) -> nn.Module:

    if model_name == "neural_ode":
        return NeuralODERegressor(
            input_dim=input_dim,
            hidden_dim=32,
            solver_steps=4,
        )

    if model_name == "neural_sde":
        return NeuralSDERegressor(
            input_dim=input_dim,
            hidden_dim=32,
            solver_steps=4,
        )

    raise ValueError(model_name)


def _train_model(
    model_name: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    *,
    seed: int,
    smoke: bool,
):
    _seed(seed)

    X = torch.tensor(
        train.drop(columns=["label"]).fillna(0).values,
        dtype=torch.float32,
    )

    y = torch.tensor(
        train["label"].fillna(0).values,
        dtype=torch.float32,
    )

    model = _build_model(
        model_name,
        input_dim=X.shape[1],
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    loss_fn = nn.MSELoss()

    # Preserve the simple training-budget convention of the
    # existing MLP baseline: 2 full epochs.
    epochs = 1 if smoke else 2
    batch_size = 512

    model.train()

    for epoch in range(epochs):

        permutation = torch.randperm(X.shape[0])

        running_loss = 0.0
        batches = 0

        for start in range(0, X.shape[0], batch_size):

            idx = permutation[start:start + batch_size]

            xb = X[idx]
            yb = y[idx]

            if model_name == "neural_sde":
                pred = model(xb, stochastic=True)
            else:
                pred = model(xb)

            loss = loss_fn(
                pred.flatten(),
                yb.flatten(),
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )

            optimizer.step()

            running_loss += float(loss.detach())
            batches += 1

        mean_loss = running_loss / max(batches, 1)

        print(
            f"[{model_name}] "
            f"epoch={epoch + 1}/{epochs} "
            f"train_mse={mean_loss:.8f}"
        )

    return model


# ============================================================
# Prediction
# ============================================================

@torch.no_grad()
def _predict_model(
    model_name: str,
    model: nn.Module,
    df: pd.DataFrame,
    *,
    seed: int,
) -> np.ndarray:

    _seed(seed)

    model.eval()

    X = torch.tensor(
        df.drop(columns=["label"]).fillna(0).values,
        dtype=torch.float32,
    )

    batch_size = 2048
    outputs = []

    for start in range(0, X.shape[0], batch_size):

        xb = X[start:start + batch_size]

        if model_name == "neural_sde":

            # Deterministic point forecast:
            # use the latent drift trajectory.
            pred = model(
                xb,
                stochastic=False,
            )

        else:
            pred = model(xb)

        outputs.append(
            pred.flatten().cpu()
        )

    return torch.cat(outputs).numpy()


# ============================================================
# Common benchmark runner
# ============================================================

def run_neural_baseline(
    model_name: str,
    provider_uri: Path,
    seed: int,
    out_dir: Path,
    *,
    smoke: bool = False,
    universe: str = "csi300",
) -> dict:

    if model_name not in {
        "neural_ode",
        "neural_sde",
    }:
        raise ValueError(model_name)

    universe = validate_universe(universe)

    protocol = get_protocol(universe)

    provider_uri = Path(
        provider_uri
    ).expanduser().resolve()

    execution_metadata = run_metadata(
        provider_uri,
        universe,
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    initialize_qlib(
        provider_uri,
        universe,
    )

    _seed(seed)

    start = time.perf_counter()

    # Record the same target semantics as existing ML baselines.
    close = Feature(FeatureType.CLOSE)
    target = Ref(
        close,
        -protocol.label_days,
    ) / close - 1
    del target

    data_train = StockData(
        universe,
        *protocol.train,
        max_backtrack_days=protocol.max_backtrack_days,
        max_future_days=protocol.max_future_days,
        qlib_path=str(provider_uri),
        device="cpu",
    )

    data_valid = StockData(
        universe,
        *protocol.validation,
        max_backtrack_days=protocol.max_backtrack_days,
        max_future_days=protocol.max_future_days,
        qlib_path=str(provider_uri),
        device="cpu",
    )

    data_test = StockData(
        universe,
        *protocol.test,
        max_backtrack_days=protocol.max_backtrack_days,
        max_future_days=protocol.max_future_days,
        qlib_path=str(provider_uri),
        device="cpu",
    )

    # EXACT SAME feature materialization as MLP/LightGBM.
    train = get_ml_data(
        data_train,
        smoke=smoke,
        label_days=protocol.label_days,
    )

    valid = get_ml_data(
        data_valid,
        smoke=smoke,
        label_days=protocol.label_days,
    )

    test = get_ml_data(
        data_test,
        smoke=smoke,
        label_days=protocol.label_days,
    )

    # EXACT SAME train-only normalization.
    train, valid, test = normalize_data(
        train,
        valid,
        test,
    )

    if smoke:
        train = train.iloc[:min(len(train), 20000)]
        valid = valid.iloc[:min(len(valid), 5000)]
        test = test.iloc[:min(len(test), 5000)]

    model = _train_model(
        model_name,
        train,
        valid,
        seed=seed,
        smoke=smoke,
    )

    pred_valid = _predict_model(
        model_name,
        model,
        valid,
        seed=seed,
    )

    pred_test = _predict_model(
        model_name,
        model,
        test,
        seed=seed + 100000,
    )

    torch.save(
        model.state_dict(),
        out_dir / "model.pt",
    )

    # EXACT SAME 7-metric evaluation as MLP/LightGBM.
    valid_metrics, valid_ret = _pivot_metrics(
        np.asarray(pred_valid),
        valid,
        label_days=protocol.label_days,
    )

    test_metrics, test_ret = _pivot_metrics(
        np.asarray(pred_test),
        test,
        label_days=protocol.label_days,
    )

    np.save(
        out_dir / "valid_ret_s.npy",
        valid_ret,
    )

    np.save(
        out_dir / "test_ret_s.npy",
        test_ret,
    )

    pd.DataFrame(
        {"pred": pred_valid},
        index=valid.index,
    ).to_pickle(
        out_dir / "validation_predictions.pkl"
    )

    pd.DataFrame(
        {"pred": pred_test},
        index=test.index,
    ).to_pickle(
        out_dir / "test_predictions.pkl"
    )

    model_config = {
        "hidden_dim": 32,
        "epochs": 1 if smoke else 2,
        "batch_size": 512,
        "optimizer": "Adam",
        "learning_rate": 1e-3,
        "loss": "MSE",
    }

    if model_name == "neural_ode":
        model_config.update({
            "solver": "RK4",
            "solver_steps": 4,
            "integration_interval": [0.0, 1.0],
        })

    elif model_name == "neural_sde":
        model_config.update({
            "solver": "Euler-Maruyama",
            "solver_steps": 4,
            "integration_interval": [0.0, 1.0],
            "diffusion": "diagonal_bounded",
            "max_diffusion_scale": 0.05,
            "training_path": "stochastic",
            "point_forecast": "zero-noise drift path",
        })

    result = {
        "model": model_name,
        "seed": seed,
        "protocol": f"AlphaSAGE controlled-local {universe.upper()}",
        "universe": universe,
        "train": list(protocol.train),
        "validation": list(protocol.validation),
        "test": list(protocol.test),
        "target": protocol.target,
        "label_days": protocol.label_days,
        "model_config": model_config,
        **execution_metadata,
        "validation_metrics": valid_metrics,
        "test_metrics": test_metrics,
        "elapsed_seconds": time.perf_counter() - start,
        "smoke": smoke,
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(
            result,
            indent=2,
        )
    )

    return result
