from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from benchmark import bootstrap  # noqa: F401
from benchmark.prediction_metrics import get_tensor_metrics
from benchmark.provider import fingerprint_provider, get_protocol, validate_universe
from alphagen.data.expression import Feature, FeatureType, Ref, StockData
from alphagen.utils.random import reseed_everything


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    reseed_everything(seed)


def get_ml_data(
    data: StockData, *, smoke: bool = False, label_days: int = 20
) -> pd.DataFrame:
    """Faithful script extraction of AlphaSAGE's exp_ML_train_and_result.ipynb.

    The original notebook appends lags 1..59 (not lag 0) for five OHLCV fields.
    Smoke mode uses 5 lags only so the end-to-end plumbing can be tested quickly.
    """
    df = data.df_bak.copy()
    df.columns = ["open", "close", "high", "low", "volume", "vwap"]
    close_unstack = df["close"].unstack()
    label = ((close_unstack.shift(-label_days) / close_unstack) - 1).stack().reindex(df.index)

    feature = df[["open", "close", "high", "low", "volume"]]
    feature = feature.unstack()
    feature = feature / feature.shift(1) - 1

    result_feature = []
    max_lag = 6 if smoke else 60
    for past in tqdm(range(1, max_lag), desc="ML lag features", leave=False):
        cur = feature.shift(past).stack().reindex(df.index)
        cur.columns = [f"{col}{past}" for col in cur.columns]
        result_feature.append(cur)
    out = pd.concat(result_feature, axis=1)
    out["label"] = label
    start_date = data._dates[data.max_backtrack_days]
    end_date = data._dates[-data.max_future_days]
    return out.loc[start_date:end_date]


def normalize_data(
    df_train: pd.DataFrame,
    df_valid: pd.DataFrame,
    df_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = [df_train.iloc[:, -1], df_valid.iloc[:, -1], df_test.iloc[:, -1]]
    train_x = df_train.iloc[:, :-1]
    valid_x = df_valid.iloc[:, :-1]
    test_x = df_test.iloc[:, :-1]

    mean = train_x.mean()
    std = train_x.std().replace(0, 1.0)
    train_n = ((train_x - mean) / std).fillna(0)
    valid_n = ((valid_x - mean) / std).fillna(0)
    test_n = ((test_x - mean) / std).fillna(0)

    train_n["label"] = np.nan_to_num(labels[0], nan=0, posinf=0, neginf=0)
    valid_n["label"] = np.nan_to_num(labels[1], nan=0, posinf=0, neginf=0)
    test_n["label"] = np.nan_to_num(labels[2], nan=0, posinf=0, neginf=0)

    # Exactly as in the AlphaSAGE/AlphaForge notebook: normalize training labels only.
    train_n["label"] = (
        train_n["label"]
        .groupby("datetime")
        .transform(lambda x: (x - x.mean()) / x.std())
        .clip(-4, 4)
    )
    return train_n.clip(-4, 4), valid_n.clip(-4, 4), test_n.clip(-4, 4)


def _pivot_metrics(
    pred: np.ndarray, df: pd.DataFrame, *, label_days: int = 20
) -> tuple[dict, np.ndarray]:
    pred_s = pd.Series(pred, index=df.index, name="pred")
    merged = pd.concat([pred_s, df["label"]], axis=1)
    p = merged["pred"].unstack().sort_index()
    y = merged["label"].unstack().reindex(index=p.index, columns=p.columns)
    metrics, ret_s = get_tensor_metrics(
        torch.tensor(p.to_numpy(), dtype=torch.float32),
        torch.tensor(y.to_numpy(), dtype=torch.float32),
        label_days=label_days,
        chunk_size=400,
    )
    return metrics, ret_s


def _train_mlp(train: pd.DataFrame, valid: pd.DataFrame, *, seed: int, smoke: bool):
    _seed(seed)
    import torch.nn as nn
    import torch.optim as optim

    X = torch.tensor(
        train.drop(columns=["label"]).fillna(0).values, dtype=torch.float32
    )
    y = torch.tensor(train["label"].fillna(0).values, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 1))
    opt = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    epochs = 1 if smoke else 2
    batch = 512
    model.train()
    for _ in range(epochs):
        idx = torch.randperm(X.shape[0])
        for i in range(0, X.shape[0], batch):
            xb, yb = X[idx[i : i + batch]], y[idx[i : i + batch]]
            loss = loss_fn(model(xb).flatten(), yb.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def _predict_mlp(model, df: pd.DataFrame) -> np.ndarray:
    X = torch.tensor(df.drop(columns=["label"]).fillna(0).values, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model(X).flatten().cpu().numpy()


def run_ml_baseline(
    model_name: str,
    provider_uri: Path,
    seed: int,
    out_dir: Path,
    *,
    smoke: bool = False,
    universe: str = "csi300",
) -> dict:
    if model_name not in {"mlp", "lightgbm"}:
        raise ValueError(model_name)
    universe = validate_universe(universe)
    protocol = get_protocol(universe)
    out_dir.mkdir(parents=True, exist_ok=True)
    _seed(seed)
    start = time.perf_counter()

    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -protocol.label_days) / close - 1
    del target

    # Paper-faithful CSI300 split. The test object is constructed here only for feature
    # materialization; labels are never used by fitting/early stopping.
    data_train = StockData(
        universe, *protocol.train,
        max_backtrack_days=protocol.max_backtrack_days,
        max_future_days=protocol.max_future_days,
        qlib_path=str(provider_uri), device="cpu"
    )
    data_valid = StockData(
        universe, *protocol.validation,
        max_backtrack_days=protocol.max_backtrack_days,
        max_future_days=protocol.max_future_days,
        qlib_path=str(provider_uri), device="cpu"
    )
    data_test = StockData(
        universe, *protocol.test,
        max_backtrack_days=protocol.max_backtrack_days,
        max_future_days=protocol.max_future_days,
        qlib_path=str(provider_uri), device="cpu"
    )

    train = get_ml_data(data_train, smoke=smoke, label_days=protocol.label_days)
    valid = get_ml_data(data_valid, smoke=smoke, label_days=protocol.label_days)
    test = get_ml_data(data_test, smoke=smoke, label_days=protocol.label_days)
    train, valid, test = normalize_data(train, valid, test)

    if smoke:
        # Keep enough cross-sectional data to exercise the pipeline while bounding runtime.
        train = train.iloc[: min(len(train), 20000)]
        valid = valid.iloc[: min(len(valid), 5000)]
        test = test.iloc[: min(len(test), 5000)]

    if model_name == "mlp":
        model = _train_mlp(train, valid, seed=seed, smoke=smoke)
        pred_valid = _predict_mlp(model, valid)
        pred_test = _predict_mlp(model, test)
        torch.save(model.state_dict(), out_dir / "model.pt")
    else:
        import lightgbm as lgb

        Xtr, ytr = train.drop(columns=["label"]).fillna(0), train["label"].fillna(0)
        Xv, yv = valid.drop(columns=["label"]).fillna(0), valid["label"].fillna(0)
        params = {
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 128,
            "max_depth": 64,
            "learning_rate": 0.2,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "seed": seed,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
            "data_random_seed": seed,
        }
        rounds = 5 if smoke else 100
        model = lgb.train(
            params,
            lgb.Dataset(Xtr, label=ytr),
            valid_sets=[lgb.Dataset(Xv, label=yv)],
            num_boost_round=rounds,
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)],
        )
        pred_valid = model.predict(Xv)
        pred_test = model.predict(test.drop(columns=["label"]).fillna(0))
        model.save_model(str(out_dir / "model.txt"))
    valid_metrics, valid_ret = _pivot_metrics(
        np.asarray(pred_valid), valid, label_days=protocol.label_days
    )
    test_metrics, test_ret = _pivot_metrics(
        np.asarray(pred_test), test, label_days=protocol.label_days
    )
    np.save(out_dir / "valid_ret_s.npy", valid_ret)
    np.save(out_dir / "test_ret_s.npy", test_ret)
    pd.DataFrame({"pred": pred_valid}, index=valid.index).to_pickle(
        out_dir / "validation_predictions.pkl"
    )
    pd.DataFrame({"pred": pred_test}, index=test.index).to_pickle(
        out_dir / "test_predictions.pkl"
    )

    result = {
        "model": model_name,
        "seed": seed,
        "protocol": f"AlphaSAGE controlled-local {universe.upper()}",
        "universe": universe,
        "data_fingerprint": fingerprint_provider(Path(provider_uri), universe),
        "train": list(protocol.train),
        "validation": list(protocol.validation),
        "test": list(protocol.test),
        "target": protocol.target,
        "validation_metrics": valid_metrics,
        "test_metrics": test_metrics,
        "elapsed_seconds": time.perf_counter() - start,
        "smoke": smoke,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result
