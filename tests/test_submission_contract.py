from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_digest(base: Path, relative_paths: list[str]) -> str:
    digest = hashlib.sha256()
    for relative_path in sorted(relative_paths):
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update((base / relative_path).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def test_alpharjm_model_source_matches_audited_experiment_source():
    assert sha256(
        ROOT
        / "extensions/reward_jump_models/reward_jump_models/sde_crps/model.py"
    ) == "781bc09a94f4a66955d6a15cdb01361a82f256aa905bb1b7a1c921430a8b8444"


def test_reward_model_extension_contains_only_public_runtime_paths():
    extension = ROOT / "extensions/reward_jump_models"
    removed_legacy_paths = (
        "build",
        "reward_jump_models.egg-info",
        "run_compare.py",
        "run_seeds.py",
        "train_financial.py",
        "tests/test_sde_crps_lm.py",
        "reward_jump_models/adapter.py",
        "reward_jump_models/factory.py",
        "reward_jump_models/robust_qcm",
        "reward_jump_models/sde_crps_lm",
        "reward_jump_models/common/evaluation.py",
        "reward_jump_models/common/financial_env.py",
        "reward_jump_models/common/pool.py",
        "reward_jump_models/common/replay.py",
        "reward_jump_models/qcm",
        "reward_jump_models/sde_crps/trainer.py",
    )
    assert all(not (extension / path).exists() for path in removed_legacy_paths)

    child_code = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import benchmark.learner; "
        "from reward_jump_models.sde_crps.model import ActionScorerSDE"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", child_code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_curated_alphasage_runtime_is_minimal_hashed_and_importable():
    runtime = ROOT / "third_party/alphasage"
    assert runtime.is_dir()
    assert not (ROOT / "official").exists()

    manifest = json.loads(
        (ROOT / "manifests/alphasage_runtime_sha256.json").read_text()
    )
    actual_paths = sorted(
        str(path.relative_to(runtime))
        for path in runtime.rglob("*")
        if path.is_file()
        and path.name != ".DS_Store"
        and path.suffix != ".pyc"
        and "__pycache__" not in path.parts
    )
    assert len(manifest) == 39
    assert actual_paths == sorted(manifest)
    assert {
        relative_path: sha256(runtime / relative_path)
        for relative_path in actual_paths
    } == manifest

    initializer_only_changes = {
        "src/fqf_iqn_qrdqn/agent/__init__.py",
        "src/fqf_iqn_qrdqn/model/__init__.py",
    }
    unchanged_paths = [
        path for path in actual_paths if path not in initializer_only_changes
    ]
    assert tree_digest(runtime, unchanged_paths) == (
        "72a8877fcf23576f4bed67ad0f28ba58b099b3eed96629f415f13fb9d94eb9d6"
    )

    removed_upstream_stacks = (
        "src/data_collection",
        "src/gan",
        "src/gplearn",
        "src/alphagen/trade",
        "src/alphagen/models/model.py",
        "src/alphagen/rl/policy.py",
        "src/fqf_iqn_qrdqn/env.py",
        "train_gfn.py",
        "train_ppo.py",
        "train_qcm.py",
    )
    assert all(not (runtime / path).exists() for path in removed_upstream_stacks)

    child_code = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "from benchmark import bootstrap; "
        "assert bootstrap.ALPHASAGE_ROOT.name == 'alphasage'; "
        "from alphagen.data.expression import Feature; "
        "from alphagen_qlib.stock_data import StockData; "
        "from src.alpha_gfn.config import FEATURES; "
        "from fqf_iqn_qrdqn.agent import IQCMAgent; "
        "from fqf_iqn_qrdqn.model import IQN, MeanNetwork; "
        "assert (bootstrap.ALPHASAGE_ROOT / "
        "'config/qcm_config/iqn.yaml').is_file()"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", child_code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_neural_ode_sde_all_splits_receive_runtime_protocol_margins():
    path = ROOT / "benchmark/neural_ode_sde_baselines_local.py"
    source = path.read_text()
    assert sha256(path) == "35751c1f780326ba9d52a91bdd9fc1a63a0a2d2988b2a05672b18db6b31c744f"
    assert source.count("max_backtrack_days=protocol.max_backtrack_days") == 3
    assert source.count("max_future_days=protocol.max_future_days") == 3


def test_paper_protocol_and_presets_are_explicit():
    protocol = json.loads((ROOT / "configs/paper_protocol.json").read_text())
    presets = json.loads((ROOT / "configs/alpharjm_presets.json").read_text())
    assert protocol["main_benchmark"]["seeds"] == [0]
    assert protocol["csi1000_appendix"]["seeds"] == [0]
    assert protocol["long_horizon_benchmark"]["seed"] == 0
    for model in ("alphaqcm", "alphasage", "alpharjm"):
        assert protocol["training_budgets"][model] == {
            "unit": "terminal_formula_episodes",
            "value": 10000,
        }
    assert protocol["main_benchmark"]["alpharjm_presets"] == {
        "csi300": "default",
        "csi500": "default",
        "csi800": "historical_effective",
    }
    assert protocol["long_horizon_benchmark"]["universes"] == [
        "csi300",
        "csi500",
    ]
    assert protocol["long_horizon_benchmark"]["alpharjm_presets"] == {
        "csi300": "default",
        "csi500": "default",
    }
    assert presets["historical_effective"]["crps_weight"] == 1.0
    assert presets["historical_effective"]["mean_huber_weight"] == 0.1
    assert presets["historical_effective"]["beta_jump"] == 1e-4


def test_exact_reference_environment_is_locked_and_checkable_without_data():
    requirements = {
        line.strip()
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert requirements == {
        "torch==2.13.0",
        "numpy==2.5.1",
        "pandas==2.3.3",
        "matplotlib==3.11.1",
        "scipy==1.18.0",
        (
            "pyqlib @ git+https://github.com/microsoft/qlib.git@"
            "79633dd9506ea689e5400dea0197717b5b3d74b7"
        ),
        "tqdm==4.70.0",
        "pytest==9.1.1",
        "PyYAML==6.0.3",
        "gymnasium==1.3.0",
        "torchgfn==1.2.1",
        "torch-geometric==2.8.0.post1",
        "torchtyping==0.1.5",
        "tensorboard==2.21.0",
        "scikit-learn==1.9.0",
        "lightgbm==4.7.0",
    }
    assert (ROOT / "requirements-macos.txt").read_text().splitlines()[-1] == (
        "-r requirements.txt"
    )

    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_environment.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Provider check: SKIPPED" in completed.stdout
    assert "Environment check: OK" in completed.stdout


def test_historical_effective_preset_matches_recorded_h20_configuration():
    import run_alpharjm

    presets = json.loads((ROOT / "configs/alpharjm_presets.json").read_text())
    expected = {
        "learning_rate": 0.00014420143547184033,
        "weight_decay": 0.0000021435095535798564,
        "critic_hidden_dim": 32,
        "return_sde_particles": 32,
        "return_sde_steps": 4,
        "crps_weight": 1.0,
        "mean_huber_weight": 0.1,
        "beta_jump": 0.0001,
        "sigma_max": 0.2,
    }

    assert {
        key: presets["historical_effective"][key] for key in expected
    } == expected
    assert run_alpharjm.HISTORICAL_EFFECTIVE_PRESET == expected
    assert set(run_alpharjm.PRESETS) == {"default", "historical_effective"}


def test_long_horizon_launcher_matches_reported_universes():
    import run_horizon

    assert run_horizon.LONG_HORIZON_UNIVERSES == frozenset({"csi300", "csi500"})


def test_h20_default_is_not_mutated_by_h42_protocol():
    from benchmark.provider import CONTROLLED_PROTOCOL, get_protocol, set_runtime_horizon

    assert CONTROLLED_PROTOCOL.label_days == 20
    assert get_protocol("csi300").label_days == 20
    protocol = set_runtime_horizon("csi500", 42)
    assert protocol.label_days == 42
    assert protocol.max_future_days == 52
    paper_protocol = json.loads((ROOT / "configs/paper_protocol.json").read_text())
    assert paper_protocol["targets"]["main"]["max_future_days"] == 30
    assert paper_protocol["targets"]["long_horizon"]["max_future_days"] == 52
    assert get_protocol("csi300").label_days == 20
    assert CONTROLLED_PROTOCOL.label_days == 20


def test_h42_tabular_baselines_select_original_single_worker_qlib_guard():
    import run_horizon

    assert run_horizon.qlib_data_loader_workers("lightgbm") == 1
    assert run_horizon.qlib_data_loader_workers("mlp") == 1
    assert run_horizon.qlib_data_loader_workers("neural_sde") is None


def test_h42_tabular_launcher_passes_worker_count_during_qlib_initialization(
    monkeypatch, tmp_path
):
    import benchmark.provider as provider
    import run_horizon

    calls = []
    monkeypatch.setattr(
        provider,
        "resolve_provider",
        lambda explicit, universe: tmp_path,
    )

    def fake_initialize(provider_uri, universe, *, kernels=None):
        calls.append((provider_uri, universe, kernels))
        return {"qlib_kernels": kernels}

    monkeypatch.setattr(provider, "initialize_qlib", fake_initialize)
    assert run_horizon.initialize_qlib_data_loader(
        "lightgbm",
        ["--provider-uri", str(tmp_path)],
        "csi300",
    ) == 1
    assert run_horizon.initialize_qlib_data_loader(
        "mlp",
        ["--provider-uri", str(tmp_path)],
        "csi500",
    ) == 1
    assert calls == [
        (tmp_path, "csi300", 1),
        (tmp_path, "csi500", 1),
    ]


def test_provider_forwards_worker_count_to_qlib_init(monkeypatch, tmp_path):
    import benchmark.provider as provider
    import qlib
    from alphagen_qlib.stock_data import StockData
    from qlib.config import C

    try:
        from src.alphagen_qlib.stock_data import StockData as SrcStockData
    except ImportError:
        SrcStockData = None

    original_signature = provider._INITIALIZED_QLIB_SIGNATURE
    original_stock_flag = StockData._qlib_initialized
    original_src_flag = (
        None if SrcStockData is None else SrcStockData._qlib_initialized
    )
    original_kernels = C.kernels
    calls = []

    def fake_qlib_init(default_conf="client", **kwargs):
        calls.append((default_conf, kwargs.copy()))
        C.kernels = kwargs["kernels"]

    monkeypatch.setattr(qlib, "init", fake_qlib_init)
    try:
        provider._INITIALIZED_QLIB_SIGNATURE = None
        StockData._qlib_initialized = False
        if SrcStockData is not None:
            SrcStockData._qlib_initialized = False

        metadata = provider.initialize_qlib(
            tmp_path,
            "csi300",
            kernels=1,
        )
        assert calls == [
            (
                "client",
                {
                    "provider_uri": str(tmp_path.resolve()),
                    "region": "cn",
                    "kernels": 1,
                },
            )
        ]
        assert metadata["qlib_kernels"] == 1
        assert StockData._qlib_initialized is True
    finally:
        provider._INITIALIZED_QLIB_SIGNATURE = original_signature
        StockData._qlib_initialized = original_stock_flag
        if SrcStockData is not None:
            SrcStockData._qlib_initialized = original_src_flag
        C.kernels = original_kernels


def test_macos_lightgbm_openmp_environment_unifies_runtime(tmp_path):
    from benchmark.runtime_safety import (
        LIGHTGBM_OMP_SENTINEL,
        build_lightgbm_openmp_environment,
    )

    library_dir = tmp_path / "torch" / "lib"
    library_dir.mkdir(parents=True)
    environment = build_lightgbm_openmp_environment(
        {
            "DYLD_LIBRARY_PATH": "/legacy/one:/legacy/two",
            "KMP_DUPLICATE_LIB_OK": "TRUE",
        },
        library_dir,
    )
    assert environment["DYLD_LIBRARY_PATH"].split(":") == [
        str(library_dir.resolve()),
        "/legacy/one",
        "/legacy/two",
    ]
    assert environment[LIGHTGBM_OMP_SENTINEL] == str(library_dir.resolve())
    assert environment["PYTHONUNBUFFERED"] == "1"
    assert "KMP_DUPLICATE_LIB_OK" not in environment


def test_macos_lightgbm_guard_reexecs_before_native_imports(monkeypatch, tmp_path):
    import benchmark.runtime_safety as runtime_safety

    library_dir = (tmp_path / "torch" / "lib").resolve()
    library_dir.mkdir(parents=True)
    captured = {}

    class ReexecObserved(RuntimeError):
        pass

    def fake_execve(executable, argv, environment):
        captured.update(
            executable=executable,
            argv=argv,
            environment=environment,
        )
        raise ReexecObserved

    monkeypatch.setattr(runtime_safety.sys, "platform", "darwin")
    monkeypatch.setattr(
        runtime_safety,
        "torch_openmp_library_dir",
        lambda: library_dir,
    )
    monkeypatch.setattr(runtime_safety.os, "execve", fake_execve)
    monkeypatch.delenv(runtime_safety.LIGHTGBM_OMP_SENTINEL, raising=False)

    with pytest.raises(ReexecObserved):
        runtime_safety.ensure_macos_lightgbm_openmp_runtime()

    assert captured["executable"] == runtime_safety.sys.executable
    assert captured["argv"][0] == runtime_safety.sys.executable
    assert captured["environment"]["DYLD_LIBRARY_PATH"].split(":")[0] == str(
        library_dir
    )


def test_lightgbm_direct_runner_installs_guards_before_native_imports():
    source = (ROOT / "run_lightgbm_local.py").read_text()
    assert source.index("ensure_macos_lightgbm_openmp_runtime()") < source.index(
        "from benchmark.ml_baselines_local import run_ml_baseline"
    )
    assert "initialize_qlib(p,a.universe,kernels=1)" in source


def test_mlp_direct_runner_initializes_one_worker_before_baseline_import(
    monkeypatch, tmp_path
):
    import run_mlp_local

    calls = []

    def fake_initialize(provider_uri, universe, *, kernels=None):
        calls.append((provider_uri, universe, kernels))
        return {"qlib_kernels": kernels}

    monkeypatch.setattr(
        run_mlp_local.provider_config,
        "initialize_qlib",
        fake_initialize,
    )
    assert run_mlp_local.initialize_mlp_qlib(tmp_path, "csi800") == 1
    assert calls == [(tmp_path, "csi800", 1)]

    source = (ROOT / "run_mlp_local.py").read_text()
    assert source.index("from benchmark import bootstrap") < source.index(
        "from benchmark import provider as provider_config"
    )
    assert source.index("active_workers = initialize_mlp_qlib") < source.index(
        "from benchmark.ml_baselines_local import run_ml_baseline"
    )


def test_mlp_direct_runner_bootstraps_bundled_modules_in_fresh_process():
    child_code = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import run_mlp_local; import alphagen_qlib.stock_data"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", child_code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_archive_has_no_generated_experiment_artifacts_or_local_user_paths():
    forbidden_roots = {
        "results",
        "logs",
        "data/cn_data_rolling",
        "official",
        "build",
        "dist",
    }
    assert all(not (ROOT / relative).exists() for relative in forbidden_roots)

    forbidden_suffixes = {
        ".log",
        ".pt",
        ".pth",
        ".ckpt",
        ".pkl",
        ".npy",
        ".png",
        ".pdf",
        ".zip",
        ".tar",
    }
    total_bytes = 0
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        total_bytes += path.stat().st_size
        assert path.suffix.lower() not in forbidden_suffixes
        if path.suffix.lower() in {".py", ".md", ".json", ".txt", ".yml", ".yaml"}:
            text = path.read_text(errors="ignore")
            assert ("/" + "Users" + "/") not in text
            assert ("sayan" + "dhan") not in text.lower()
    assert total_bytes < 100 * 1024 * 1024
