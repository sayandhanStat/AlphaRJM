# Official implementation of AlphaRJM: 

It contains the source and launchers for the experiments reported on
CSI300, CSI500, CSI800, and the CSI1000 appendix. Generated results, model
checkpoints, logs, caches, local virtual environments, and raw market data are
excluded intentionally.

The methods included are MLP, LightGBM, Neural ODE, Neural SDE, AlphaQCM,
AlphaSAGE, and AlphaRJM.

## Environment

Python 3.12 and CPU execution were used. Run every command from the extracted
repository root. The public launchers add the curated AlphaSAGE runtime in
`third_party/alphasage` to Python automatically; do not install that directory
separately and do not set `PYTHONPATH` manually. This directory contains only
the upstream components reached by the reported model launchers, plus the
upstream attribution files.

```bash
cd /path/to/alphaRJM
```

The exact working package set is pinned in `requirements.txt`. Install it and
the local AlphaRJM extension with:

```bash
python -m pip install -r requirements.txt
python -m pip install -e extensions/reward_jump_models --no-deps
```

For a new Conda environment, use:

```bash
conda env create -f environment-macos.yml
conda activate alphasage-rjm
python -m pip install -e extensions/reward_jump_models --no-deps
```

The compatible GFlowNet API is pinned to `torchgfn==1.2.1`; do not upgrade it
to a later API release. The reference macOS environment used Python 3.12.13,
PyTorch 2.13.0, Qlib 0.9.8.dev32, LightGBM 4.7.0, scikit-learn 1.9.0,
NumPy 2.5.1, and pandas 2.3.3.

Before training, run the repository contract tests:

```bash
python -m pytest -q -p no:cacheprovider tests/test_submission_contract.py
python scripts/verify_third_party_integrity.py
python scripts/check_environment.py
```

The last command verifies the pinned environment without requiring market
data. After preparing the provider, pass `--provider-uri` to include its
calendar and universe fingerprint in the check.

On macOS, also confirm that the active PyTorch installation supplies the
OpenMP runtime required by the LightGBM guard:

```bash
python -c 'from benchmark.runtime_safety import torch_openmp_library_dir; print(torch_openmp_library_dir() / "libomp.dylib")'
```

That command must print an existing `torch/lib/libomp.dylib`. MLP and LightGBM
runtime safeguards are automatic. Run them only through `run_mlp_local.py`,
`run_lightgbm_local.py`, or, for H=42, `run_horizon.py`. Do not invoke
`benchmark.ml_baselines_local` directly. Do not manually set
`KMP_DUPLICATE_LIB_OK`, `DYLD_LIBRARY_PATH`,
`ALPHARJM_LIGHTGBM_OMP_RUNTIME`, or Qlib worker variables; the public launchers
install the safe process-local settings before importing the native libraries.

## Data

The raw Qlib provider is not included. Prepare it as described in
`data/README.md`, then verify the exact snapshot:

```bash
python scripts/verify_data.py \
  --provider-uri /path/to/cn_data_rolling \
  --full

python scripts/check_environment.py \
  --provider-uri /path/to/cn_data_rolling \
  --universe csi300
```

Every launcher accepts `--provider-uri`. It may be omitted if the provider is
placed at `data/cn_data_rolling/`.

After data verification, the following optional seed-0 smoke runs check all
seven included launch paths using separate output directories:

```bash
python run_alphasage_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seed 0 --smoke \
  --output-dir results/runtime_smoke/alphasage

python run_alphaqcm_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --smoke \
  --output-dir results/runtime_smoke/alphaqcm

python run_alpharjm.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --smoke \
  --output-dir results/runtime_smoke/alpharjm

python run_mlp_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --smoke \
  --output-dir results/runtime_smoke/mlp

python run_lightgbm_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --smoke \
  --output-dir results/runtime_smoke/lightgbm

python run_neural_ode_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --smoke \
  --output-dir results/runtime_smoke/neural_ode

python run_neural_sde_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --smoke \
  --output-dir results/runtime_smoke/neural_sde
```

`--smoke` shortens feature construction, data, and training. Its metrics are
only a runtime check and are not paper results. Omit `--smoke` for every
reported experiment.

## H=20 main benchmark

H=20 is the default protocol. Use each model's direct launcher and do not pass
`--horizon 20` to `run_horizon.py`; that wrapper intentionally accepts H=42
only.

Use seed 0 for CSI300, CSI500, and CSI800. The commands below show CSI300;
replace `csi300` with the required universe and choose a separate output root.

```bash
python run_mlp_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --output-dir results/csi300/mlp

python run_lightgbm_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --output-dir results/csi300/lightgbm

python run_neural_ode_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --output-dir results/csi300/neural_ode

python run_neural_sde_local.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --output-dir results/csi300/neural_sde

python run_six_models.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --models alphaqcm alphasage --seeds 0 \
  --episodes 10000 --pool-capacity 50 --output-dir results/csi300/formula_models

python run_alpharjm.py --provider-uri /path/to/cn_data_rolling \
  --universe csi300 --seeds 0 --episodes 10000 \
  --pool-capacity 50 --output-dir results/csi300/alpharjm
```

For example, this is a single-seed CSI800 H=20 AlphaRJM run:

```bash
python run_alpharjm.py --preset auto \
  --provider-uri /path/to/cn_data_rolling --universe csi800 --seeds 0 \
  --episodes 10000 --pool-capacity 50 --device cpu \
  --output-dir results/csi800_h20/alpharjm
```

The direct MLP and LightGBM launchers request one Qlib data-loader worker before
feature materialization. This prevents the macOS joblib resource-tracker,
leaked-semaphore, and temporary-folder cleanup failures seen with Qlib's
machine-wide worker default. It changes only loader concurrency; features,
model settings, seeds, and evaluation remain unchanged. LightGBM also uses its
separate macOS OpenMP-runtime guard.

`run_alpharjm.py --preset auto` is the default. It uses the default AlphaRJM
preset for CSI300/CSI500 and the recorded historical-effective fixed preset for
CSI800/CSI1000. The exact values are in `configs/alpharjm_presets.json`.



## H=42 benchmark

`run_horizon.py` applies the 42-session target only inside the launched process;
the H=20 defaults remain unchanged. It also passes the required 52-session
future-data margin explicitly to MLP, LightGBM, Neural ODE, Neural SDE, and the
formula pipelines. The MLP and LightGBM launch paths retain the same
single-worker Qlib safeguard used by their direct launchers. The LightGBM
launcher additionally ensures that LightGBM, PyTorch, and scikit-learn resolve
one shared `libomp.dylib`; this avoids a macOS segmentation fault caused by
mixed Homebrew and package-bundled OpenMP runtimes.
The paper uses H=42 for CSI300 and CSI500. Use
`run_horizon.py` for these experiments; the direct MLP and LightGBM launchers
run H=20. The commands below show CSI500; use CSI300 for the other reported
universe and keep a separate output root.

```bash
python run_horizon.py --model mlp --horizon 42 \
  --provider-uri /path/to/cn_data_rolling --universe csi500 --seeds 0 \
  --output-dir results/csi500_h42/mlp

python run_horizon.py --model lightgbm --horizon 42 \
  --provider-uri /path/to/cn_data_rolling --universe csi500 --seeds 0 \
  --output-dir results/csi500_h42/lightgbm

python run_horizon.py --model neural_ode --horizon 42 \
  --provider-uri /path/to/cn_data_rolling --universe csi500 --seeds 0 \
  --output-dir results/csi500_h42/neural_ode

python run_horizon.py --model neural_sde --horizon 42 \
  --provider-uri /path/to/cn_data_rolling --universe csi500 --seeds 0 \
  --output-dir results/csi500_h42/neural_sde

python run_horizon.py --model alphaqcm --horizon 42 \
  --provider-uri /path/to/cn_data_rolling --universe csi500 --seeds 0 \
  --episodes 10000 --pool-capacity 50 \
  --output-dir results/csi500_h42/alphaqcm

python run_horizon.py --model alphasage --horizon 42 \
  --provider-uri /path/to/cn_data_rolling --universe csi500 --seed 0 \
  --episodes 10000 --pool-capacity 50 \
  --output-dir results/csi500_h42/alphasage

python run_horizon.py --model alpharjm --horizon 42 \
  --provider-uri /path/to/cn_data_rolling --universe csi500 --seeds 0 \
  --episodes 10000 --pool-capacity 50 \
  --output-dir results/csi500_h42/alpharjm
```

Valid `--model` values are `mlp`, `lightgbm`, `neural_ode`, `neural_sde`,
`alphaqcm`, `alphasage`, and `alpharjm`. AlphaSAGE's original
standalone launcher uses `--seed 0`. The other launchers use `--seeds 0`.
All launchers default to seed 0.

## Tables and figures

Generate a table from the seed-0 results.

```bash
python scripts/aggregate_metrics.py --input-root results/csi500 \
  --output-dir results/tables/csi500 --seeds 0
```

```bash
python scripts/plot_cumulative_returns.py --input-root results/csi500 \
  --output-prefix results/figures/csi500_seed0 --seeds 0 --title CSI500
```

See `REPRODUCIBILITY.md` for the complete protocol and metric definitions.
Third-party attribution and the outstanding upstream license-text caveat are
recorded in `THIRD_PARTY_NOTICE.md`.
