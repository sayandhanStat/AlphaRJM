# Reproducibility protocol

## Reference environment and data availability

The validated CPU environment uses Python 3.12.13 and the exact package pins
in `requirements.txt`. In particular, Qlib is fixed to Microsoft Qlib commit
`79633dd9506ea689e5400dea0197717b5b3d74b7`, and the compatible GFlowNet API is
fixed to `torchgfn==1.2.1`. Run `python scripts/check_environment.py` before an
experiment.

Raw Qlib market data are not included in the supplementary archive because of
size and source-license constraints. The expected calendar, historical
universe-membership files, and complete feature-tree hashes are committed in
`data/EXPECTED_SOURCE_SNAPSHOT.json`. Run `python scripts/verify_data.py
--provider-uri /path/to/cn_data_rolling --full` before claiming exact numerical
reproduction. A different compatible provider may execute successfully but is
not expected to reproduce the paper numbers exactly.

## Split, target, and universe membership

All methods use the same chronological split: 2010-01-01–2020-12-31 for
training, 2021-01-01–2021-12-31 for validation, and
2022-01-01–2024-12-31 for testing. The main target is the 20-session forward
close-to-close return, `Ref(CLOSE,-20)/CLOSE-1`. The long-horizon study on
CSI300 and CSI500 changes only this target to 42 sessions and increases the
future-data context from 30 to 52 sessions.

CSI membership is read from date-ranged Qlib instrument files. Consequently,
the active cross-section can change over time and is not reconstructed from a
present-day constituent list. Expected calendar, membership, and feature-tree
hashes are in `data/EXPECTED_SOURCE_SNAPSHOT.json`.


## AlphaRJM presets

CSI300 and CSI500 use the source defaults. CSI800 H=20 and CSI1000 H=20 use the
same `historical_effective` model preset: learning rate
`1.4420143547184033e-4`, weight decay `2.1435095535798564e-6`, critic width 32,
32 particles, 4 integration steps, CRPS weight `1.0`, mean-Huber weight `0.1`,
jump weight `1e-4`, and `sigma_max=0.20`. The preset is explicit in
`configs/alpharjm_presets.json` and is installed only in memory.
