# Market data

Raw Qlib data are intentionally not distributed in this code archive. Place the
exact CN provider at `data/cn_data_rolling/` or pass its location with
`--provider-uri /path/to/cn_data_rolling`.

The validated environment uses Microsoft Qlib commit
`79633dd9506ea689e5400dea0197717b5b3d74b7` (`v0.9.7-32-g79633dd9`, package
version `0.9.8.dev32`). The raw provider is excluded because it exceeds the
supplement size target and may be subject to the terms of its market-data
source. The code can run with another compatible Qlib CN provider, but exact
paper-number reproduction requires the snapshot identified below.

The provider must contain:

- `calendars/day.txt`
- `instruments/csi300.txt`, `csi500.txt`, `csi800.txt`, and `csi1000.txt`
- a `features/` tree of Qlib `*.day.bin` files

The instrument files are date-ranged membership records; the experiments use
the membership active on each date rather than a single current constituent
list. The split is fixed to 2010–2020 training, 2021 validation, and 2022–2024
test. Features are normalized cross-sectionally by the existing AlphaSAGE data
pipeline. MLP, LightGBM, Neural ODE, and Neural SDE additionally standardize
input features using training-set statistics and replace non-finite values with
zero after normalization.

Verify a provider before running:

```bash
python scripts/verify_data.py --provider-uri /path/to/cn_data_rolling --full
```

`--full` hashes all feature binaries and can take several seconds. Expected
hashes are recorded in `EXPECTED_SOURCE_SNAPSHOT.json`.

The snapshot check is intentionally strict: a different calendar, historical
constituent file, or feature binary can change the reported metrics even when
the model code and random seed are unchanged.
