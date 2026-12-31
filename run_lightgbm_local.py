#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path

from benchmark.runtime_safety import ensure_macos_lightgbm_openmp_runtime

ensure_macos_lightgbm_openmp_runtime()

from benchmark.provider import initialize_qlib, resolve_provider
from benchmark.ml_baselines_local import run_ml_baseline

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--provider-uri'); ap.add_argument('--universe',choices=['csi300','csi500','csi800','csi1000'],default='csi300'); ap.add_argument('--seeds',nargs='+',type=int,default=[0]); ap.add_argument('--output-dir',type=Path); ap.add_argument('--smoke',action='store_true'); a=ap.parse_args()
    if a.output_dir is None: a.output_dir=Path('results/lightgbm_local') if a.universe=='csi300' else Path('results/csi500_lightgbm_local')
    p=resolve_provider(a.provider_uri,a.universe)
    initialize_qlib(p,a.universe,kernels=1)
    for s in a.seeds:
        r=run_ml_baseline('lightgbm',p,s,a.output_dir/f'seed_{s}',smoke=a.smoke,universe=a.universe); print(json.dumps(r,indent=2))
if __name__=='__main__': main()
