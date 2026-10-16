#!/usr/bin/env python3
"""
Performance figure for the replicated no-graph arm of the matched comparison,
which is the arm the paper reports as its baseline.

`src/make_figures.py --only 1` draws the same panels for a single first-round
run. This script pools the replicates of one arm, exactly as the primary
endpoint does (predictions averaged over replicates, then aggregated to the
patient level), so the numbers in the figure are the numbers in the text.

    python3 scripts/make_performance_figure.py
    python3 scripts/make_performance_figure.py --runs v2r_fly_s0 v2r_fly_s1 --out fig_perf_fly
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
import figstyle as fs                                                       # noqa: E402
from make_figures import figure1, TASKS, patient_agg, auc_ci                # noqa: E402
from sklearn.metrics import roc_auc_score                                   # noqa: E402
from paths import RUNS                                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=['v2r_none_s0', 'v2r_none_s1', 'v2r_none_s2'])
    ap.add_argument('--out', default='fig_performance_pooled')
    args = ap.parse_args()

    fs.apply()
    P, PC = [], []
    for r in args.runs:
        z = np.load(RUNS / r / 'test_preds.npz')
        P.append(z['p']); PC.append(z['p_cal'] if 'p_cal' in z else z['p'])
    z0 = np.load(RUNS / args.runs[0] / 'test_preds.npz')
    run = {'name': '+'.join(args.runs), 'pid': z0['patient'], 'y': z0['y'],
           'p': np.mean(P, 0), 'p_cal': np.mean(PC, 0), 'meta': z0['meta'],
           'res': json.load(open(RUNS / args.runs[0] / 'results.json'))}

    summary = {}
    for i, t in enumerate(TASKS):
        y, p = patient_agg(run['pid'], run['y'][:, i], run['p'][:, i])
        a, lo, hi = auc_ci(y, p)
        img = roc_auc_score(run['y'][:, i], run['p'][:, i])
        summary[t] = {'auroc_patient': float(a), 'lo': float(lo), 'hi': float(hi),
                      'auroc_image': float(img)}
        print(f'  {t:22} patient AUROC {a:.4f} [{lo:.4f}, {hi:.4f}]   image {img:.4f}')

    fs.save(figure1(run), args.out)
    json.dump({'runs': args.runs, 'n_runs': len(args.runs), 'patient_auroc': summary},
              open(ROOT / 'reports/figures/publication' / f'{args.out}.json', 'w'), indent=1)
    print(f'Written reports/figures/publication/{args.out}.png / .pdf / .json')


if __name__ == '__main__':
    main()
