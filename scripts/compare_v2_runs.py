"""
Compare finished v2 runs with paired, patient-level statistics.

Replaces scripts/compare_3way_benchmark.py, which read point estimates out of
summary JSONs and declared a hypothesis "statistically" confirmed whenever the
gap exceeded an arbitrary 0.02 — a threshold that sits inside the measured
standard error (0.015-0.018 at image level on this test set).

Here every run's saved per-image predictions are aligned by patient, differences
are bootstrapped at the patient level (patients are the independent unit; the
cohort averages 2.75 images per patient), and the p-values are corrected across
the full set of comparisons with Benjamini-Hochberg.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
RUNS = ROOT / 'runs'
TASKS = ['slvh', 'dlv', 'composite_slvh_dlv']
N_BOOT = 2000


def load_runs():
    out = {}
    for d in sorted(RUNS.iterdir()):
        if not d.name.startswith('v2_'):          # probe_* and head_* arms have their own comparison script
            continue
        f, r = d / 'test_preds.npz', d / 'results.json'
        if f.exists() and r.exists():
            z = np.load(f)
            out[d.name] = {'pid': z['patient'], 'y': z['y'], 'p': z['p'],
                           'res': json.load(open(r))}
    return out


def patient_level(pid, y, p):
    d = pd.DataFrame({'pid': pid, 'y': y, 'p': p}).groupby('pid').agg(y=('y', 'max'), p=('p', 'mean'))
    return d.y.values, d.p.values


def boot_ci(y, p, rng, n_boot=N_BOOT):
    n = len(y); vals = []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        if 0 < y[s].sum() < n:
            vals.append(roc_auc_score(y[s], p[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired(y, pa, pb, rng, n_boot=N_BOOT):
    n = len(y); diffs = []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        if 0 < y[s].sum() < n:
            diffs.append(roc_auc_score(y[s], pa[s]) - roc_auc_score(y[s], pb[s]))
    d = np.array(diffs)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), \
        float(2 * min((d <= 0).mean(), (d >= 0).mean()))


def bh(pvals):
    p = np.asarray(pvals); n = len(p); o = np.argsort(p)
    adj = np.empty(n); prev = 1.0
    for rank, i in enumerate(o[::-1]):
        prev = min(prev, p[i] * n / (n - rank))
        adj[i] = prev
    return adj


def main():
    runs = load_runs()
    if not runs:
        print('No finished runs with test_preds.npz yet.'); return
    rng = np.random.default_rng(0)

    print('=' * 100)
    print('v2 RUNS — patient-level AUROC with 95% CI (patient bootstrap, 2000 resamples)')
    print('=' * 100)
    rows = []
    for name, r in runs.items():
        row = {'run': name, 'params': f"{r['res']['params']:,}",
               'min': f"{r['res']['total_min']:.0f}"}
        for i, t in enumerate(TASKS):
            y, p = patient_level(r['pid'], r['y'][:, i], r['p'][:, i])
            lo, hi = boot_ci(y, p, rng)
            row[t] = f"{roc_auc_score(y, p):.4f} [{lo:.3f},{hi:.3f}]"
        row['MEAN'] = f"{r['res']['test']['mean_auroc_patient']:.4f}"
        rows.append(row)
    print(pd.DataFrame(rows).to_markdown(index=False))

    if len(runs) < 2:
        print('\n(only one run — no pairwise comparison yet)'); return

    print('\n' + '=' * 100)
    print('PAIRED COMPARISONS — patient-level, Benjamini-Hochberg corrected')
    print('=' * 100)
    recs = []
    for a, b in combinations(runs, 2):
        ra, rb = runs[a], runs[b]
        assert (ra['pid'] == rb['pid']).all(), f'{a} and {b} are not row-aligned'
        for i, t in enumerate(TASKS):
            y, pa = patient_level(ra['pid'], ra['y'][:, i], ra['p'][:, i])
            _, pb = patient_level(rb['pid'], rb['y'][:, i], rb['p'][:, i])
            d, lo, hi, pv = paired(y, pa, pb, rng)
            recs.append({'A': a, 'B': b, 'task': t, 'dAUROC': d, 'lo': lo, 'hi': hi, 'p': pv})
    df = pd.DataFrame(recs)
    df['p_BH'] = bh(df['p'].values)
    df['result'] = np.where(df.p_BH < 0.05, np.where(df.dAUROC > 0, 'A better', 'B better'),
                            'no difference')
    df['delta'] = df.apply(lambda r: f"{r.dAUROC:+.4f} [{r.lo:+.3f},{r.hi:+.3f}]", axis=1)
    print(df[['A', 'B', 'task', 'delta', 'p', 'p_BH', 'result']].to_string(
        index=False, float_format=lambda v: f'{v:.3f}'))
    out = ROOT / 'reports/analysis/v2_run_comparison.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({'runs': {k: v['res']['test'] for k, v in runs.items()},
               'paired': df.to_dict('records')}, open(out, 'w'), indent=2, default=float)
    print(f'\nSaved {out}')


if __name__ == '__main__':
    main()
