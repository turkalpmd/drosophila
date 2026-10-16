"""
Pre-specified analysis for the revision (manuscript/analysis_plan/revision_analysis_plan_2026-09-19.md).
Written before the runs; reports whatever replicates exist and says how many.
Primary endpoint: composite, patient level, seed-averaged predictions.
Equivalence margin 0.010; BH across the five primary contrasts, separately across the secondary ones.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; RUNS = ROOT / 'runs'
T = ['slvh', 'dlv', 'composite_slvh_dlv']; MARGIN = 0.010; NB = 2000

def load(n):
    f = RUNS / n / 'test_preds.npz'
    if not (f.exists() and (RUNS / n / 'results.json').exists()): return None
    z = np.load(f); return dict(pid=z['patient'], y=z['y'], p=z['p'])
def pat(pid, y, p):
    d = pd.DataFrame({'pid': pid, 'y': y, 'p': p}).groupby('pid').agg(y=('y', 'max'), p=('p', 'mean')); return d.y.values, d.p.values
def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); prev = 1.0
    for r, i in enumerate(o[::-1]): prev = min(prev, p[i] * n / (n - r)); adj[i] = prev
    return adj

def arm(pattern):
    runs = {}
    for d in sorted(RUNS.iterdir()):
        if re.fullmatch(pattern, d.name):
            r = load(d.name)
            if r: runs[d.name] = r
    return runs

def pooled(runs):
    r0 = next(iter(runs.values())); return dict(pid=r0['pid'], y=r0['y'], p=np.mean([r['p'] for r in runs.values()], 0))

def contrast(A, B, i, rng):
    y, pa = pat(A['pid'], A['y'][:, i], A['p'][:, i]); _, pb = pat(B['pid'], B['y'][:, i], B['p'][:, i]); N = len(y); d = []
    for _ in range(NB):
        s = rng.integers(0, N, N)
        if 0 < y[s].sum() < N: d.append(roc_auc_score(y[s], pa[s]) - roc_auc_score(y[s], pb[s]))
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5]); p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    verdict = 'different' if (lo > 0 or hi < 0) else ('equivalent' if (lo > -MARGIN and hi < MARGIN) else 'inconclusive')
    return dict(delta=float(roc_auc_score(y, pa) - roc_auc_score(y, pb)), lo=float(lo), hi=float(hi), p=float(max(p, 1 / NB)), verdict=verdict)

def block(title, arms, pairs, out):
    arms = {k: v for k, v in arms.items() if v}
    print('\n' + '=' * 96 + f'\n{title}\n' + '=' * 96)
    if not arms: print('  (no finished runs yet)'); return
    rng = np.random.default_rng(0); res = {'arms': {}, 'primary': [], 'secondary': []}
    print(f"{'arm':<6}{'n':>3}  {'single-run composite AUROC (sd)':<40}{'pooled SLVH':>12}{'DLV':>8}{'COMP':>8}{'mean':>8}")
    for k, runs in arms.items():
        single = [roc_auc_score(*pat(r['pid'], r['y'][:, 2], r['p'][:, 2])) for r in runs.values()]
        P = pooled(runs); a = [roc_auc_score(*pat(P['pid'], P['y'][:, i], P['p'][:, i])) for i in range(3)]
        sd = f"{np.std(single, ddof=1):.4f}" if len(single) > 1 else 'n/a'
        print(f"{k:<6}{len(runs):>3}  {', '.join(f'{x:.4f}' for x in single) + '  (sd ' + sd + ')':<40}{a[0]:>12.4f}{a[1]:>8.4f}{a[2]:>8.4f}{np.mean(a):>8.4f}")
        res['arms'][k] = dict(n=len(runs), runs=list(runs), single_composite=single, pooled=a)
    for a, b in pairs:
        if a in arms and b in arms:
            A, B = pooled(arms[a]), pooled(arms[b])
            res['primary'].append(dict(A=a, B=b, **contrast(A, B, 2, rng)))
            for i in (0, 1): res['secondary'].append(dict(A=a, B=b, task=T[i], **contrast(A, B, i, rng)))
    for key, lab in (('primary', 'PRIMARY (composite)'), ('secondary', 'SECONDARY (SLVH, DLV)')):
        if not res[key]: continue
        adj = bh([r['p'] for r in res[key]])
        print(f"\n  {lab}: paired patient bootstrap, {NB} resamples; equivalence margin +/-{MARGIN}")
        for r, q in zip(res[key], adj):
            r['p_BH'] = float(q)
            print(f"    {r['A']} - {r['B']:<3}{r.get('task', ''):<6} {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  p={r['p']:.4f}  p_BH={q:.4f}  -> {r['verdict']}")
    out[title] = res

out = {}
PAIRS = [('F', 'C'), ('F', 'D'), ('F', 'N'), ('C', 'N'), ('D', 'N')]
block('MATCHED COMPARISON (no per-neuron embedding; ~7.3M parameters in every arm)',
      {'N': arm(r'v2r_none_s\d'), 'F': arm(r'v2r_fly_s\d'), 'C': arm(r'v2r_comp_s\d'), 'D': arm(r'v2r_degpres_s\d')}, PAIRS, out)
block('TEMPORAL HOLD-OUT (train <= 2015, test 2016-2018; never used during development)',
      {'N': arm(r'v2t_none'), 'F': arm(r'v2t_fly'), 'C': arm(r'v2t_comp')}, [('F', 'C'), ('F', 'N'), ('C', 'N')], out)
block('WITH PER-NEURON EMBEDDING (17.6M parameters; secondary)',
      {'N': arm(r'v2r_none_s\d'), 'F': arm(r'v2_dn121_banc|v2e_fly_s\d'), 'D': arm(r'v2_dn121_random|v2e_degpres_s\d')},
      [('F', 'D'), ('F', 'N'), ('D', 'N')], out)
json.dump(out, open(ROOT / 'reports/analysis/revision_stats.json', 'w'), indent=1, default=float)
