"""Focused paired comparison of the frozen-feature probe arms (patient level, BH-corrected)."""
import json, sys, glob, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
T = ['slvh', 'dlv', 'composite_slvh_dlv']; rng = np.random.default_rng(0)

def load(n):
    f = ROOT/'runs'/n/'test_preds.npz'
    if not f.exists(): return None
    z = np.load(f); return {'pid': z['patient'], 'y': z['y'], 'p': z['p']}
def pat(pid, y, p):
    d = pd.DataFrame({'pid': pid, 'y': y, 'p': p}).groupby('pid').agg(y=('y', 'max'), p=('p', 'mean')); return d.y.values, d.p.values
def paired(y, a, b, n=2000):
    N = len(y); d = []
    for _ in range(n):
        s = rng.integers(0, N, N)
        if 0 < y[s].sum() < N: d.append(roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), 2*min((d <= 0).mean(), (d >= 0).mean())
def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); adj = np.empty(n); prev = 1.0
    for r, i in enumerate(o[::-1]): prev = min(prev, p[i]*n/(n-r)); adj[i] = prev
    return adj

runs = {n: load(n) for n in [os.path.basename(d) for d in glob.glob(str(ROOT/'runs/probe_*')) if os.path.isdir(d)]}
runs = {k: v for k, v in runs.items() if v}
def group(prefix): return [k for k in runs if k.startswith(prefix)]

# pool draws/seeds within an arm by averaging predictions (same patients, aligned rows)
def pooled(names):
    P = np.mean([runs[n]['p'] for n in names], 0); r0 = runs[names[0]]; return {'pid': r0['pid'], 'y': r0['y'], 'p': P, 'n': len(names)}
import re
def exact(pattern): return [k for k in runs if re.fullmatch(pattern, k)]
arms = {'none': exact(r'probe_none_s\d'), 'bio': exact(r'probe_bio_s\d'),
        'comp': exact(r'probe_comp_\d'), 'degpres': exact(r'probe_degpres_\d'), 'er': exact(r'probe_er_\d'),
        'bio_retino': exact(r'probe_bio_retino_s\d'), 'bio_scram': exact(r'probe_bio_scram_s\d'),
        'comp_retino': exact(r'probe_comp_\d_retino'),
        'bio_rest': exact(r'probe_bio_s\d_rest'), 'comp_rest': exact(r'probe_comp_\d_rest'),
        'bio_att': exact(r'probe_bio_s\d_att'), 'comp_att': exact(r'probe_comp_\d_att'),
        'nt': exact(r'probe_nt_s\d'), 'nt_shufsign': exact(r'probe_nt_shufsign_s\d'),
        'nt_shufstr': exact(r'probe_nt_shufstr_s\d')}
arms = {k: v for k, v in arms.items() if v}
print('arms:', {k: len(v) for k, v in arms.items()})
print(f"\n{'arm':<12}{'n':>3}{'SLVH':>9}{'DLV':>9}{'COMP':>9}{'mean':>9}   (patient-level, predictions pooled over runs)")
for k, v in arms.items():
    a = pooled(v); s = [roc_auc_score(*pat(a['pid'], a['y'][:, i], a['p'][:, i])) for i in range(3)]
    print(f"{k:<12}{a['n']:>3}{s[0]:>9.4f}{s[1]:>9.4f}{s[2]:>9.4f}{np.mean(s):>9.4f}")

pairs = [('bio', 'none'), ('bio', 'comp'), ('bio', 'degpres'), ('bio', 'er'),
         ('bio_retino', 'bio_scram'), ('bio_retino', 'bio'), ('bio_retino', 'none'), ('bio_retino', 'comp_retino'),
         ('bio_rest', 'comp_rest'), ('bio_rest', 'bio'), ('bio_att', 'comp_att'), ('bio_att', 'bio'),
         ('nt', 'bio'), ('nt', 'none'), ('nt', 'nt_shufsign'), ('nt', 'nt_shufstr')]
recs = []
for a, b in pairs:
    if a not in arms or b not in arms: continue
    A, B = pooled(arms[a]), pooled(arms[b])
    for i, t in enumerate(T):
        y, pa = pat(A['pid'], A['y'][:, i], A['p'][:, i]); _, pb = pat(B['pid'], B['y'][:, i], B['p'][:, i])
        d, lo, hi, p = paired(y, pa, pb); recs.append(dict(A=a, B=b, task=t, delta=d, lo=lo, hi=hi, p=p))
df = pd.DataFrame(recs); df['p_BH'] = bh(df.p.values)
df['verdict'] = np.where(df.p_BH < .05, np.where(df.delta > 0, 'A better', 'B better'), 'no difference')
print('\nPAIRED (patient-level bootstrap, 2000; BH across all rows)')
print(df.assign(delta=df.apply(lambda r: f"{r.delta:+.4f} [{r.lo:+.3f},{r.hi:+.3f}]", axis=1))[['A', 'B', 'task', 'delta', 'p', 'p_BH', 'verdict']].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
df.to_json(ROOT/'reports/analysis/probe_comparison.json', orient='records', indent=2)
