"""
Sensitivity analysis of the matched comparison that counts run-to-run variability. Post hoc: not part of the
pre-specified plan (that analysis is revision_stats.py).

The pre-specified contrast resamples patients around replicate-averaged predictions. Its interval leaves out
training-seed and rewiring-draw variability, and with unequal numbers of runs it compares ensembles of unequal
size. Here:

  estimand   difference of the MEAN SINGLE-RUN patient-level AUROC between two arms (no ensembling)
  variance   paired patient-bootstrap variance of that difference
             + s_pool^2 (1/n_A + 1/n_B), with s_pool the within-arm SD of single-run AUROC pooled over the
               arms of the matched comparison that have at least two runs
  interval   delta +/- t(df_eff) * SE, with Satterthwaite degrees of freedom: the patient component is treated as
             known, the between-run component has the degrees of freedom of s_pool
  verdict    same rule as the plan (margin 0.010): equivalent / different / undetermined

Arms: the matched comparison (N, F, C, D), no graph at the training budget of the graph arms (Nb), the positive
controls (connectome with no route from input to readout; connectome thinned to 30, 10 and 3 per cent of its
connections), and the temporal hold-out (its own test set; single runs, so it borrows s_pool).

Writes reports/analysis/seed_sensitivity.json. With --stopped, the same analysis is restricted to the eight runs
that existed when the queue was stopped on 20 September 2026 and written to seed_sensitivity_stopped_2026-09-20.json.
"""
import itertools, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, t as student_t

ROOT = Path(__file__).resolve().parents[2]; RUNS = ROOT / 'runs'
T = ['slvh', 'dlv', 'composite_slvh_dlv']; MARGIN = 0.010; NB = 2000
MATCHED = {'N': r'v2r_none_s\d', 'F': r'v2r_fly_s\d', 'C': r'v2r_comp_s\d', 'D': r'v2r_degpres_s\d'}
EXTRA = {'Nb': r'v2rb_none_s\d', 'X0': r'v2c_cut_s\d', 'T03': r'v2c_thin03_s\d', 'T10': r'v2c_thin10_s\d', 'T30': r'v2c_thin30_s\d'}
PAIRS = [('F', 'C'), ('F', 'D'), ('F', 'N'), ('C', 'N'), ('D', 'N'),                       # the five planned contrasts
         ('F', 'Nb'), ('C', 'Nb'), ('D', 'Nb'), ('Nb', 'N'),                                 # no graph at the matched budget
         ('T30', 'F'), ('T10', 'F'), ('T03', 'F'), ('X0', 'F')]                              # positive controls against the connectome
STOPPED = ['v2r_none_s0', 'v2r_none_s1', 'v2r_none_s2', 'v2r_fly_s0', 'v2r_fly_s1', 'v2r_comp_s0', 'v2r_comp_s1', 'v2r_degpres_s0']
TEMPORAL = {'tN': r'v2t_none', 'tNb': r'v2tb_none', 'tF': r'v2t_fly', 'tC': r'v2t_comp'}
TEMPORAL_PAIRS = [('tF', 'tC'), ('tF', 'tN'), ('tC', 'tN'), ('tF', 'tNb'), ('tC', 'tNb')]


def auc(y, p):
    """Rank-based AUROC with average ranks for ties; y is 0/1."""
    n1 = y.sum(); n0 = len(y) - n1
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load_arm(pattern):
    """{run: (y[patients, 3], p[patients, 3])} at the patient level (label = max, score = mean)."""
    out = {}
    for d in sorted(RUNS.iterdir()):
        f = d / 'test_preds.npz'
        if re.fullmatch(pattern, d.name) and f.exists() and (d / 'results.json').exists():
            z = np.load(f)
            g = pd.DataFrame(np.c_[z['y'], z['p']]).groupby(z['patient'])
            agg = g.agg({0: 'max', 1: 'max', 2: 'max', 3: 'mean', 4: 'mean', 5: 'mean'}).values
            out[d.name] = (agg[:, :3].astype(int), agg[:, 3:])
    return out


def verdict(lo, hi):
    return 'different' if (lo > 0 or hi < 0) else ('equivalent' if (lo > -MARGIN and hi < MARGIN) else 'undetermined')


def bootstrap(arms, rng):
    """AUROC of every run on NB shared resamples of patients: {arm: array[NB, runs, 3]}."""
    y = next(iter(next(iter(arms.values())).values()))[0]; n_pat = len(y)
    boot = {k: np.empty((NB, len(v), 3)) for k, v in arms.items()}; b = 0
    while b < NB:
        s = rng.integers(0, n_pat, n_pat)
        if not all(0 < y[s, i].sum() < n_pat for i in range(3)): continue
        for k, v in arms.items():
            for r, (yy, pp) in enumerate(v.values()):
                boot[k][b, r] = [auc(yy[s, i], pp[s, i]) for i in range(3)]
        b += 1
    return boot, n_pat


def contrasts(arms, pairs, single, boot, s_pool, df):
    rows = []
    for A, B in pairs:
        if A not in arms or B not in arms: continue
        nA, nB = len(single[A]), len(single[B])
        for i, t in enumerate(T):
            delta = float(single[A][:, i].mean() - single[B][:, i].mean())
            d = boot[A][:, :, i].mean(1) - boot[B][:, :, i].mean(1)
            lo, hi = np.percentile(d, [2.5, 97.5]); se_pat = float(d.std(ddof=1))
            se_seed = float(s_pool[i] * np.sqrt(1 / nA + 1 / nB)); se_tot = float(np.hypot(se_pat, se_seed))
            df_eff = float(df * (se_tot / se_seed) ** 4) if se_seed > 0 else float('inf')       # Satterthwaite
            crit = float(student_t.ppf(0.975, df_eff))
            lo_t, hi_t = delta - crit * se_tot, delta + crit * se_tot
            rows.append(dict(A=A, B=B, task=t, nA=nA, nB=nB, delta=delta,
                             patient_only=dict(lo=float(lo), hi=float(hi), se=se_pat, verdict=verdict(lo, hi)),
                             se_seed=se_seed, se_total=se_tot, df_effective=df_eff, critical_value=crit,
                             seed_inclusive=dict(lo=lo_t, hi=hi_t, verdict=verdict(lo_t, hi_t)),
                             seed_inclusive_normal=dict(lo=delta - 1.96 * se_tot, hi=delta + 1.96 * se_tot),
                             excludes_advantage_of_margin=dict(patient_only=bool(hi < MARGIN), seed_inclusive=bool(hi_t < MARGIN)),
                             excludes_deficit_of_margin=dict(patient_only=bool(lo > -MARGIN), seed_inclusive=bool(lo_t > -MARGIN))))
    return rows


def describe(arms, single):
    return {k: {'runs': list(arms[k]), 'n': len(s), 'single_run_auroc': {t: s[:, i].tolist() for i, t in enumerate(T)},
                'mean_single_run_auroc': {t: float(s[:, i].mean()) for i, t in enumerate(T)},
                'sd': {t: (float(s[:, i].std(ddof=1)) if len(s) > 1 else None) for i, t in enumerate(T)}} for k, s in single.items()}


def main(stopped=False):
    rng = np.random.default_rng(0)
    arms = {k: load_arm(p) for k, p in (MATCHED if stopped else {**MATCHED, **EXTRA}).items()}
    if stopped: arms = {k: {r: v for r, v in a.items() if r in STOPPED} for k, a in arms.items()}
    arms = {k: v for k, v in arms.items() if v}
    single = {k: np.array([[auc(yy[:, i], pp[:, i]) for i in range(3)] for yy, pp in v.values()]) for k, v in arms.items()}
    pool = [single[k] for k in list(MATCHED) + ['Nb'] if k in single and len(single[k]) > 1]       # controls are not pooled
    df = sum(len(s) - 1 for s in pool); s_pool = np.sqrt(sum((len(s) - 1) * s.var(0, ddof=1) for s in pool) / df)
    boot, n_pat = bootstrap(arms, rng)
    out = {'margin': MARGIN, 'n_boot': NB, 'n_patients': int(n_pat), 'arms': describe(arms, single),
           'seed_sd_pooled': {t: float(s_pool[i]) for i, t in enumerate(T)}, 'seed_sd_df': int(df),
           'seed_sd_arms': [k for k in list(MATCHED) + ['Nb'] if k in single and len(single[k]) > 1],
           'contrasts': contrasts(arms, PAIRS, single, boot, s_pool, df), 'equal_size_ensembles': [], 'single_run_pairs': []}

    # equal-size ensembles, only where the two arms differ in the number of runs
    y = next(iter(arms['N'].values()))[0]
    pooled = lambda runs: np.mean([pp for _, pp in runs], 0)
    for G_ in ('F', 'C', 'D'):
        if G_ not in arms or len(arms[G_]) >= len(arms['N']): continue
        pg = pooled(list(arms[G_].values()))
        for combo in itertools.combinations(arms['N'], len(arms[G_])):
            pn = pooled([arms['N'][c] for c in combo])
            for i, t in enumerate(T):
                d = []
                for _ in range(NB):
                    s = rng.integers(0, n_pat, n_pat)
                    if 0 < y[s, i].sum() < n_pat: d.append(auc(y[s, i], pg[s, i]) - auc(y[s, i], pn[s, i]))
                lo, hi = np.percentile(d, [2.5, 97.5])
                out['equal_size_ensembles'].append(dict(A=G_, B='N', N_runs=list(combo), task=t, delta=float(auc(y[:, i], pg[:, i]) - auc(y[:, i], pn[:, i])),
                                                        lo=float(lo), hi=float(hi), verdict=verdict(lo, hi)))
    for A, B in PAIRS[:5]:
        if A in arms and B in arms:
            for (ra, a), (rb, bb) in itertools.product(zip(arms[A], single[A]), zip(arms[B], single[B])):
                out['single_run_pairs'].append(dict(A=ra, B=rb, delta={t: float(a[i] - bb[i]) for i, t in enumerate(T)}))

    # temporal hold-out: its own patients; single runs, so the between-run SD is borrowed from above
    tarms = {} if stopped else {k: load_arm(p) for k, p in TEMPORAL.items()}; tarms = {k: v for k, v in tarms.items() if v}
    if tarms:
        tsingle = {k: np.array([[auc(yy[:, i], pp[:, i]) for i in range(3)] for yy, pp in v.values()]) for k, v in tarms.items()}
        tboot, tn = bootstrap(tarms, rng)
        out['temporal'] = {'n_patients': int(tn), 'arms': describe(tarms, tsingle), 'contrasts': contrasts(tarms, TEMPORAL_PAIRS, tsingle, tboot, s_pool, df),
                           'auroc_ci': {k: {t: [float(x) for x in np.percentile(tboot[k][:, :, i].mean(1), [2.5, 97.5])] for i, t in enumerate(T)} for k in tarms}}

    json.dump(out, open(ROOT / 'reports/analysis' / ('seed_sensitivity_stopped_2026-09-20.json' if stopped else 'seed_sensitivity.json'), 'w'), indent=1)

    print(f"pooled between-run SD (df {df}, arms {out['seed_sd_arms']}): " + ', '.join(f"{t} {s_pool[i]:.4f}" for i, t in enumerate(T)))
    print('arms: ' + '  '.join(f"{k} n={v['n']} {v['mean_single_run_auroc'][T[2]]:.4f}" for k, v in out['arms'].items()))
    print(f"\n{'contrast':<10}{'delta':>8}  {'patient-only 95% CI':<22}{'run-inclusive 95% CI (t, df)':<34}{'verdict':<14}")
    for c in out['contrasts'] + out.get('temporal', {}).get('contrasts', []):
        if c['task'] != T[2]: continue
        po, si = c['patient_only'], c['seed_inclusive']
        print(f"{c['A'] + '-' + c['B']:<10}{c['delta']:>+8.4f}  [{po['lo']:+.4f}, {po['hi']:+.4f}]    [{si['lo']:+.4f}, {si['hi']:+.4f}] ({c['critical_value']:.2f}, {c['df_effective']:.0f})"
              f"{'':<4}{si['verdict']}")


if __name__ == '__main__':
    main(stopped='--stopped' in sys.argv)
