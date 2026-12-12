"""
Robustness of the equivalence verdicts of the matched comparison. Post hoc, added after the simulated review of
the Patterns version (21 October 2026): it changes no estimate, only the way their uncertainty is computed and the
margin they are judged against.

For every contrast of the run-inclusive analysis (seed_sensitivity.py) and each of the three labels:

  pooled         the interval of seed_sensitivity.py: between-run SD pooled over the arms with at least two runs
  unpooled       Welch form: between-run variance s_A^2/n_A + s_B^2/n_B from each arm's own SD, its degrees of freedom
                 by Welch-Satterthwaite, combined with the patient component (treated as known) as in the pooled form
  hierarchical   percentile bootstrap in which patients (shared by both arms, paired) and runs within each arm are
                 resampled together; like the unpooled form it uses each arm's own spread, but with three runs per
                 arm resampling runs understates their variance by a factor of (n - 1)/n, so it is not conservative
  margins        the verdict of each interval at margins of 0.005, 0.010 (the plan) and 0.020, and the smallest margin
                 at which the interval would be called equivalent (the larger of |lower| and |upper| bound; none if the
                 interval excludes zero)

Also records the per-arm SDs of single-run AUROC and, for the reservoir, the difference between the two synthetic
wirings against the SD of each null family (how large a wiring effect the reservoir registers).

Writes reports/analysis/equivalence_robustness.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]; AN = ROOT / 'reports' / 'analysis'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_sensitivity as S                                                    # noqa: E402

MARGINS = (0.005, 0.010, 0.020)
PAIRS = [('F', 'C'), ('F', 'D'), ('F', 'Nb'), ('C', 'Nb'), ('D', 'Nb')]
ARMS = ['N', 'F', 'C', 'D', 'Nb']


def verdict(lo, hi, m):
    return 'different' if (lo > 0 or hi < 0) else ('equivalent' if (lo > -m and hi < m) else 'undetermined')


def judge(lo, hi):
    return {'lo': float(lo), 'hi': float(hi), 'verdicts': {f'{m:.3f}': verdict(lo, hi, m) for m in MARGINS},
            'smallest_equivalence_margin': (None if (lo > 0 or hi < 0) else float(max(abs(lo), abs(hi))))}


def main():
    rng = np.random.default_rng(1)
    arms = {k: S.load_arm(S.MATCHED[k] if k in S.MATCHED else S.EXTRA[k]) for k in ARMS}
    single = {k: np.array([[S.auc(yy[:, i], pp[:, i]) for i in range(3)] for yy, pp in v.values()]) for k, v in arms.items()}
    boot, n_pat = S.bootstrap(arms, rng)                                         # [NB, runs, 3] on shared patient resamples
    ss = json.load(open(AN / 'seed_sensitivity.json'))
    pooled = {(c['A'], c['B'], c['task']): c for c in ss['contrasts']}

    out = {'margins': list(MARGINS), 'n_boot': S.NB, 'n_patients': int(n_pat),
           'arm_sd': {k: {t: float(single[k][:, i].std(ddof=1)) for i, t in enumerate(S.T)} for k in ARMS},
           'arm_runs': {k: len(single[k]) for k in ARMS},
           'pooled_sd': ss['seed_sd_pooled'], 'pooled_df': ss['seed_sd_df'], 'contrasts': []}
    for A, B in PAIRS:
        nA, nB = len(single[A]), len(single[B])
        for i, t in enumerate(S.T):
            delta = float(single[A][:, i].mean() - single[B][:, i].mean())
            d_pat = boot[A][:, :, i].mean(1) - boot[B][:, :, i].mean(1); se_pat = float(d_pat.std(ddof=1))
            # unpooled (Welch)
            vA, vB = single[A][:, i].var(ddof=1) / nA, single[B][:, i].var(ddof=1) / nB
            se_seed = float(np.sqrt(vA + vB)); df_seed = float((vA + vB) ** 2 / (vA ** 2 / (nA - 1) + vB ** 2 / (nB - 1)))
            se_tot = float(np.hypot(se_pat, se_seed)); df_eff = float(df_seed * (se_tot / se_seed) ** 4)
            crit = float(student_t.ppf(0.975, df_eff))
            # hierarchical: runs resampled within arm on each shared patient resample
            ia = rng.integers(0, nA, (S.NB, nA)); ib = rng.integers(0, nB, (S.NB, nB)); rows = np.arange(S.NB)[:, None]
            d_h = boot[A][rows, ia, i].mean(1) - boot[B][rows, ib, i].mean(1)
            p = pooled[(A, B, t)]['seed_inclusive']
            out['contrasts'].append(dict(
                A=A, B=B, task=t, delta=delta, se_patient=se_pat,
                pooled=dict(**judge(p['lo'], p['hi']), se_seed=pooled[(A, B, t)]['se_seed'], df=pooled[(A, B, t)]['df_effective'],
                            critical_value=pooled[(A, B, t)]['critical_value']),
                unpooled=dict(**judge(delta - crit * se_tot, delta + crit * se_tot), se_seed=se_seed, df_seed=df_seed,
                              df=df_eff, critical_value=crit),
                hierarchical=judge(*np.percentile(d_h, [2.5, 97.5]))))

    # reservoir: size of the wiring effect it registers, against the spread of each null family
    rv = json.load(open(AN / 'reservoir_revision.json')); rrow = {r['graph']: r for r in rv['rows']}
    syn = rrow['control_scattered_rf']['comp'] - rrow['control_local_rf']['comp']
    sds = {f: rv['summary'][f'comp|{f}']['null_sd'] for f in ('comp', 'degpres', 'er')}
    out['reservoir'] = {'synthetic_difference': float(syn), 'null_sd': sds,
                        'synthetic_over_null_sd': {f: float(syn / s) for f, s in sds.items()}}

    json.dump(out, open(AN / 'equivalence_robustness.json', 'w'), indent=1)

    print('per-arm SD of single-run composite AUROC: ' + ', '.join(f"{k} {out['arm_sd'][k][S.T[2]]:.4f}" for k in ARMS)
          + f"  (pooled {out['pooled_sd'][S.T[2]]:.4f}, df {out['pooled_df']})")
    print(f"\n{'contrast':<8}{'task':<20}{'delta':>8}  {'pooled':<20}{'unpooled (df)':<28}{'hierarchical':<20}  smallest margin p/u/h")
    for c in out['contrasts']:
        f = lambda r: f"[{r['lo']:+.4f}, {r['hi']:+.4f}]"
        sm = lambda r: '—' if r['smallest_equivalence_margin'] is None else f"{r['smallest_equivalence_margin']:.4f}"
        print(f"{c['A'] + '-' + c['B']:<8}{c['task']:<20}{c['delta']:>+8.4f}  {f(c['pooled']):<20}{f(c['unpooled'])} ({c['unpooled']['df']:4.1f}) "
              f"{f(c['hierarchical']):<20}  {sm(c['pooled'])}/{sm(c['unpooled'])}/{sm(c['hierarchical'])}")
    r = out['reservoir']
    print(f"\nreservoir synthetic difference {r['synthetic_difference']:.4f}; null SD " + ', '.join(f"{k} {v:.4f}" for k, v in r['null_sd'].items())
          + '; ratio ' + ', '.join(f"{k} {v:.1f}" for k, v in r['synthetic_over_null_sd'].items()))


if __name__ == '__main__':
    main()
