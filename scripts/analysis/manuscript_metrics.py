"""
Descriptive metrics the manuscript reports for the arms of the matched comparison, all from the
replicate-averaged predictions the primary endpoint uses (and single-run means next to them):

  * AUPRC (patient and image level) with prevalence, patient-bootstrap intervals
  * bootstrap standard error of a single patient-level AUROC
  * calibration at the image level: Brier raw / after isotonic recalibration fitted on the pooled
    validation predictions / of a prevalence forecast; logistic recalibration slope and intercept
  * subgroup AUROC (sex, age, devices and transplants) for the composite
  * operating point chosen on validation (Youden), then sensitivity, specificity, PPV, NPV, F1 on test
  * mean absolute error of the three predicted measurements (cm, patient level), a continuous endpoint that
    does not depend on a threshold. Single runs differ in the bias of the predicted mean, so the estimand is the
    mean single-run error and contrasts add the between-run variance to the paired patient-bootstrap variance
    (pooled within-arm SD, Satterthwaite t), as scripts/analysis/seed_sensitivity.py does for AUROC

Writes reports/analysis/manuscript_metrics.json.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]; RUNS = ROOT / 'runs'
sys.path.insert(0, str(ROOT / 'src'))
T = ['slvh', 'dlv', 'composite_slvh_dlv']; NB = 2000
ARMS = {'N': r'v2r_none_s\d', 'Nb': r'v2rb_none_s\d', 'F': r'v2r_fly_s\d', 'C': r'v2r_comp_s\d', 'D': r'v2r_degpres_s\d',
        'X0': r'v2c_cut_s\d', 'T03': r'v2c_thin03_s\d', 'T10': r'v2c_thin10_s\d', 'T30': r'v2c_thin30_s\d'}
MAE_PAIRS = [('F', 'C'), ('F', 'D'), ('F', 'Nb'), ('C', 'Nb'), ('D', 'Nb'), ('F', 'N'), ('T30', 'F'), ('T10', 'F'), ('T03', 'F'), ('X0', 'F')]
MEAS = ['ivsd', 'lvpwd', 'lvidd']; POOL = ['N', 'Nb', 'F', 'C', 'D']                # arms whose between-run SD is pooled (controls are not)
# meta columns written by experiments/train_v2.py: patient, pacemaker/ICD, heart tx, lung tx, year, male, age


def runs_of(pattern):
    return [d.name for d in sorted(RUNS.iterdir())
            if re.fullmatch(pattern, d.name) and (d / 'test_preds.npz').exists() and (d / 'results.json').exists()]


def pat(pid, y, p):
    d = pd.DataFrame({'pid': pid, 'y': y, 'p': p}).groupby('pid').agg(y=('y', 'max'), p=('p', 'mean'))
    return d.y.values, d.p.values


def boot(fn, y, p, rng, nb=NB):
    n = len(y); v = []
    while len(v) < nb:
        s = rng.integers(0, n, n)
        if 0 < y[s].sum() < n: v.append(fn(y[s], p[s]))
    v = np.array(v)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(v.std(ddof=1))


def measured_cm():
    """Measured IVSd, LVPWd, LVIDd of the test radiographs, in the row order of test_preds.npz."""
    from paths import METADATA
    from dataset_v2 import patient_split, BIN_COLS, CONT_COLS
    df = pd.read_csv(METADATA).dropna(subset=['patient_id', 'cxr_filename'] + BIN_COLS + CONT_COLS)
    te = df[df.patient_id.isin(patient_split(df)[2])]
    return te[CONT_COLS].values.astype(float), te[BIN_COLS].values.astype(float)


def main():
    rng = np.random.default_rng(0); out = {'n_boot': NB, 'arms': {}}
    meas, ybin = measured_cm(); abs_err, run_mae = {}, {}
    for arm, pattern in ARMS.items():
        names = runs_of(pattern)
        if not names: continue
        te = [np.load(RUNS / n / 'test_preds.npz') for n in names]; va = [np.load(RUNS / n / 'val_preds.npz') for n in names]
        pid, y, meta = te[0]['patient'], te[0]['y'], te[0]['meta']
        p = np.mean([z['p'] for z in te], 0); pv = np.mean([z['p'] for z in va], 0); yv, pidv = va[0]['y'], va[0]['patient']
        A = {'runs': names, 'n_runs': len(names), 'n_images': int(len(y)), 'n_patients': int(len(np.unique(pid))), 'tasks': {}}
        assert (ybin == y).all(), 'test rows are not in the order of the metadata split'
        st = json.load(open(RUNS / names[0] / 'config.json'))['train_stats']
        sd_, mean_ = np.array([st[c]['std'] for c in MEAS]), np.array([st[c]['mean'] for c in MEAS])
        cm = [z['mu'] * sd_ + mean_ for z in te]                                             # predicted measurements of every run, cm
        per_run = np.stack([pd.DataFrame(np.abs(m - meas)).groupby(pid).mean().values for m in cm])       # [runs, patients, 3] absolute error
        bias = np.stack([pd.DataFrame(m - meas).groupby(pid).mean().values.mean(0) for m in cm])          # [runs, 3] signed error
        e = per_run.mean(0); abs_err[arm] = e; run_mae[arm] = per_run.mean(1); A['mae_cm'] = {}
        ens = pd.DataFrame(np.abs(np.mean(cm, 0) - meas)).groupby(pid).mean().values.mean(0)
        for j, c in enumerate(MEAS):
            b = [e[rng.integers(0, len(e), len(e)), j].mean() for _ in range(1000)]
            A['mae_cm'][c] = {'mae': float(e[:, j].mean()), 'lo': float(np.percentile(b, 2.5)), 'hi': float(np.percentile(b, 97.5)), 'estimand': 'mean of single runs',
                              'single_run': run_mae[arm][:, j].tolist(), 'single_run_bias': bias[:, j].tolist(), 'replicate_averaged_prediction': float(ens[j])}
        for i, t in enumerate(T):
            yp, pp = pat(pid, y[:, i], p[:, i])
            lo, hi, se = boot(roc_auc_score, yp, pp, rng)
            plo, phi, _ = boot(average_precision_score, yp, pp, rng)
            single_auprc = [float(average_precision_score(*pat(pid, y[:, i], z['p'][:, i]))) for z in te]
            # calibration, image level, as in the trainer; isotonic refitted on the pooled validation predictions
            iso = IsotonicRegression(out_of_bounds='clip').fit(pv[:, i], yv[:, i]); pc = iso.predict(p[:, i])
            q = np.clip(p[:, i], 1e-4, 1 - 1e-4)
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(q / (1 - q)).reshape(-1, 1), y[:, i])
            prev = float(y[:, i].mean())
            # operating point: Youden index on validation patients, applied to test patients
            yvp, pvp = pat(pidv, yv[:, i], pv[:, i]); fpr, tpr, thr = roc_curve(yvp, pvp); cut = float(thr[np.argmax(tpr - fpr)])
            pred = pp >= cut; tp = int((pred & (yp == 1)).sum()); fp = int((pred & (yp == 0)).sum())
            fn = int((~pred & (yp == 1)).sum()); tn = int((~pred & (yp == 0)).sum())
            A['tasks'][t] = {
                'auroc_patient': float(roc_auc_score(yp, pp)), 'auroc_patient_lo': lo, 'auroc_patient_hi': hi, 'auroc_patient_boot_se': se,
                'auroc_image': float(roc_auc_score(y[:, i], p[:, i])),
                'auprc_patient': float(average_precision_score(yp, pp)), 'auprc_patient_lo': plo, 'auprc_patient_hi': phi,
                'auprc_image': float(average_precision_score(y[:, i], p[:, i])),
                'auprc_patient_single_run_mean': float(np.mean(single_auprc)),
                'prevalence_patient': float(yp.mean()), 'prevalence_image': prev,
                'calibration_image': {'brier_raw': float(np.mean((p[:, i] - y[:, i]) ** 2)), 'brier_isotonic': float(np.mean((pc - y[:, i]) ** 2)),
                                      'brier_prevalence_forecast': prev * (1 - prev), 'slope': float(lr.coef_[0, 0]), 'intercept': float(lr.intercept_[0]),
                                      'mean_predicted_raw': float(p[:, i].mean()), 'mean_predicted_isotonic': float(pc.mean()), 'observed': prev},
                'operating_point': {'rule': 'Youden index on validation patients', 'threshold': cut, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                                    'sensitivity': tp / (tp + fn), 'specificity': tn / (tn + fp), 'ppv': tp / max(tp + fp, 1),
                                    'npv': tn / max(tn + fn, 1), 'f1': 2 * tp / max(2 * tp + fp + fn, 1)}}
        # subgroups, composite
        age, male, pace, htx, ltx = meta[:, 6], meta[:, 5], meta[:, 1], meta[:, 2], meta[:, 3]
        groups = [('Overall', np.ones(len(y), bool)), ('Female', male == 0), ('Male', male == 1), ('Age < 50 years', age < 50),
                  ('Age 50–64', (age >= 50) & (age < 65)), ('Age 65–79', (age >= 65) & (age < 80)), ('Age ≥ 80', age >= 80),
                  ('No pacemaker or defibrillator', pace == 0), ('Pacemaker or defibrillator', pace == 1),
                  ('Heart transplant', htx == 1), ('Lung transplant', ltx == 1), ('No device or transplant', (pace == 0) & (htx == 0) & (ltx == 0))]
        A['subgroups_composite'] = []
        for name, m in groups:
            yp, pp = pat(pid[m], y[m, 2], p[m, 2])
            if 0 < yp.sum() < len(yp):
                lo, hi, _ = boot(roc_auc_score, yp, pp, rng, 1000)
                A['subgroups_composite'].append({'subgroup': name, 'patients': int(len(yp)), 'prevalence': float(yp.mean()),
                                                 'auroc': float(roc_auc_score(yp, pp)), 'lo': lo, 'hi': hi})
        out['arms'][arm] = A
        tt = A['tasks']
        print(f"{arm} ({len(names)} runs)  " + '  '.join(
            f"{t[:9]}: AUROC {tt[t]['auroc_patient']:.3f} (SE {tt[t]['auroc_patient_boot_se']:.3f}) AUPRC {tt[t]['auprc_patient']:.3f} [prev {tt[t]['prevalence_patient']:.3f}]" for t in T))
    pool = [run_mae[a] for a in POOL if a in run_mae and len(run_mae[a]) > 1]; df = sum(len(x) - 1 for x in pool)
    s_pool = np.sqrt(sum((len(x) - 1) * x.var(0, ddof=1) for x in pool) / df)
    out['mae_run_sd_pooled'] = {c: float(s_pool[j]) for j, c in enumerate(MEAS)}; out['mae_run_sd_df'] = int(df)
    out['mae_contrasts'] = []
    for a, b in MAE_PAIRS:
        if a in abs_err and b in abs_err:
            n = len(abs_err[a]); d = abs_err[a] - abs_err[b]; row = {'A': a, 'B': b}
            bs = np.array([d[rng.integers(0, n, n)].mean(0) for _ in range(NB)])
            for j, c in enumerate(MEAS):
                delta = float(d[:, j].mean()); se_pat = float(bs[:, j].std(ddof=1))
                se_run = float(s_pool[j] * np.sqrt(1 / len(run_mae[a]) + 1 / len(run_mae[b]))); se = float(np.hypot(se_pat, se_run))
                dfe = float(df * (se / se_run) ** 4); crit = float(student_t.ppf(0.975, dfe))
                row[c] = {'delta': delta, 'lo': delta - crit * se, 'hi': delta + crit * se, 'critical_value': crit, 'df_effective': dfe,
                          'patient_only': {'lo': float(np.percentile(bs[:, j], 2.5)), 'hi': float(np.percentile(bs[:, j], 97.5))}}
            out['mae_contrasts'].append(row)
    json.dump(out, open(ROOT / 'reports/analysis/manuscript_metrics.json', 'w'), indent=1)
    print('\nmean absolute error (cm), patient level, mean of single runs: ' + '  '.join(f"{k}: " + '/'.join(f"{v['mae_cm'][c]['mae']:.3f}" for c in MEAS) for k, v in out['arms'].items()))
    print(f"  pooled between-run SD (df {df}): " + ' / '.join(f'{x:.4f}' for x in s_pool))
    for r in out['mae_contrasts']:
        print(f"  {r['A'] + '-' + r['B']:<7}" + '  '.join(f"{c} {r[c]['delta']:+.3f} [{r[c]['lo']:+.3f}, {r[c]['hi']:+.3f}]" for c in MEAS))
    N = out['arms']['N']
    print('\nno-graph arm, calibration (image level):')
    for t in T:
        c = N['tasks'][t]['calibration_image']
        print(f"  {t:<20} Brier raw {c['brier_raw']:.3f} | isotonic {c['brier_isotonic']:.3f} | prevalence forecast {c['brier_prevalence_forecast']:.3f} | slope {c['slope']:.2f} | mean pred {c['mean_predicted_raw']:.3f} vs {c['observed']:.3f}")
    print('subgroups (composite), no graph vs fly vs compartment:')
    for k in range(len(N['subgroups_composite'])):
        row = [out['arms'][a]['subgroups_composite'][k] for a in ('N', 'F', 'C')]
        print(f"  {row[0]['subgroup']:<32}{row[0]['patients']:>6}  " + '  '.join(f"{r['auroc']:.3f}" for r in row))


if __name__ == '__main__':
    main()
