"""
Post-hoc evaluation of saved test-set predictions (no GPU, no retraining).

Reconstructs the exact patient-level split used by src/dataset.py, aligns the
saved test predictions of the 80k BANC model (reports/r_data/exp4_*.csv) and the
10k synthetic model (reports/r_data/exp3_full71k_test_preds.npz) row-by-row,
and computes:
  - image-level and patient-level AUROC / AUPRC
  - patient-level block bootstrap 95% CIs
  - paired bootstrap difference 80k-real vs 10k-synthetic
  - subgroup AUROC (pacemaker/ICD, heart/lung transplant, sex, age band, year)
  - calibration (Brier, ECE, mean predicted vs prevalence)
  - sensitivity at 90% specificity
  - cxr_time_offset diagnostics

Output: reports/analysis/test_prediction_evaluation.json (+ stdout summary)
"""
import os, json, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
META = os.path.join(ROOT, 'data/chexchonet/metadata.csv')
CSV_80K = os.path.join(ROOT, 'reports/r_data/exp4_real2026_multimodal_test_roc.csv')
NPZ_10K = os.path.join(ROOT, 'reports/r_data/exp3_full71k_test_preds.npz')
OUT_DIR = os.path.join(ROOT, 'reports/analysis')
os.makedirs(OUT_DIR, exist_ok=True)

TASKS = ['slvh', 'dlv', 'composite_slvh_dlv']
N_BOOT = 2000
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- split (identical to dataset.py)
df = pd.read_csv(META)
df = df.dropna(subset=['patient_id', 'cxr_filename'] + TASKS)
unique_patients = df['patient_id'].drop_duplicates().values
np.random.seed(42)
np.random.shuffle(unique_patients)
n_total = len(unique_patients)
n_train = int(0.75 * n_total); n_val = int(0.10 * n_total)
train_pts = set(unique_patients[:n_train])
test_pts = set(unique_patients[n_train + n_val:])
train_df = df[df['patient_id'].isin(train_pts)].reset_index(drop=True)
test_df = df[df['patient_id'].isin(test_pts)].reset_index(drop=True)
print(f"Test rows: {len(test_df)}  patients: {test_df.patient_id.nunique()}")

# ---------------------------------------------------------------- load predictions
p80 = pd.read_csv(CSV_80K)
assert len(p80) == len(test_df), (len(p80), len(test_df))
y = test_df[TASKS].values.astype(int)
y80 = np.stack([p80['slvh_true'], p80['dlv_true'], p80['composite_true']], 1).astype(int)
assert (y == y80).all(), "80k CSV rows do not align with reconstructed test split"
P80 = np.stack([p80['slvh_prob'], p80['dlv_prob'], p80['composite_prob']], 1)

d10 = np.load(NPZ_10K)
P10, y10 = d10['preds'], d10['targets'].astype(int)
assert P10.shape == P80.shape and (y10 == y).all(), "10k npz rows do not align"
print("Row alignment verified for both models (labels identical to metadata split).")

pid = test_df['patient_id'].values
uniq, pid_idx = np.unique(pid, return_inverse=True)
n_pat = len(uniq)

# ---------------------------------------------------------------- helpers
def patient_level(y_col, p_col, how='mean'):
    """Aggregate to patient: label = max, prob = mean (default) or max."""
    dfp = pd.DataFrame({'pid': pid_idx, 'y': y_col, 'p': p_col})
    g = dfp.groupby('pid').agg(y=('y', 'max'), p=('p', how))
    return g['y'].values, g['p'].values

def safe_auc(yv, pv):
    if yv.sum() in (0, len(yv)):
        return np.nan
    return roc_auc_score(yv, pv)

def boot_patient(y_col, p_col, stat=safe_auc, n_boot=N_BOOT):
    """Patient-level block bootstrap of an image-level statistic."""
    # precompute per-patient row lists
    order = np.argsort(pid_idx, kind='stable')
    bounds = np.searchsorted(pid_idx[order], np.arange(n_pat + 1))
    rows_by_pat = [order[bounds[i]:bounds[i + 1]] for i in range(n_pat)]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        samp = rng.integers(0, n_pat, n_pat)
        idx = np.concatenate([rows_by_pat[s] for s in samp])
        vals[b] = stat(y_col[idx], p_col[idx])
    vals = vals[~np.isnan(vals)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float(vals.std())

def paired_boot(y_col, p1, p2, n_boot=N_BOOT):
    order = np.argsort(pid_idx, kind='stable')
    bounds = np.searchsorted(pid_idx[order], np.arange(n_pat + 1))
    rows_by_pat = [order[bounds[i]:bounds[i + 1]] for i in range(n_pat)]
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        samp = rng.integers(0, n_pat, n_pat)
        idx = np.concatenate([rows_by_pat[s] for s in samp])
        a1, a2 = safe_auc(y_col[idx], p1[idx]), safe_auc(y_col[idx], p2[idx])
        diffs[b] = a1 - a2
    diffs = diffs[~np.isnan(diffs)]
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(p)

def ece(y_col, p_col, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(p_col, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            e += m.mean() * abs(y_col[m].mean() - p_col[m].mean())
    return float(e)

def sens_at_spec(y_col, p_col, spec=0.90):
    fpr, tpr, _ = roc_curve(y_col, p_col)
    ok = fpr <= (1 - spec)
    return float(tpr[ok].max()) if ok.any() else 0.0

# ---------------------------------------------------------------- main metrics
results = {'n_test_images': int(len(test_df)), 'n_test_patients': int(n_pat), 'n_boot': N_BOOT, 'models': {}}
for name, P in [('banc80k_real', P80), ('synthetic10k', P10)]:
    m = {}
    for t, task in enumerate(TASKS):
        yt, pt = y[:, t], P[:, t]
        lo, hi, sd = boot_patient(yt, pt)
        yp, pp = patient_level(yt, pt, 'mean')
        yp2, pp2 = patient_level(yt, pt, 'max')
        # patient-level AUROC bootstrap: patients are the iid units, resample them directly
        pvals = []
        for b in range(N_BOOT):
            s = rng.integers(0, n_pat, n_pat)
            a = safe_auc(yp[s], pp[s])
            if not np.isnan(a): pvals.append(a)
        plo, phi = float(np.percentile(pvals, 2.5)), float(np.percentile(pvals, 97.5))
        m[task] = {
            'prevalence': float(yt.mean()),
            'auroc_image': float(roc_auc_score(yt, pt)),
            'auroc_image_ci95': [lo, hi], 'auroc_image_se': sd,
            'auprc_image': float(average_precision_score(yt, pt)),
            'auroc_patient_meanprob': float(roc_auc_score(yp, pp)),
            'auroc_patient_meanprob_ci95': [plo, phi],
            'auroc_patient_maxprob': float(roc_auc_score(yp2, pp2)),
            'n_patients_pos': int(yp.sum()),
            'brier': float(brier_score_loss(yt, pt)),
            'ece_10bin': ece(yt, pt),
            'mean_pred_prob': float(pt.mean()),
            'sens_at_spec90': sens_at_spec(yt, pt, 0.90),
            'sens_at_spec80': sens_at_spec(yt, pt, 0.80),
        }
    results['models'][name] = m

# paired comparison
paired = {}
for t, task in enumerate(TASKS):
    d, lo, hi, p = paired_boot(y[:, t], P80[:, t], P10[:, t])
    paired[task] = {'delta_auroc_80k_minus_10k': d, 'ci95': [lo, hi], 'p_value': p}
results['paired_80k_vs_10k'] = paired

# subgroups (80k model)
sub = {}
test_df['age_band'] = pd.cut(test_df['age'], [0, 50, 65, 80, 200], labels=['<50', '50-65', '65-80', '80+'])
for col in ['pacemaker_or_icd', 'heart_transplant', 'lung_transplant', 'sex', 'age_band', 'cxr_year']:
    sub[col] = {}
    for val, g in test_df.groupby(col, observed=True):
        idx = g.index.values
        entry = {'n': int(len(idx))}
        for t, task in enumerate(TASKS):
            entry[task] = {'prevalence': float(y[idx, t].mean()),
                           'auroc_80k': safe_auc(y[idx, t], P80[idx, t]),
                           'auroc_10k': safe_auc(y[idx, t], P10[idx, t])}
        sub[col][str(val)] = entry
results['subgroups'] = sub

# shortcut strength: AUROC of the binary device/transplant flags alone as predictors on the full dataset
flags = {}
for col in ['pacemaker_or_icd', 'heart_transplant', 'lung_transplant']:
    flags[col] = {'fraction': float(df[col].mean()),
                  **{task: {'prev_flag1': float(df.loc[df[col] == 1, task].mean()),
                            'prev_flag0': float(df.loc[df[col] == 0, task].mean()),
                            'auroc_flag_alone': float(roc_auc_score(df[task], df[col]))} for task in TASKS}}
results['confounder_flags_full_dataset'] = flags

# cxr_time_offset diagnostics
days = df['cxr_time_offset'].str.extract(r'(-?\d+) days')[0].astype(float)
results['time_offset'] = {
    'mean_days': float(days.mean()), 'std_days': float(days.std()),
    'min_days': float(days.min()), 'max_days': float(days.max()),
    'frac_negative': float((days < 0).mean()),
    'corr_with_cxr_year': float(np.corrcoef(days, df['cxr_year'])[0, 1]),
    'within_patient_std_mean': float(df.assign(d=days).groupby('patient_id')['d'].std().mean()),
    'frac_abs_gt_365': float((days.abs() > 365).mean()),
}

# training-set normalisation stats (for dataset.py fix)
results['train_stats'] = {'age_mean': float(train_df.age.mean()), 'age_std': float(train_df.age.std()),
                          **{c: {'mean': float(train_df[c].mean()), 'std': float(train_df[c].std())} for c in ['ivsd', 'lvpwd', 'lvidd']},
                          'pos_weight_train': {task: float((1 - train_df[task].mean()) / train_df[task].mean()) for task in TASKS}}

out = os.path.join(OUT_DIR, 'test_prediction_evaluation.json')
json.dump(results, open(out, 'w'), indent=2, default=float)
print(json.dumps({k: results[k] for k in ['models', 'paired_80k_vs_10k', 'confounder_flags_full_dataset', 'time_offset', 'train_stats']}, indent=1, default=float))
print("\nSubgroups (80k / 10k AUROC, composite):")
for col, d in sub.items():
    for val, e in d.items():
        c = e['composite_slvh_dlv']
        print(f"  {col}={val:>6} n={e['n']:5d} prev={c['prevalence']:.3f}  80k={c['auroc_80k']:.4f}  10k={c['auroc_10k']:.4f}")
print(f"\nSaved: {out}")
