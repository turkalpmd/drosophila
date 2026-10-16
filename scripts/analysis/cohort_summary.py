"""
Cohort description for the manuscript, computed with the trainer's own split (src/dataset_v2.patient_split):
images and patients per split, prevalence of each label at the image and patient level, age and sex, images
per patient, device and transplant flags, how close positives sit to the guideline thresholds, the correlation
between the two wall-thickness measurements, and how often a patient's label differs between radiographs.

Writes reports/analysis/cohort_summary.json. Aggregates only; no patient-level value is written.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from paths import METADATA                                                               # noqa: E402
from dataset_v2 import patient_split, BIN_COLS, CONT_COLS, META_FLAGS, THRESHOLDS      # noqa: E402


def describe(d):
    pat = d.groupby('patient_id')[BIN_COLS].max()
    return {'images': int(len(d)), 'patients': int(d.patient_id.nunique()),
            'prevalence_image': {c: float(d[c].mean()) for c in BIN_COLS},
            'prevalence_patient': {c: float(pat[c].mean()) for c in BIN_COLS},
            'positive_patients': {c: int(pat[c].sum()) for c in BIN_COLS},
            'age_mean': float(d.age.mean()), 'age_sd': float(d.age.std()), 'female_fraction_images': float((d.sex == 'F').mean()),
            'flags_image_fraction': {f: float(d[f].mean()) for f in META_FLAGS},
            'cxr_year_min': int(d.cxr_year.min()), 'cxr_year_max': int(d.cxr_year.max())}


def main():
    raw = pd.read_csv(METADATA); df = raw.dropna(subset=['patient_id', 'cxr_filename'] + BIN_COLS + CONT_COLS)
    tr, va, te = patient_split(df)
    parts = {'all': df, 'train': df[df.patient_id.isin(tr)], 'validation': df[df.patient_id.isin(va)], 'test': df[df.patient_id.isin(te)]}
    out = {k: describe(v) for k, v in parts.items()}
    out['exclusions'] = {'radiographs_in_release': int(len(raw)), 'radiographs_with_a_missing_label_or_measurement': int(len(raw) - len(df)),
                         'radiographs_with_missing_age_or_sex': int(raw[['age', 'sex']].isna().any(axis=1).sum()), 'radiographs_analysed': int(len(df))}
    # the temporal hold-out of train_v2.py --temporal-holdout
    t_tr = df[df.cxr_year <= 2015]; rest = df[df.cxr_year >= 2016]; t_tr = t_tr[~t_tr.patient_id.isin(set(rest.patient_id))]
    va_pat = set(rest.patient_id.drop_duplicates().sample(frac=0.25, random_state=42)); t_va, t_te = rest[rest.patient_id.isin(va_pat)], rest[~rest.patient_id.isin(va_pat)]
    out['temporal'] = {'train': describe(t_tr), 'validation': describe(t_va), 'test': describe(t_te),
                       'patients_dropped_from_training_because_also_imaged_later': int(df[df.cxr_year <= 2015].patient_id.nunique() - t_tr.patient_id.nunique())}
    out['split'] = {'rule': 'patients shuffled once (seed 42), 75% / 10% / 15%', 'official_split_in_release': bool('split' in df.columns),
                    'disjoint': bool(not (tr & va) and not (tr & te) and not (va & te))}
    per = df.groupby('patient_id').size()
    out['images_per_patient'] = {'mean': float(per.mean()), 'median': float(per.median()), 'max': int(per.max())}
    male = (df.sex == 'M').values
    thr = {c: np.where(male, THRESHOLDS[c]['M'], THRESHOLDS[c]['F']) for c in CONT_COLS}
    wall = np.maximum(df.ivsd.values - thr['ivsd'], df.lvpwd.values - thr['lvpwd'])       # SLVH = either wall above its threshold
    cav = df.lvidd.values - thr['lvidd']
    s, d_ = df.slvh.values == 1, df.dlv.values == 1
    out['near_threshold'] = {'slvh_positive_within_1mm': float((wall[s] <= 0.1 + 1e-9).mean()), 'slvh_positive_within_0.5mm': float((wall[s] <= 0.05 + 1e-9).mean()),
                             'dlv_positive_within_1mm': float((cav[d_] <= 0.1 + 1e-9).mean())}
    out['label_rule_reproduces'] = {'slvh': float(((wall > 0).astype(int) == df.slvh.values).mean()), 'dlv': float(((cav > 0).astype(int) == df.dlv.values).mean())}
    out['ivsd_lvpwd_correlation'] = float(np.corrcoef(df.ivsd, df.lvpwd)[0, 1])
    both = ((df.ivsd.values > thr['ivsd']) & (df.lvpwd.values > thr['lvpwd'])).mean(); a = (df.ivsd.values > thr['ivsd']).mean(); b = (df.lvpwd.values > thr['lvpwd']).mean()
    out['wall_union'] = {'either_observed': float(s.mean()), 'either_if_independent': float(a + b - a * b), 'both_observed': float(both), 'both_if_independent': float(a * b)}
    g = df.groupby('patient_id')
    out['discordant_patients'] = {c: {'among_positive_patients': float((g[c].min()[g[c].max() == 1] == 0).mean()),
                                      'n': int(((g[c].min() == 0) & (g[c].max() == 1)).sum())} for c in BIN_COLS}
    json.dump(out, open(ROOT / 'reports/analysis/cohort_summary.json', 'w'), indent=1)
    for k in ('all', 'train', 'validation', 'test'):
        v = out[k]; print(f"{k:<11}{v['images']:>7,} images {v['patients']:>7,} patients | prevalence (image) " + ' / '.join(f"{100 * v['prevalence_image'][c]:.1f}%" for c in BIN_COLS)
                          + ' | (patient) ' + ' / '.join(f"{100 * v['prevalence_patient'][c]:.1f}%" for c in BIN_COLS))
    print({k: out[k] for k in ('split', 'images_per_patient', 'near_threshold', 'label_rule_reproduces', 'ivsd_lvpwd_correlation', 'wall_union')})
    print('discordant:', out['discordant_patients'])


if __name__ == '__main__':
    main()
