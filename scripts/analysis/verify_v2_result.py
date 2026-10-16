"""
Adversarial check on the v2 result: is 0.795 real, or is something leaking?

Runs six independent checks, each of which would fail loudly if the number were
an artefact rather than a measurement.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / 'src'))
from paths import METADATA                                       # noqa: E402
import dataset_v2 as d2                                          # noqa: E402
from model_v2 import EchoRegressionModel, derive_probs           # noqa: E402

TASKS = ['slvh', 'dlv', 'composite_slvh_dlv']
rng = np.random.default_rng(0)
out = {}


def hdr(t):
    print('\n' + '=' * 78); print(t); print('=' * 78)


# ---------------------------------------------------------------- 1. split identity
hdr('1. Is the v2 test set the SAME cohort the old 80k model was scored on?')
df = pd.read_csv(METADATA).dropna(subset=['patient_id', 'cxr_filename'] + TASKS)
up = df['patient_id'].drop_duplicates().values
np.random.seed(42); np.random.shuffle(up)
n = len(up); old_test = set(up[int(.75 * n) + int(.10 * n):])          # src/dataset.py
_, _, v2_test = d2.patient_split(df)                                   # src/dataset_v2.py
_, v2_val, _ = d2.patient_split(df)
v2_train = d2.patient_split(df)[0]
print(f"  old test patients {len(old_test):,} | v2 test patients {len(v2_test):,} | identical: {old_test == v2_test}")
te_df = df[df.patient_id.isin(v2_test)]
print(f"  test images: {len(te_df):,} (the old model reported on 10,200)")
out['same_test_cohort'] = bool(old_test == v2_test)

hdr('2. Any patient or image appearing in more than one split?')
tr_df = df[df.patient_id.isin(v2_train)]; va_df = df[df.patient_id.isin(v2_val)]
pat_ok = not (v2_train & v2_test) and not (v2_train & v2_val) and not (v2_val & v2_test)
img_ok = (len(set(tr_df.cxr_filename) & set(te_df.cxr_filename)) == 0 and
          len(set(va_df.cxr_filename) & set(te_df.cxr_filename)) == 0)
print(f"  disjoint patients: {pat_ok} | disjoint filenames: {img_ok}")
print(f"  duplicate filenames anywhere in the cohort: {df.cxr_filename.duplicated().sum()}")
out['splits_disjoint'] = bool(pat_ok and img_ok)

# ---------------------------------------------------------------- 3. recompute
hdr('3. Recompute the headline number straight from the saved predictions')
z = np.load(ROOT / 'runs/v2_dn121_nograph/test_preds.npz')
res = json.load(open(ROOT / 'runs/v2_dn121_nograph/results.json'))
y, p, pid = z['y'], z['p'], z['patient']
print(f"  rows in test_preds.npz: {len(y):,}   (metadata test rows: {len(te_df):,})")
recomputed = {}
for i, t in enumerate(TASKS):
    a = roc_auc_score(y[:, i], p[:, i])
    recomputed[t] = float(a)
    print(f"  {t:<20} recomputed {a:.4f}   reported {res['test'][t]['auroc_image']:.4f}   "
          f"delta {abs(a - res['test'][t]['auroc_image']):.2e}")
print(f"  prevalence in the scored rows: " +
      ', '.join(f'{t}={y[:, i].mean():.4f}' for i, t in enumerate(TASKS)))
print(f"  metadata prevalence on the same rows: " +
      ', '.join(f'{t}={te_df[t].mean():.4f}' for t in TASKS))
out['recomputed'] = recomputed

# ---------------------------------------------------------------- 4. label permutation
hdr('4. Negative control: shuffle the labels, the score must collapse to 0.5')
for i, t in enumerate(TASKS):
    s = [roc_auc_score(rng.permutation(y[:, i]), p[:, i]) for _ in range(50)]
    print(f"  {t:<20} shuffled AUROC {np.mean(s):.4f} +/- {np.std(s):.4f}   (real {recomputed[t]:.4f})")
out['permutation_mean'] = float(np.mean([roc_auc_score(rng.permutation(y[:, 0]), p[:, 0])
                                         for _ in range(50)]))

# ---------------------------------------------------------------- 5. clinical-only
hdr('5. How far do age and sex alone get you on this split?')
Xtr = np.c_[tr_df.age.values, (tr_df.sex.values == 'M').astype(float)]
Xte = np.c_[te_df.age.values, (te_df.sex.values == 'M').astype(float)]
clin_only = {}
for t in TASKS:
    lr = LogisticRegression(max_iter=2000, class_weight='balanced').fit(Xtr, tr_df[t].values)
    a = roc_auc_score(te_df[t].values, lr.predict_proba(Xte)[:, 1])
    clin_only[t] = float(a)
    print(f"  {t:<20} age+sex logistic regression {a:.4f}   image model {recomputed[t]:.4f}")
out['clinical_only'] = clin_only

# ---------------------------------------------------------------- 6. image ablation
hdr('6. Ablation: feed the trained model a blank image, keep age and sex')
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
cfg = res['config']
ck = torch.load(ROOT / 'runs/v2_dn121_nograph/best.pt', map_location=dev, weights_only=False)
model = EchoRegressionModel(encoder=cfg['encoder'], pretrained=False, hidden=cfg['hidden'],
                            clin_dim=2, circuit=None, sigma_floor=cfg['sigma_floor']).to(dev)
model.load_state_dict(ck['model']); model.eval()
(_, _, test_loader), _, _ = d2.get_dataloaders_v2(batch_size=32, num_workers=4, seed=0)

P_real, P_blank, Y2 = [], [], []
with torch.no_grad():
    for img, clin, cont, ybin, thrz, meta in test_loader:
        img, clin, thrz = img.to(dev), clin.to(dev), thrz.to(dev)
        P_real.append(derive_probs(*model(img, clin), thrz)[0].float().cpu().numpy())
        P_blank.append(derive_probs(*model(torch.zeros_like(img), clin), thrz)[0].float().cpu().numpy())
        Y2.append(ybin.numpy())
P_real, P_blank, Y2 = np.vstack(P_real), np.vstack(P_blank), np.vstack(Y2)
abl = {}
for i, t in enumerate(TASKS):
    ar, ab = roc_auc_score(Y2[:, i], P_real[:, i]), roc_auc_score(Y2[:, i], P_blank[:, i])
    abl[t] = {'with_image': float(ar), 'blank_image': float(ab)}
    print(f"  {t:<20} with image {ar:.4f} -> blank image {ab:.4f}   (signal from the X-ray: {ar-ab:+.4f})")
out['ablation'] = abl

json.dump(out, open(ROOT / 'reports/analysis/v2_verification.json', 'w'), indent=2)
hdr('VERDICT')
ok = (out['same_test_cohort'] and out['splits_disjoint']
      and abs(out['permutation_mean'] - 0.5) < 0.02
      and all(abl[t]['with_image'] - abl[t]['blank_image'] > 0.15 for t in TASKS))
print('  ' + ('All checks consistent with a genuine measurement.' if ok
              else 'AT LEAST ONE CHECK FAILED — investigate before trusting the number.'))
