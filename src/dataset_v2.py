"""
CheXchoNet loader v2 — fixes every data-level problem found in the audit.

Changes vs. src/dataset.py
--------------------------
1. NO RandomHorizontalFlip. The heart is on the left; mirroring a chest film
   creates anatomy that is pathological outside situs inversus, and both target
   labels are about the LEFT ventricle.
2. CLAHE contrast-limited adaptive histogram equalisation, as in the source
   paper (Bhave et al., Eur Heart J 2024).
3. Continuous echo targets (ivsd, lvpwd, lvidd) returned alongside the binary
   labels. These are what the binary labels were thresholded from, and 43% of
   SLVH positives sit within 1 mm of the cut-off, so the binary view throws away
   most of the signal.
4. Normalisation constants computed from the TRAIN split only (the old file used
   statistics of all 71,589 rows, i.e. test data leaked into the transform).
5. Clinical vector is [age, sex] — cxr_time_offset is dropped: it ranges over
   704-6783 days and is never negative, so it is an anonymisation date shift,
   not a CXR-to-echo delay, and it correlates 0.45 with cxr_year (a site/era proxy).
6. No Resize / Grayscale: the source JPEGs are already 224x224 mode-L, so both
   were no-ops.
7. Patient-level subsample actually shuffles (the old `.head()` after `isin()`
   returned the first N rows in file order).
8. Returns a meta dict (patient_id index, device/transplant flags, year) so that
   patient-level metrics and subgroup analyses need no second pass over the CSV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

try:
    import cv2
    _HAS_CV2 = True
except ImportError:                                            # pragma: no cover
    _HAS_CV2 = False

from paths import IMAGES, METADATA

CONT_COLS = ['ivsd', 'lvpwd', 'lvidd']
BIN_COLS = ['slvh', 'dlv', 'composite_slvh_dlv']
META_FLAGS = ['pacemaker_or_icd', 'heart_transplant', 'lung_transplant']

# Guideline thresholds the labels were derived from (Lang et al. 2015), verified
# to reproduce `slvh` on 99.99% and `dlv` on 100% of rows.
THRESHOLDS = {'ivsd':  {'M': 1.5, 'F': 1.4},
              'lvpwd': {'M': 1.5, 'F': 1.4},
              'lvidd': {'M': 5.9, 'F': 5.3}}


class CLAHE:
    """Contrast-limited adaptive histogram equalisation on a PIL 'L' image."""

    def __init__(self, clip_limit=2.0, tile=8):
        self.enabled = _HAS_CV2
        if self.enabled:
            self._c = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))

    def __call__(self, img: Image.Image) -> Image.Image:
        if not self.enabled:
            return img
        return Image.fromarray(self._c.apply(np.asarray(img, dtype=np.uint8)))


def build_transform(is_train: bool, clahe: bool = True, img_mean=0.449, img_std=0.226):
    steps = []
    if clahe:
        steps.append(CLAHE())
    if is_train:
        steps += [
            transforms.RandomAffine(degrees=7, translate=(0.05, 0.05),
                                    scale=(0.95, 1.05), fill=0),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(mean=[img_mean], std=[img_std])]
    if is_train:
        steps.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.08), value=0))
    return transforms.Compose(steps)


class CheXchoNetV2(Dataset):
    def __init__(self, df, stats, is_train=False, clahe=True):
        self.df = df.reset_index(drop=True)
        self.stats = stats
        self.transform = build_transform(is_train, clahe)

        age = (self.df['age'].values.astype(np.float32) - stats['age_mean']) / stats['age_std']
        sex_m = (self.df['sex'].values == 'M').astype(np.float32)
        self.clinical = torch.tensor(np.stack([age, sex_m], 1), dtype=torch.float32)

        cont = np.stack([np.clip(self.df[c].values, stats[c]['lo'], stats[c]['hi'])
                         for c in CONT_COLS], 1).astype(np.float32)
        mu = np.array([stats[c]['mean'] for c in CONT_COLS], np.float32)
        sd = np.array([stats[c]['std'] for c in CONT_COLS], np.float32)
        self.cont = torch.tensor((cont - mu) / sd, dtype=torch.float32)
        self.binary = torch.tensor(self.df[BIN_COLS].values.astype(np.float32))

        # standardised, sex-specific decision thresholds (per row, per measurement)
        thr = np.stack([[THRESHOLDS[c]['M' if m else 'F'] for c in CONT_COLS]
                        for m in sex_m.astype(bool)]).astype(np.float32)
        self.thr_z = torch.tensor((thr - mu) / sd, dtype=torch.float32)

        self.meta = torch.tensor(np.stack([
            pd.factorize(self.df['patient_id'])[0],
            *[self.df[f].values for f in META_FLAGS],
            self.df['cxr_year'].values,
            sex_m.astype(int),
            self.df['age'].values,
        ], 1).astype(np.int64))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(IMAGES / self.df['cxr_filename'].iloc[i]).convert('L')
        return (self.transform(img), self.clinical[i], self.cont[i],
                self.binary[i], self.thr_z[i], self.meta[i])


def compute_train_stats(train_df) -> dict:
    """Standardisation constants and outlier clips from the TRAIN split only."""
    stats = {'age_mean': float(train_df['age'].mean()), 'age_std': float(train_df['age'].std())}
    for c in CONT_COLS:
        lo, hi = np.percentile(train_df[c], [0.5, 99.5])
        v = np.clip(train_df[c].values, lo, hi)
        stats[c] = {'lo': float(lo), 'hi': float(hi),
                    'mean': float(v.mean()), 'std': float(v.std())}
    for i, c in enumerate(BIN_COLS):
        p = float(train_df[c].mean())
        stats.setdefault('pos_weight', {})[c] = (1 - p) / p
        stats.setdefault('prevalence', {})[c] = p
    return stats


def patient_split(df, seed_np=42, frac=(0.75, 0.10)):
    """Identical partition to src/dataset.py so that every previously reported
    number stays comparable."""
    up = df['patient_id'].drop_duplicates().values
    np.random.seed(seed_np)
    np.random.shuffle(up)
    n = len(up)
    n_tr, n_va = int(frac[0] * n), int(frac[1] * n)
    return (set(up[:n_tr]), set(up[n_tr:n_tr + n_va]), set(up[n_tr + n_va:]))


def get_dataloaders_v2(batch_size=32, num_workers=8, num_samples=None,
                       clahe=True, seed=0, temporal_holdout=False):
    df = pd.read_csv(METADATA).dropna(subset=['patient_id', 'cxr_filename'] + BIN_COLS + CONT_COLS)

    if num_samples and num_samples < len(df):
        keep = df['patient_id'].drop_duplicates().sample(frac=1.0, random_state=42)
        df = df[df['patient_id'].isin(keep)].sample(frac=1.0, random_state=42).head(num_samples)

    if temporal_holdout:                       # external-validation-style split
        tr_df = df[df.cxr_year <= 2015]
        rest = df[df.cxr_year >= 2016]
        va_pat = set(rest['patient_id'].drop_duplicates()
                     .sample(frac=0.25, random_state=42))
        tr_df = tr_df[~tr_df['patient_id'].isin(set(rest['patient_id']))]
        va_df, te_df = rest[rest['patient_id'].isin(va_pat)], rest[~rest['patient_id'].isin(va_pat)]
    else:
        tr_p, va_p, te_p = patient_split(df)
        tr_df = df[df['patient_id'].isin(tr_p)]
        va_df = df[df['patient_id'].isin(va_p)]
        te_df = df[df['patient_id'].isin(te_p)]

    stats = compute_train_stats(tr_df)
    g = torch.Generator(); g.manual_seed(seed)
    kw = dict(num_workers=num_workers, pin_memory=True,
              persistent_workers=num_workers > 0, prefetch_factor=4 if num_workers > 0 else None)
    loaders = (
        DataLoader(CheXchoNetV2(tr_df, stats, True, clahe), batch_size=batch_size,
                   shuffle=True, drop_last=True, generator=g, **kw),
        DataLoader(CheXchoNetV2(va_df, stats, False, clahe), batch_size=batch_size, shuffle=False, **kw),
        DataLoader(CheXchoNetV2(te_df, stats, False, clahe), batch_size=batch_size, shuffle=False, **kw),
    )
    print(f"Split: train={len(tr_df):,} ({tr_df.patient_id.nunique():,} pts) | "
          f"val={len(va_df):,} ({va_df.patient_id.nunique():,}) | "
          f"test={len(te_df):,} ({te_df.patient_id.nunique():,})")
    return loaders, stats, (tr_df, va_df, te_df)
