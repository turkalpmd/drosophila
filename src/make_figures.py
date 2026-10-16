#!/usr/bin/env python3
"""
Publication figure set for the v2 results.

Replaces archive/v1_reports/figures/exp3_full_cohort_71k_multilabel/, which was generated
from the superseded 10k synthetic-graph model, used a red/green palette that is
indistinguishable under deuteranopia, carried no confidence bands, and was laid
out on an 8.5-inch canvas.

    python3 src/make_figures.py            # all figures that have data
    python3 src/make_figures.py --only 1
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import figstyle as fs                                                   # noqa: E402
from figstyle import TASK_COLOR, TASK_LABEL, TASK_LS, OKABE_ITO         # noqa: E402

TASKS = ['slvh', 'dlv', 'composite_slvh_dlv']
RUNS = ROOT / 'runs'
OUT = ROOT / 'reports/figures/publication'
N_BOOT = 400
rng = np.random.default_rng(0)


def load_run(name):
    d = RUNS / name
    if not (d / 'test_preds.npz').exists():
        return None
    z = np.load(d / 'test_preds.npz')
    return {'name': name, 'pid': z['patient'], 'y': z['y'], 'p': z['p'],
            'p_cal': z['p_cal'] if 'p_cal' in z else None,
            'meta': z['meta'] if 'meta' in z else None,
            'res': json.load(open(d / 'results.json'))}


def patient_agg(pid, y, p):
    d = pd.DataFrame({'pid': pid, 'y': y, 'p': p}).groupby('pid').agg(y=('y', 'max'), p=('p', 'mean'))
    return d.y.values, d.p.values


def roc_band(y, p, n_boot=N_BOOT):
    """Bootstrap the ROC curve on a common FPR grid, at the patient level."""
    grid = np.linspace(0, 1, 201)
    curves = []
    n = len(y)
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        if not 0 < y[s].sum() < n:
            continue
        fpr, tpr, _ = roc_curve(y[s], p[s])
        curves.append(np.interp(grid, fpr, tpr))
    c = np.vstack(curves)
    fpr, tpr, _ = roc_curve(y, p)
    return grid, np.interp(grid, fpr, tpr), np.percentile(c, 2.5, 0), np.percentile(c, 97.5, 0)


def auc_ci(y, p, n_boot=N_BOOT):
    n = len(y); v = []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        if 0 < y[s].sum() < n:
            v.append(roc_auc_score(y[s], p[s]))
    return roc_auc_score(y, p), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ------------------------------------------------------------------ figure 1
def figure1(run):
    fig = plt.figure(figsize=(fs.DOUBLE, 2.5))
    gs = gridspec.GridSpec(1, 3, wspace=0.34, left=0.06, right=0.995, top=0.90, bottom=0.17)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    # (a) ROC with patient-level bootstrap bands
    ax = axes[0]
    for t_i, t in enumerate(TASKS):
        y, p = patient_agg(run['pid'], run['y'][:, t_i], run['p'][:, t_i])
        g, m, lo, hi = roc_band(y, p)
        a, alo, ahi = auc_ci(y, p)
        ax.fill_between(g, lo, hi, color=TASK_COLOR[t], alpha=0.16, lw=0)
        ax.plot(g, m, color=TASK_COLOR[t], ls=TASK_LS[t],
                label=f'{TASK_LABEL[t]}  {a:.3f} [{alo:.3f}–{ahi:.3f}]')
    ax.plot([0, 1], [0, 1], color='0.6', lw=0.6, ls=':')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    ax.set_xlabel('1 − specificity'); ax.set_ylabel('Sensitivity')
    ax.legend(loc='lower right', title='AUROC [95% CI]', title_fontsize=6.5,
              handlelength=1.6, borderpad=0.2, labelspacing=0.3)
    fs.panel(ax, 'a', dx=-0.24)

    # (b) precision-recall, with the prevalence floor each curve must beat
    ax = axes[1]
    for t_i, t in enumerate(TASKS):
        y, p = patient_agg(run['pid'], run['y'][:, t_i], run['p'][:, t_i])
        pr, rc, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(rc, pr, color=TASK_COLOR[t], ls=TASK_LS[t],
                label=f'{TASK_LABEL[t]}  {ap:.3f}')
        ax.axhline(y.mean(), color=TASK_COLOR[t], lw=0.5, ls=':', alpha=0.7)
        if t_i == 0:
            ax.text(0.015, y.mean() + 0.012, 'prevalence', ha='left', va='bottom',
                    fontsize=5.6, color='0.45')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.legend(loc='upper right', title='AUPRC', title_fontsize=6.5,
              handlelength=1.6, borderpad=0.2, labelspacing=0.3)
    fs.panel(ax, 'b', dx=-0.24)

    # (c) calibration, raw versus isotonic
    ax = axes[2]
    for t_i, t in enumerate(TASKS):
        y = run['y'][:, t_i]
        for arr, style, alpha, lab in ((run['p'][:, t_i], TASK_LS[t], 1.0, 'raw'),
                                       (run['p_cal'][:, t_i], ':', 0.85, 'calibrated')):
            if arr is None:
                continue
            frac, mean = calibration_curve(y, np.clip(arr, 0, 1), n_bins=10, strategy='quantile')
            ax.plot(mean, frac, color=TASK_COLOR[t], ls=style, alpha=alpha,
                    marker='o' if lab == 'raw' else 's', ms=2.2, lw=1.0)
    ax.plot([0, 1], [0, 1], color='0.6', lw=0.6, ls=':')
    pts = [np.percentile(run['p'], 99.9)]
    if run['p_cal'] is not None:
        pts.append(np.percentile(run['p_cal'], 99.9))
    top = min(1.0, float(np.ceil((max(pts) + 0.03) * 10) / 10))
    ax.set_xlim(0, top); ax.set_ylim(0, top); ax.set_aspect('equal')
    ax.set_xlabel('Predicted probability'); ax.set_ylabel('Observed frequency')
    h = [plt.Line2D([], [], color='0.3', marker='o', ms=2.5, lw=1.0, label='raw'),
         plt.Line2D([], [], color='0.3', marker='s', ms=2.5, lw=1.0, ls=':', label='isotonic')]
    ax.legend(handles=h, loc='upper left', handlelength=1.6, borderpad=0.2)
    fs.panel(ax, 'c', dx=-0.24)

    n_img, n_pat = len(run['y']), len(np.unique(run['pid']))
    fig.text(0.5, 0.005, f"Held-out test set: {n_img:,} radiographs from {n_pat:,} patients. "
             f"Curves and AUROC computed at the patient level (label = max, score = mean); "
             f"bands are 95% percentile bootstrap over patients ({N_BOOT} resamples).",
             ha='center', fontsize=5.8, color='0.35')
    return fig


# ------------------------------------------------------------------ figure 2
def figure2(runs, comparison):
    order = [('old_80k', 'Previous 80k Bio-GNN'),
             ('v2_abl_cnn4', 'v2 pipeline, original 4-layer encoder'),
             ('v2_abl_noimagenet', 'v2, DenseNet-121 from scratch'),
             ('v2_abl_noclahe', 'v2, no CLAHE'),
             ('v2_dn121_nograph', 'v2, no graph  (reference)'),
             ('v2_dn121_banc', 'v2 + BANC connectome'),
             ('v2_banc_bestoptic', 'v2 + connectome, rewired input'),
             ('v2_banc_bestoptic_att', 'v2 + connectome, rewired + attention'),
             ('v2_banc_full', 'v2 + connectome, rewired + attention + skip'),
             ('v2_dn121_random', 'v2 + degree-matched random graph')]
    have = [(k, lab) for k, lab in order if k in runs]
    ys = np.arange(len(have))[::-1]
    ref = runs['v2_dn121_nograph']['mean']

    fig = plt.figure(figsize=(fs.DOUBLE, 0.34 * len(have) + 1.25))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.05], wspace=0.08,
                           left=0.295, right=0.985, top=0.93, bottom=0.20)

    # (a) Cleveland dot plot -- no truncated bars, so the scale cannot mislead
    ax = fig.add_subplot(gs[0, 0])
    for yy, (k, _) in zip(ys, have):
        v = runs[k]['mean']
        c = fs.MODEL_COLOR.get(k, '#9a9a9a')
        ax.plot([ref, v], [yy, yy], color=c, lw=1.0, alpha=0.55, zorder=1)
        ax.plot(v, yy, 'o', color=c, ms=4.5, zorder=3)
        ax.text(v + 0.0025, yy, f'{v:.3f}', va='center', fontsize=6.0, color='0.2')
    ax.axvline(ref, color='0.55', lw=0.7, ls='--', zorder=0)
    ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in have], fontsize=6.2)
    ax.set_ylim(-0.6, len(have) - 0.4)
    vals = [runs[k]['mean'] for k, _ in have]
    ax.set_xlim(min(vals) - 0.008, max(vals) + 0.012)
    ax.set_xlabel('Mean AUROC over the three labels\n(image level)')
    fs.panel(ax, 'a', dx=-0.60, dy=1.02)

    # (b) paired differences, on exactly the same rows
    ax = fig.add_subplot(gs[0, 1])
    idx = {k: yy for yy, (k, _) in zip(ys, have)}
    off = {'slvh': 0.24, 'dlv': 0.0, 'composite_slvh_dlv': -0.24}
    for k, _ in have:
        if k in ('v2_dn121_nograph', 'old_80k'):
            continue
        for t in TASKS:
            m = [r for r in comparison if r['task'] == t and k in (r['A'], r['B'])
                 and 'v2_dn121_nograph' in (r['A'], r['B'])]
            if not m:
                continue
            r = m[0]
            sg = 1 if r['A'] == k else -1
            d, lo_, hi_ = sg * r['dAUROC'], sg * r['lo'], sg * r['hi']
            lo_, hi_ = min(lo_, hi_), max(lo_, hi_)
            yy = idx[k] + off[t]
            ax.plot([lo_, hi_], [yy, yy], color=TASK_COLOR[t], lw=1.1, solid_capstyle='butt')
            ax.plot(d, yy, 'o', color=TASK_COLOR[t], ms=3.2,
                    markerfacecolor=TASK_COLOR[t] if r['p_BH'] < 0.05 else 'white',
                    markeredgewidth=0.8)
    ax.axvline(0, color='0.4', lw=0.7)
    ax.axhline(idx['v2_dn121_nograph'], color='0.55', lw=0.7, ls='--', zorder=0)
    ax.set_yticks(ys); ax.set_yticklabels([]); ax.set_ylim(-0.6, len(have) - 0.4)
    ax.set_xlabel('\u0394 patient-level AUROC\nvs. the no-graph reference')
    h = [plt.Line2D([], [], color=TASK_COLOR[t], marker='o', ms=3.2, lw=1.1,
                    label=TASK_LABEL[t]) for t in TASKS]
    h.append(plt.Line2D([], [], color='0.35', marker='o', ms=3.2, lw=0,
                        markerfacecolor='white', markeredgewidth=0.8, label='n.s.'))
    ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 1.14), ncol=4,
              handlelength=1.2, columnspacing=1.0, borderpad=0.1)
    fs.panel(ax, 'b', dx=-0.05, dy=1.02)

    fig.text(0.5, 0.012, 'Each row is one training configuration; all share the encoder, loss, '
             'schedule, augmentation and seed. Differences are paired patient-level bootstraps '
             '(2000 resamples);\nfilled markers survive Benjamini-Hochberg correction across every '
             'comparison in the study.', ha='center', fontsize=5.8, color='0.35')
    return fig


# ------------------------------------------------------------------ figure 3
def figure3():
    prop = json.load(open(ROOT / 'reports/analysis/graph_diagnostics.json'))
    fig = plt.figure(figsize=(fs.DOUBLE, 2.45))
    gs = gridspec.GridSpec(1, 3, wspace=0.42, left=0.07, right=0.99, top=0.84, bottom=0.22)

    # (a) how far the image signal travels
    ax = fig.add_subplot(gs[0, 0])
    cmap = {'optic': OKABE_ITO['sky'], 'central': OKABE_ITO['blue'],
            'readout': OKABE_ITO['orange'], 'vnc': OKABE_ITO['purple'],
            'visceral': OKABE_ITO['vermillion']}
    for k, v in prop['deviation_by_compartment'].items():
        ax.plot(range(len(v)), np.maximum(v, 1e-4), color=cmap[k], marker='o', ms=2.5,
                label=k.replace('optic', 'optic lobe').replace('vnc', 'nerve cord'))
    ax.set_yscale('log'); ax.set_ylim(1e-4, 200)
    ax.set_xlabel('Message-passing layer'); ax.set_ylabel(r'$\|h_{\mathrm{image}}-h_{\mathrm{blank}}\|$')
    ax.legend(handlelength=1.3, borderpad=0.2, labelspacing=0.2, loc='lower right',
              fontsize=5.8)
    fs.panel(ax, 'a', dx=-0.30)

    # (b) out-degree distribution of the input nodes, before and after
    ax = fig.add_subplot(gs[0, 1])
    bins = prop['outdeg_bins']
    labels = bins['labels']
    xs = np.arange(len(labels))
    w = 0.38
    ax.bar(xs - w / 2, bins['idx_visual'], w, color=OKABE_ITO['sky'], label='builder default')
    ax.bar(xs + w / 2, bins['best_optic'], w, color=OKABE_ITO['green'],
           label='connectivity-selected')
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6.0)
    ax.set_xlabel('Outgoing synapses per input node')
    ax.set_ylabel('Input nodes (of 1,024)')
    ax.annotate(f"{bins['idx_visual'][0]} nodes\ndiscard their\nimage token",
                xy=(0 - w / 2, bins['idx_visual'][0]), xytext=(0.55, 0.78),
                textcoords='axes fraction', fontsize=5.8, color=OKABE_ITO['vermillion'],
                ha='left', arrowprops=dict(arrowstyle='-|>', color=OKABE_ITO['vermillion'],
                                           lw=0.6, shrinkB=2))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.16), ncol=2, handlelength=1.1,
              columnspacing=0.9, borderpad=0.1)
    fs.panel(ax, 'b', dx=-0.30)

    # (c) how quickly each wiring reaches the readout hub
    ax = fig.add_subplot(gs[0, 2])
    for k, lab, col, ls in [('idx_visual', 'builder default', OKABE_ITO['sky'], '-'),
                            ('best_optic', 'connectivity-selected', OKABE_ITO['green'], '--'),
                            ('rows', 'shipped checkpoint', '#999999', ':')]:
        v = prop['readout_reached'][k]
        ax.plot(range(1, len(v) + 1), 100 * np.array(v) / prop['n_readout'],
                color=col, ls=ls, marker='o', ms=2.5, label=lab)
    ax.set_xlabel('Hops from the image'); ax.set_ylabel('Readout hub reached (%)')
    ax.set_ylim(0, 102); ax.set_xticks(range(1, 5))
    ax.legend(handlelength=1.6, borderpad=0.2, labelspacing=0.25, loc='lower right')
    fs.panel(ax, 'c', dx=-0.30)
    return fig


# ------------------------------------------------------------------ figure 4
def figure4(run):
    meta = run['meta']
    if meta is None:
        return None
    df = pd.DataFrame({'pid': run['pid'], 'pace': meta[:, 1], 'htx': meta[:, 2],
                       'ltx': meta[:, 3], 'year': meta[:, 4], 'male': meta[:, 5],
                       'age': meta[:, 6]})
    ti = TASKS.index('composite_slvh_dlv')
    y, p = run['y'][:, ti], run['p'][:, ti]
    groups = [('Overall', np.ones(len(df), bool))]
    groups += [('Female', df.male.values == 0), ('Male', df.male.values == 1)]
    bands = [('Age < 50', df.age < 50), ('Age 50–64', (df.age >= 50) & (df.age < 65)),
             ('Age 65–79', (df.age >= 65) & (df.age < 80)), ('Age ≥ 80', df.age >= 80)]
    groups += [(n, m.values) for n, m in bands]
    groups += [('No pacemaker/ICD', df.pace.values == 0), ('Pacemaker/ICD', df.pace.values == 1),
               ('No heart transplant', df.htx.values == 0), ('Heart transplant', df.htx.values == 1),
               ('No lung transplant', df.ltx.values == 0), ('Lung transplant', df.ltx.values == 1)]

    fig, ax = plt.subplots(figsize=(fs.ONE_HALF, 3.2))
    rows = []
    for name, m in groups:
        yy, pp = patient_agg(run['pid'][m], y[m], p[m])
        if not 0 < yy.sum() < len(yy):
            continue
        a, lo, hi = auc_ci(yy, pp)
        rows.append((name, a, lo, hi, len(yy), float(yy.mean())))
    ys = np.arange(len(rows))[::-1]
    overall = rows[0][1]
    for yy, (name, a, lo, hi, n, prev) in zip(ys, rows):
        c = OKABE_ITO['black'] if name == 'Overall' else (
            OKABE_ITO['vermillion'] if hi < overall else OKABE_ITO['blue'])
        ax.plot([lo, hi], [yy, yy], color=c, lw=1.2, solid_capstyle='butt')
        ax.plot(a, yy, 'o', color=c, ms=3.4)
        ax.text(1.005, yy, f'{n:,}', transform=ax.get_yaxis_transform(),
                va='center', fontsize=5.8, color='0.35')
        ax.text(1.105, yy, f'{100*prev:.0f}%', transform=ax.get_yaxis_transform(),
                va='center', fontsize=5.8, color='0.35')
    ax.axvline(overall, color='0.55', lw=0.6, ls='--', zorder=0)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=6.4)
    ax.set_xlabel('Patient-level AUROC, composite label')
    ax.text(1.005, 1.012, 'patients', transform=ax.transAxes, fontsize=5.8, color='0.35')
    ax.text(1.105, 1.012, 'prev.', transform=ax.transAxes, fontsize=5.8, color='0.35')
    for sep in (1, 3, 7, 9, 11):        # rule between variable blocks
        ax.axhline(len(rows) - sep - 0.5, color='0.88', lw=0.5, zorder=0)
    ax.set_xlim(0.45, 1.0)
    fig.text(0.5, 0.005, 'Bars are 95% patient bootstrap CIs. Red marks subgroups whose interval '
             'lies entirely below the overall estimate.', ha='center', fontsize=5.8, color='0.35')
    fig.subplots_adjust(left=0.30, right=0.86, top=0.95, bottom=0.14)
    return fig


# ------------------------------------------------------------------ figure 5
def figure5():
    """Topology test on frozen features: every arm with patient-level CI."""
    order = [('probe_none', 'no graph'),
             ('probe_bio_s', 'fly connectome'),
             ('probe_comp', 'compartment-shuffled'),
             ('probe_degpres', 'degree-preserving'),
             ('probe_er', 'Erd\u0151s\u2013R\u00e9nyi'),
             ('probe_bio_retino', 'fly, retinotopic input'),
             ('probe_bio_scram', 'fly, scrambled input (same neurons)'),
             ('probe_comp_0_retino', 'compartment-shuffled, retinotopic'),
             ('probe_bio_s0_att', 'fly, attention readout'),
             ('probe_comp_0_att', 'compartment-shuffled, attention'),
             ('probe_bio_s0_rest', 'fly, learned resting state'),
             ('probe_comp_0_rest', 'compartment-shuffled, resting state'),
             ('probe_nt_s', 'synapse-annotation model'),
             ('probe_nt_shufsign', '  transmitter labels shuffled'),
             ('probe_nt_shufstr', '  input fractions shuffled')]
    import glob, os
    runs = {}
    for d in sorted(glob.glob(str(RUNS / 'probe_*'))):
        r = load_run(os.path.basename(d))
        if r: runs[os.path.basename(d)] = r
    rows = []
    for prefix, lab in order:
        names = [k for k in runs if k.startswith(prefix) and not
                 (prefix == 'probe_bio_s' and any(x in k for x in ('rest', 'att', 'retino', 'scram')))
                 and not (prefix == 'probe_nt_s' and 'shuf' in k)]
        if not names: continue
        P = np.mean([runs[k]['p'] for k in names], 0); r0 = runs[names[0]]
        vals = []
        for t_i in range(3):
            y, p = patient_agg(r0['pid'], r0['y'][:, t_i], P[:, t_i]); vals.append(auc_ci(y, p))
        rows.append((lab, len(names), vals))
    if not rows: return None
    fig, axes = plt.subplots(1, 3, figsize=(fs.DOUBLE, 0.26 * len(rows) + 1.1), sharey=True)
    ys = np.arange(len(rows))[::-1]
    ref = [r for r in rows if r[0] == 'no graph']
    for t_i, ax in enumerate(axes):
        t = TASKS[t_i]
        for yy, (lab, n, vals) in zip(ys, rows):
            a, lo, hi = vals[t_i]
            c = TASK_COLOR[t] if not lab.startswith('  ') else '0.55'
            ax.plot([lo, hi], [yy, yy], color=c, lw=1.1, solid_capstyle='butt')
            ax.plot(a, yy, 'o', color=c, ms=3.2)
        if ref:
            ax.axvline(ref[0][2][t_i][0], color='0.55', lw=0.6, ls='--', zorder=0)
        ax.set_title(TASK_LABEL[t], fontsize=8); ax.set_xlabel('patient-level AUROC')
        ax.set_ylim(-0.6, len(rows) - 0.4)
    axes[0].set_yticks(ys); axes[0].set_yticklabels([f"{lab}  (n={n})" for lab, n, _ in rows], fontsize=6.2)
    fig.text(0.5, 0.005, 'Frozen DenseNet-121 features; only graph and heads trained. Predictions pooled over '
             'seeds/draws within an arm; 95% patient bootstrap CIs. Dashed line: no graph.',
             ha='center', fontsize=5.8, color='0.35')
    fig.subplots_adjust(left=0.30, right=0.99, top=0.92, bottom=0.18, wspace=0.12)
    return fig


# ------------------------------------------------------------------ figure 6
def figure6():
    """The retinotopic input map: where each image token lands on the optic lobes."""
    import torch
    sys.path.insert(0, str(ROOT / 'src'))
    from paths import CONNECTOME
    from graph_utils import retinotopic_input_nodes, _optic_positions
    c = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
    pool, xyz, side = _optic_positions(c)
    pos = {int(p_): x for p_, x in zip(pool, xyz)}
    fig, axes = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.4))
    for ax, (title, scr) in zip(axes[:2], [('retinotopic assignment', False), ('scrambled (control)', True)]):
        a = retinotopic_input_nodes(c, scramble=scr, verbose=False)
        P = np.array([pos[int(v)] for v in a]) / 1000.0
        col = np.arange(1024) % 32; row = np.arange(1024) // 32
        ax.scatter(xyz[:, 0] / 1000, xyz[:, 2] / 1000, s=0.6, color='0.85', lw=0, rasterized=True)
        sc = ax.scatter(P[:, 0], P[:, 2], c=col, cmap='viridis', s=6, lw=0, rasterized=True)
        ax.set_xlabel('soma x (\u00b5m)'); ax.set_ylabel('soma z (\u00b5m)')
        ax.set_title(title, fontsize=8)
    cb = fig.colorbar(sc, ax=axes[:2], fraction=0.025, pad=0.02); cb.set_label('image column (0\u201331)', fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    # panel c: the 32x32 grid coloured by soma x of its neuron -> should be smooth only when ordered
    ax = axes[2]
    a = retinotopic_input_nodes(c, scramble=False, verbose=False)
    img = np.array([pos[int(v)][0] for v in a]).reshape(32, 32) / 1000.0
    im = ax.imshow(img, cmap='viridis', origin='upper'); ax.set_title('soma x of each token\'s neuron', fontsize=8)
    ax.set_xlabel('image column'); ax.set_ylabel('image row')
    cb2 = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb2.set_label('\u00b5m', fontsize=6.5); cb2.ax.tick_params(labelsize=6)
    for i, ax in enumerate(axes): fs.panel(ax, 'abc'[i], dx=-0.30, dy=1.12)
    fig.text(0.5, 0.005, 'Grey: all optic-lobe somata with positions. Left image half \u2192 lobe labelled left in BANC (high x in this frame), right half \u2192 right lobe; '
             'cells matched to nearest neuron in each lobe\'s principal plane. Adjacent tokens: 37 \u00b5m apart (ordered) vs 339 \u00b5m (scrambled).',
             ha='center', fontsize=5.6, color='0.35')
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.2, wspace=0.35)
    return fig


# ------------------------------------------------------------------ letter figure
def figure_letter():
    """Single composite figure for the research letter: end-to-end comparison,
    inference-time lesion, and the reservoir null distributions."""
    fig = plt.figure(figsize=(fs.DOUBLE, 2.75))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.0, 1.25], wspace=0.55,
                           left=0.065, right=0.99, top=0.86, bottom=0.30)
    # (a) end-to-end, patient level, with bootstrap CIs
    ax = fig.add_subplot(gs[0, 0])
    arms = [('v2_dn121_nograph', 'no graph', OKABE_ITO['sky'], 'o'),
            ('v2_dn121_banc', 'fly connectome', OKABE_ITO['orange'], 's'),
            ('v2_dn121_random', 'random graph', OKABE_ITO['black'], '^')]
    for j, (run, lab, col, mk) in enumerate(arms):
        r = load_run(run)
        for t_i, t in enumerate(TASKS):
            y, p = patient_agg(r['pid'], r['y'][:, t_i], r['p'][:, t_i]); a, lo, hi = auc_ci(y, p)
            x = t_i + (j - 1) * 0.22
            ax.plot([x, x], [lo, hi], color=col, lw=1.1); ax.plot(x, a, mk, color=col, ms=3.6, label=lab if t_i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels([TASK_LABEL[t] for t in TASKS])
    ax.set_ylabel('Patient-level AUROC'); ax.set_ylim(0.74, 0.91)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, handlelength=0.8, columnspacing=0.8, fontsize=6)
    ax.set_title('End-to-end training', fontsize=7.5); fs.panel(ax, 'a', dx=-0.26, dy=1.14)

    # (b) lesion at inference
    ax = fig.add_subplot(gs[0, 1])
    les = json.load(open(ROOT / 'reports/analysis/lesion_test.json'))
    rows = [('trained wiring (BANC)', 'trained wiring'), ('BANC topology, uniform weights', 'all weights = 1'),
            ('Erdos-Renyi, same edge count', 'Erd\u0151s\u2013R\u00e9nyi'), ('degree-preserving random', 'degree-preserving'),
            ('identity (no propagation)', 'no propagation')]
    vals = [float(np.mean(les[k])) for k, _ in rows]
    ax.bar(range(len(rows)), [v - 0.5 for v in vals], bottom=0.5, color=[OKABE_ITO['orange']] + ['0.6'] * 4, width=0.66)
    for i, v in enumerate(vals): ax.text(i, v + 0.006, f'{v:.3f}', ha='center', fontsize=6)
    ax.axhline(0.5, color='0.4', lw=0.6); ax.set_ylim(0.5, 0.88)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([l for _, l in rows], fontsize=6, rotation=32, ha='right',
                                                         rotation_mode='anchor')
    ax.set_ylabel('Mean patient-level AUROC'); ax.set_title('Adjacency swapped at inference', fontsize=7.5)
    fs.panel(ax, 'b', dx=-0.30, dy=1.14)

    # (c) reservoir: fly graph against null distributions at one pooled-validation setting
    ax = fig.add_subplot(gs[0, 2])
    res = json.load(open(ROOT / 'reports/analysis/reservoir_retinotopic_input.json'))
    g = [r for r in res if r.get('every')]
    combos = list(g[0]['every'].keys())
    best = max(combos, key=lambda c: np.mean([r['every'][c]['val'] for r in g]))     # chosen on validation, pooled over ALL graphs
    fam = [('comp', 'compartment-\nshuffled'), ('degpres', 'degree-\npreserving'), ('er', 'Erd\u0151s\u2013\nR\u00e9nyi')]
    rng_ = np.random.default_rng(3)
    for i, (f, lab) in enumerate(fam):
        v = np.array([r['every'][best]['test_mean'] for r in g if r['graph'].startswith(f + '_')])
        ax.scatter(i + rng_.uniform(-0.13, 0.13, len(v)), v, s=9, color='0.55', lw=0, zorder=2)
        ax.plot([i - 0.2, i + 0.2], [v.mean()] * 2, color='0.2', lw=1.0, zorder=3)
    bio = [r for r in g if r['graph'] == 'bio'][0]['every'][best]['test_mean']
    ax.axhline(bio, color=OKABE_ITO['orange'], lw=1.2, zorder=1); ax.text(2.45, bio, ' fly', color=OKABE_ITO['orange'], fontsize=6.2, va='center')
    for nm, lab_, ls in [('pixels_linear', 'pixels, linear', ':'), ('random_tanh', 'random features', '--')]:
        v = [r for r in res if r['graph'] == nm][0]['mean']; ax.axhline(v, color='0.45', lw=0.7, ls=ls, zorder=0)
        ax.text(2.45, v, ' ' + lab_, color='0.35', fontsize=5.6, va='center')
    ax.set_xlim(-0.5, 2.45); ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in fam], fontsize=5.8)
    ax.set_ylabel('Mean patient-level AUROC'); ax.set_title('Connectome as reservoir (wiring = weights)', fontsize=7.5)
    fs.panel(ax, 'c', dx=-0.24, dy=1.14)
    fig._letter_setting = best
    return fig


# ------------------------------------------------------------------ revised letter figure
def figure_letter_v2():
    """Figure for the revised letter. Panel (a) uses the replicated, parameter-matched
    arms when they exist; panel (c) the 99-draw reservoir analysis with a standard-error bracket."""
    import re as _re
    fig = plt.figure(figsize=(fs.DOUBLE, 2.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.25, 0.95, 1.25], wspace=0.55, left=0.065, right=0.985, top=0.86, bottom=0.31)
    ax = fig.add_subplot(gs[0, 0])
    arms = [(r'v2r_none_s\d', 'no graph', OKABE_ITO['sky'], 'o'), (r'v2r_fly_s\d', 'fly connectome', OKABE_ITO['orange'], 's'),
            (r'v2r_comp_s\d', 'compartment-\npreserving', OKABE_ITO['green'], 'D'), (r'v2r_degpres_s\d', 'degree-\npreserving', OKABE_ITO['black'], '^')]
    drawn = 0
    for j, (pat_, lab, col, mk) in enumerate(arms):
        runs = [load_run(d.name) for d in sorted(RUNS.iterdir()) if _re.fullmatch(pat_, d.name)]
        runs = [r for r in runs if r]
        if not runs: continue
        P = np.mean([r['p'] for r in runs], 0); r0 = runs[0]; drawn += 1
        for t_i, t in enumerate(TASKS):
            y, p = patient_agg(r0['pid'], r0['y'][:, t_i], P[:, t_i]); a, lo, hi = auc_ci(y, p); x = t_i + (j - 1.5) * 0.19
            ax.plot([x, x], [lo, hi], color=col, lw=1.1)
            ax.plot(x, a, mk, color=col, ms=3.4, label=f'{lab} (n={len(runs)})' if t_i == 0 else None)
    if drawn == 0:
        ax.text(0.5, 0.5, 'matched comparison\npending', ha='center', va='center', transform=ax.transAxes, fontsize=7, color='0.4')
    ax.set_xticks(range(3)); ax.set_xticklabels([TASK_LABEL[t] for t in TASKS]); ax.set_ylabel('Patient-level AUROC')
    if drawn: ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, handlelength=0.8, columnspacing=0.8, fontsize=5.6, labelspacing=0.3)
    ax.set_title('Matched, replicated training', fontsize=7.5); fs.panel(ax, 'a', dx=-0.24, dy=1.14)

    ax = fig.add_subplot(gs[0, 1])
    les = json.load(open(ROOT / 'reports/analysis/lesion_test.json'))
    rows = [('trained wiring (BANC)', 'trained wiring'), ('BANC topology, uniform weights', 'all weights = 1'),
            ('Erdos-Renyi, same edge count', 'Erd\u0151s\u2013R\u00e9nyi'), ('degree-preserving random', 'degree-preserving'),
            ('identity (no propagation)', 'no propagation')]
    vals = [float(np.mean(les[k])) for k, _ in rows]
    ax.bar(range(len(rows)), [v - 0.5 for v in vals], bottom=0.5, color=[OKABE_ITO['orange']] + ['0.6'] * 4, width=0.66)
    for i, v in enumerate(vals): ax.text(i, v + 0.006, f'{v:.3f}', ha='center', fontsize=6)
    ax.axhline(0.5, color='0.4', lw=0.6); ax.set_ylim(0.5, 0.88)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([l for _, l in rows], fontsize=6, rotation=32, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Mean patient-level AUROC'); ax.set_title('Adjacency swapped at inference', fontsize=7.5); fs.panel(ax, 'b', dx=-0.32, dy=1.14)

    ax = fig.add_subplot(gs[0, 2])
    f = ROOT / 'reports/analysis/reservoir_revision.json'
    if f.exists() and (ROOT / 'reports/analysis/reservoir_revision.done').exists():
        rr = json.load(open(f))['rows']; get = lambda n: [r['comp'] for r in rr if r['graph'] == n][0]
        fam = [('comp', 'compartment-\npreserving'), ('degpres', 'degree-\npreserving'), ('er', 'Erd\u0151s\u2013\nR\u00e9nyi')]
        rg = np.random.default_rng(3)
        for i, (k, lab) in enumerate(fam):
            v = np.array([r['comp'] for r in rr if _re.fullmatch(k + r'_\d+', r['graph'])])
            ax.scatter(i + rg.uniform(-0.2, 0.2, len(v)), v, s=3.5, color='0.6', lw=0, zorder=2, rasterized=True)
            ax.plot([i - 0.27, i + 0.27], [v.mean()] * 2, color='0.15', lw=1.1, zorder=3)
        bio = get('bio'); ax.axhline(bio, color=OKABE_ITO['orange'], lw=1.3, zorder=4)
        ax.text(2.42, bio, ' fly', color=OKABE_ITO['orange'], fontsize=6.2, va='center')
        lo_ = ax.get_ylim()[0]; ax.plot([2.75, 2.75], [bio - 0.009, bio + 0.009], color='0.2', lw=0.9, clip_on=False)
        for yy in (bio - 0.009, bio + 0.009): ax.plot([2.71, 2.79], [yy, yy], color='0.2', lw=0.9, clip_on=False)
        ax.text(2.83, bio - 0.0125, '\u00b11 SE', fontsize=5.4, color='0.2', rotation=90, va='top', clip_on=False)
        ax.set_xlim(-0.5, 2.42); ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in fam], fontsize=5.8)
    else:
        ax.text(0.5, 0.5, 'reservoir analysis\npending', ha='center', va='center', transform=ax.transAxes, fontsize=7, color='0.4')
    ax.set_ylabel('Composite AUROC (patient level)'); ax.set_title('Reservoir: wiring = weights (99 draws)', fontsize=7.5)
    fs.panel(ax, 'c', dx=-0.26, dy=1.14)
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', type=int, default=None)
    args = ap.parse_args()
    fs.apply()
    OUT.mkdir(parents=True, exist_ok=True)

    names = ['v2_banc_full', 'v2_dn121_banc', 'v2_dn121_nograph', 'v2_dn121_random',
             'v2_abl_cnn4', 'v2_abl_noimagenet', 'v2_abl_noclahe', 'v2_abl_binaryhead',
             'v2_banc_bestoptic', 'v2_banc_bestoptic_att', 'v2_dn121_banc_rows']
    loaded = {n: load_run(n) for n in names}
    loaded = {k: v for k, v in loaded.items() if v}
    print(f'Runs with predictions: {", ".join(loaded)}')

    best = 'v2_banc_full' if 'v2_banc_full' in loaded else (
        'v2_dn121_banc' if 'v2_dn121_banc' in loaded else 'v2_dn121_nograph')

    if args.only in (None, 1):
        fs.save(figure1(loaded[best]), 'fig1_performance')
    if args.only in (None, 2):
        summ = {k: {'mean': v['res']['test']['mean_auroc_image']} for k, v in loaded.items()}
        old = json.load(open(ROOT / 'reports/analysis/test_prediction_evaluation.json'))
        summ['old_80k'] = {'mean': float(np.mean(
            [old['models']['banc80k_real'][t]['auroc_image'] for t in TASKS]))}
        comp = json.load(open(ROOT / 'reports/analysis/v2_run_comparison.json'))['paired']
        fs.save(figure2(summ, comp), 'fig2_what_changed')
    if args.only in (None, 3) and (ROOT / 'reports/analysis/graph_diagnostics.json').exists():
        fs.save(figure3(), 'fig3_connectome_diagnostics')
    if args.only in (None, 4):
        f = figure4(loaded[best])
        if f:
            fs.save(f, 'fig4_subgroups')
    if args.only in (None, 5):
        f = figure5()
        if f:
            fs.save(f, 'fig5_topology_test')
    if args.only in (None, 6):
        fs.save(figure6(), 'fig6_retinotopic_map')
    if args.only == 8:
        fs.save(figure_letter_v2(), 'letter_figure2', out_dir=OUT)
    if args.only == 7:
        f = figure_letter(); fs.save(f, 'letter_figure1', out_dir=OUT)
        print('  reservoir setting used (max pooled validation):', f._letter_setting)
    print(f'\nWritten to {OUT}')


if __name__ == '__main__':
    main()
