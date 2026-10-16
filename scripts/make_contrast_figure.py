#!/usr/bin/env python3
"""
"Two patients": the same trained connectome model on a patient with severe left
ventricular hypertrophy and dilation, and on a patient with neither.

Both rows are the same network, the same weights and the same display scale, so
the difference between them is the difference the radiograph makes. The right
hand column subtracts the two, neuron by neuron, and shows where the network
separates the two patients.

    python3 scripts/make_contrast_figure.py
    python3 scripts/make_contrast_figure.py --style light
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent))
from firing_common import (ROOT, COMP, COMP_COLOR, COMP_SHORT, palette, load_model, deviation, geometry,
                           pick_case, draw_brain, colour_key, footer)
sys.path.append(str(ROOT / 'src'))
from paths import IMAGES, RUNS                                              # noqa: E402
from dataset_v2 import get_dataloaders_v2, CONT_COLS, THRESHOLDS            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='v2r_fly_s0')
    ap.add_argument('--style', default='dark', choices=['dark', 'light'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--dpi', type=int, default=200)
    ap.add_argument('--bare', action='store_true',
                    help='no title, no explanatory text: everything goes in the caption')
    args = ap.parse_args()

    C = palette(args.style)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.out) if args.out else ROOT / 'reports/figures/publication/contrast_figure'
    out.parent.mkdir(parents=True, exist_ok=True)

    model, circuit, cfg, ck, remap = load_model(args.run, device)
    L = cfg['layers']
    G = geometry()
    rep, comp, x, y, ring = G['rep'], G['comp'], G['x'], G['y'], G['ring']

    (_, _, test_loader), stats, _ = get_dataloaders_v2(batch_size=1, num_workers=2, seed=0)
    ds = test_loader.dataset
    te = ds.df.reset_index(drop=True)
    p = np.load(RUNS / args.run / 'test_preds.npz')['p']

    sd = np.array([stats[c]['std'] for c in CONT_COLS])
    mn = np.array([stats[c]['mean'] for c in CONT_COLS])

    cases = []
    used = set()
    for kind, title in (('composite', 'Hypertrophy and dilation'), ('negative', 'Neither')):
        row_idx, rule = pick_case(te, p, kind, seed=0, exclude=used)
        row = te.iloc[row_idx]; used.add(row.patient_id)
        img, clin, cont, ybin, thrz, meta = ds[row_idx]
        img, clin, thrz = img[None].to(device), clin[None].to(device), thrz[None].to(device)
        R = deviation(model, img, clin, thrz, remap[rep])
        sx = 'M' if row.sex == 'M' else 'F'
        cases.append(dict(kind=kind, title=title, row=row, row_idx=row_idx, rule=rule, R=R,
                          mu_cm=R['mu'] * sd + mn, sg_cm=R['sigma'] * sd, sex=sx,
                          thr=np.array([THRESHOLDS[c][sx] for c in CONT_COLS]),
                          true=np.array([float(row[c]) for c in CONT_COLS])))
        print(f"  {kind}: patient {row.patient_id}, SLVH={int(row.slvh)} DLV={int(row.dlv)}, "
              f"P(comp)={R['probs'][2]:.3f}")

    hi = np.percentile(np.concatenate([c['R']['dev'].ravel() for c in cases]), 97)
    for c in cases:
        c['act'] = np.clip(c['R']['dev'] / max(hi, 1e-6), 0, 1) ** .5

    diff = cases[0]['R']['dev'][L] - cases[1]['R']['dev'][L]
    dmax = np.percentile(np.abs(diff), 99)

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(17.0, 7.8 if args.bare else 8.8), dpi=args.dpi, facecolor=C['bg'])
    gs = gridspec.GridSpec(2, 6, width_ratios=[1.05, 1, 1, 1, 1, 1.15], left=.042, right=.962,
                           top=.955 if args.bare else .822,
                           bottom=.075 if args.bare else .125, wspace=.10, hspace=.16)

    tags = ['abcde', 'fghij']
    for r, c in enumerate(cases):
        row = c['row']
        axr = fig.add_subplot(gs[r, 0])
        axr.imshow(np.array(Image.open(IMAGES / row.cxr_filename).convert('L')), cmap='gray')
        axr.set_xticks([]); axr.set_yticks([])
        for sp in axr.spines.values():
            sp.set_color(COMP_COLOR['visual']); sp.set_linewidth(1.2)
        axr.set_title(f"{tags[r][0]}  {c['title']}", color=C['fg'], fontsize=11,
                      fontweight='bold', pad=5)
        axr.text(.02, .02, (f"P(composite) = {c['R']['probs'][2]:.2f}" if args.bare else
                            f"{int(row.age)}-year-old {'man' if c['sex'] == 'M' else 'woman'}\n"
                            f"IVSd {c['true'][0]:.2f} · LVPWd {c['true'][1]:.2f} · "
                            f"LVIDd {c['true'][2]:.2f} cm\nSLVH {int(row.slvh)} · DLV {int(row.dlv)}\n"
                            f"model P(composite) = {c['R']['probs'][2]:.2f}"),
                 transform=axr.transAxes, color='#e2e8f0', fontsize=7.8, va='bottom',
                 linespacing=1.45,
                 bbox=dict(facecolor='#000000', alpha=.58, edgecolor='none', pad=3))

        for k in range(L):
            a = fig.add_subplot(gs[r, k + 1])
            draw_brain(a, x, y, c['act'][k + 1], comp, C, f'{tags[r][k + 1]}  Layer {k + 1}',
                       ring=ring if k == 0 else None, titlesize=10)

    # difference panel, spanning both rows
    axd = fig.add_subplot(gs[:, 5]); axd.set_facecolor(C['panel'])
    o = np.argsort(np.abs(diff))
    sc = axd.scatter(x[o], y[o], c=diff[o], s=np.clip(np.abs(diff[o]) / max(dmax, 1e-9), .05, 1) * 26 + 1.6,
                     cmap='coolwarm', vmin=-dmax, vmax=dmax, lw=0)
    axd.set_xlim(-1.15, 1.15); axd.set_ylim(-1.12, 1.02)
    axd.set_xticks([]); axd.set_yticks([])
    for sp in axd.spines.values():
        sp.set_color(C['grid'])
    cb = fig.colorbar(sc, ax=axd, fraction=.038, pad=.015)
    cb.ax.set_title('diff.', color=C['fg'], fontsize=7.6, pad=4)
    cb.ax.tick_params(colors=C['dim'], labelsize=7.2)
    cb.outline.set_edgecolor(C['grid'])
    axd.set_title('k  Where the two patients differ', color=C['fg'], fontsize=11,
                  fontweight='bold', pad=5)
    share = {cn: float(np.abs(diff)[comp == cn].sum()) for cn in COMP}
    tot = sum(share.values())
    lead = sorted(share, key=share.get, reverse=True)[:2]
    if not args.bare:
        axd.text(.5, -.028, 'diseased minus healthy, after layer 4\n'
                 + ' and '.join(f'{k} {share[k] / max(tot, 1e-9) * 100:.0f}%' for k in lead)
                 + ' of the absolute difference',
                 transform=axd.transAxes, ha='center', va='top', color=C['dim'], fontsize=7.6)

    if args.bare:
        colour_key(fig, .022, x0=.042, C=C, labels=COMP_SHORT)
    else:
        fig.suptitle('The same fly-connectome network on two patients',
                     color=C['fg'], fontsize=15.5, fontweight='bold', y=.972)
        fig.text(.042, .930,
                 f'Trained connectome model {args.run}. Both patients are held-out test cases chosen by '
                 'rules fixed in advance: the top decile of P(composite) among patients with both labels,\n'
                 'and the bottom decile among patients with neither. Neither patient carries a pacemaker, '
                 'defibrillator or transplant.',
                 color=C['dim'], fontsize=9, va='top', linespacing=1.5)
        colour_key(fig, .872, x0=.042, C=C)
        footer(fig, 'Brightness is the image-induced deviation of a neuron’s hidden state, '
               '‖h(radiograph) − h(blank image)‖, square-root compressed on one scale shared by both rows, '
               'so the two rows are directly comparable. The two radiographs drive the same weights through the '
               'same wiring; what differs is the image. Whether the fly wiring is what makes the separation '
               'possible is a separate question, and the matched comparison and the reservoir analysis answer it: '
               'a rewired graph of the same size does as well.', C, y=.062, x=.042, width=215)

    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=args.dpi, facecolor=C['bg'])
    plt.close(fig)
    json.dump({'run': args.run,
               'cases': [{'kind': c['kind'], 'rule': c['rule'], 'row': int(c['row_idx']),
                          'patient_id': str(c['row'].patient_id), 'cxr': str(c['row'].cxr_filename),
                          'labels': {'slvh': int(c['row'].slvh), 'dlv': int(c['row'].dlv)},
                          'measured_cm': [float(v) for v in c['true']],
                          'predicted_cm': [float(v) for v in c['mu_cm']],
                          'p_label': [float(v) for v in c['R']['probs']]} for c in cases],
               'abs_difference_share': {k: float(v / max(tot, 1e-9)) for k, v in share.items()}},
              open(f'{out}.json', 'w'), indent=1)
    print(f'Written {out}.png / .pdf / .json')


if __name__ == '__main__':
    main()
