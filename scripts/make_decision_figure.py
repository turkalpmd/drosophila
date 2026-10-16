#!/usr/bin/env python3
"""
"From radiograph to diagnosis": the whole decision chain of the trained
connectome model on one patient with disease.

The chain is the model's own: the radiograph is encoded, written onto the 1,024
optic-lobe neurons, propagated through four message-passing layers, read out from
the descending, motor and visceral neurons, and turned into a predicted mean and
standard deviation for each of the three echocardiographic measurements. The
guideline threshold for the patient's sex then converts each predicted
distribution into a probability, and the label definitions combine them. Panels
f to h show that last step as it actually happens: a Gaussian and a cut-off.

    python3 scripts/make_decision_figure.py
    python3 scripts/make_decision_figure.py --case slvh --style light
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
from firing_common import (ROOT, COMP, COMP_COLOR, COMP_LABEL, COMP_SHORT, LABELS, palette, load_model,
                           deviation, geometry, pick_case, draw_brain, colour_key, footer)
sys.path.append(str(ROOT / 'src'))
from paths import IMAGES, RUNS                                              # noqa: E402
from dataset_v2 import get_dataloaders_v2, CONT_COLS, THRESHOLDS, CLAHE     # noqa: E402

BAR = ['#f87171', '#60a5fa', '#34d399']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='v2r_fly_s0')
    ap.add_argument('--case', default='composite', choices=['composite', 'slvh', 'dlv', 'negative'])
    ap.add_argument('--style', default='dark', choices=['dark', 'light'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--dpi', type=int, default=200)
    ap.add_argument('--row', type=int, default=None,
                    help='pin one test row instead of selecting by rule')
    ap.add_argument('--raw-image', action='store_true',
                    help='show the unprocessed JPEG instead of the image the network receives')
    ap.add_argument('--pick', default='decile', choices=['decile', 'max'],
                    help="'max' takes the single most confident case of that kind")
    ap.add_argument('--bare', action='store_true',
                    help='no title, no explanatory text: everything goes in the caption')
    ap.add_argument('--no-letters', action='store_true',
                    help='omit the panel letters, for use as one panel of a larger figure')
    args = ap.parse_args()

    C = palette(args.style)
    PL = (lambda s: '') if args.no_letters else (lambda s: s + '  ')   # panel-letter prefix
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.out) if args.out else ROOT / 'reports/figures/publication/decision_figure'
    out.parent.mkdir(parents=True, exist_ok=True)

    model, circuit, cfg, ck, remap = load_model(args.run, device)
    L = cfg['layers']
    G = geometry()
    rep, comp, x, y, ring, edges = G['rep'], G['comp'], G['x'], G['y'], G['ring'], G['edges']

    (_, _, test_loader), stats, _ = get_dataloaders_v2(batch_size=1, num_workers=2, seed=0)
    ds = test_loader.dataset
    te = ds.df.reset_index(drop=True)
    p = np.load(RUNS / args.run / 'test_preds.npz')['p']
    row_idx, rule = pick_case(te, p, args.case, seed=0, pick=args.pick)
    if args.row is not None:
        row_idx, rule = args.row, f'test row {args.row}, pinned by hand'
    p_cal = np.load(RUNS / args.run / 'test_preds.npz')['p_cal'][row_idx]
    row = te.iloc[row_idx]
    print(f"case row {row_idx}: patient {row.patient_id}, SLVH={int(row.slvh)} "
          f"DLV={int(row.dlv)}, P(comp)={p[row_idx, 2]:.3f}")

    img, clin, cont, ybin, thrz, meta = ds[row_idx]
    img, clin, thrz = img[None].to(device), clin[None].to(device), thrz[None].to(device)
    R = deviation(model, img, clin, thrz, remap[rep])
    dev, probs, exceed = R['dev'], R['probs'], R['exceed']
    hi = np.percentile(dev.ravel(), 97)
    act = np.clip(dev / max(hi, 1e-6), 0, 1) ** .5

    sd = np.array([stats[c]['std'] for c in CONT_COLS])
    mn = np.array([stats[c]['mean'] for c in CONT_COLS])
    mu_cm, sg_cm = R['mu'] * sd + mn, R['sigma'] * sd
    sx = 'M' if row.sex == 'M' else 'F'
    thr_cm = np.array([THRESHOLDS[c][sx] for c in CONT_COLS])
    true_cm = np.array([float(row[c]) for c in CONT_COLS])

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(17.5, 8.4 if args.bare else 9.4), dpi=args.dpi, facecolor=C['bg'])
    gs = gridspec.GridSpec(2, 5, width_ratios=[1.35, 1, 1, 1, 1], height_ratios=[1.12, 1],
                           left=.045, right=.978, top=.955 if args.bare else .845,
                           bottom=.105 if args.bare else .135, wspace=.20,
                           hspace=.20 if args.bare else .30)

    # a: the radiograph, large
    axr = fig.add_subplot(gs[0, 0])
    cxr = Image.open(IMAGES / row.cxr_filename).convert('L')
    # Panel a shows the image the network actually receives: contrast-limited adaptive
    # histogram equalisation, the same clip limit and tile grid as the data pipeline.
    if not args.raw_image:
        cxr = CLAHE()(cxr)
    axr.imshow(np.array(cxr), cmap='gray')
    axr.set_xticks([]); axr.set_yticks([])
    for sp in axr.spines.values():
        sp.set_color(COMP_COLOR['visual']); sp.set_linewidth(1.4)
    axr.set_title(PL('a') + 'Input radiograph', color=C['fg'], fontsize=11, fontweight='bold', pad=6)
    if not args.bare:
        axr.text(.02, .02, f"{int(row.age)}-year-old {'man' if sx == 'M' else 'woman'}\n"
                 f"echocardiography: IVSd {true_cm[0]:.2f}, LVPWd {true_cm[1]:.2f}, "
                 f"LVIDd {true_cm[2]:.2f} cm\ntrue labels: SLVH {int(row.slvh)}, DLV {int(row.dlv)}",
                 transform=axr.transAxes, color='#e2e8f0', fontsize=8.2, va='bottom',
                 bbox=dict(facecolor='#000000', alpha=.55, edgecolor='none', pad=3.2))

    # b-e: propagation
    reach = []
    for k in range(L):
        a1 = fig.add_subplot(gs[0, k + 1])
        draw_brain(a1, x, y, act[k + 1], comp, C, PL("bcde"[k]) + f'Layer {k + 1}',
                   ring=ring if k == 0 else None, titlesize=11)
        reached = (dev[k + 1] > .01).mean() * 100
        reach.append(float(reached))
        if not args.bare:
            a1.text(.5, -.045, f'{reached:.0f}% of drawn neurons carry image signal',
                    transform=a1.transAxes, ha='center', color=C['dim'], fontsize=7.6)

    # f-h: the decision, one Gaussian and one cut-off per measurement
    for j in range(3):
        axg = fig.add_subplot(gs[1, j]); axg.set_facecolor(C['panel'])
        lo = min(mu_cm[j] - 3.4 * sg_cm[j], thr_cm[j] - .35, true_cm[j] - .25)
        hi_ = max(mu_cm[j] + 3.4 * sg_cm[j], thr_cm[j] + .35, true_cm[j] + .25)
        gx = np.linspace(lo, hi_, 400)
        gy = np.exp(-.5 * ((gx - mu_cm[j]) / sg_cm[j]) ** 2)
        axg.plot(gx, gy, color=BAR[j], lw=2.0)
        over = gx >= thr_cm[j]
        axg.fill_between(gx[over], 0, gy[over], color=BAR[j], alpha=.38, lw=0)
        axg.fill_between(gx[~over], 0, gy[~over], color=BAR[j], alpha=.10, lw=0)
        axg.axvline(thr_cm[j], color=C['fg'], ls='--', lw=1.3)
        axg.axvline(true_cm[j], color='#facc15', ls='-', lw=1.6)
        axg.plot([true_cm[j]], [1.04], marker='v', color='#facc15', ms=6, clip_on=False)
        axg.text(thr_cm[j], 1.12, f'threshold {thr_cm[j]:.1f}', ha='center', va='bottom',
                 color=C['fg'], fontsize=7.4)
        axg.set_ylim(0, 1.48); axg.set_yticks([])
        axg.text(.02, .97, (f'{mu_cm[j]:.2f} ± {sg_cm[j]:.2f} cm\nP = {exceed[j]:.2f}' if args.bare else
                            f'predicted {mu_cm[j]:.2f} ± {sg_cm[j]:.2f} cm\n'
                            f'echocardiography {true_cm[j]:.2f} cm\nshaded tail  P = {exceed[j]:.2f}'),
                 transform=axg.transAxes, va='top', ha='left', color=C['fg'], fontsize=8.2,
                 linespacing=1.45)
        axg.tick_params(colors=C['dim'], labelsize=7.6)
        axg.set_xlabel('cm', color=C['dim'], fontsize=8)
        for sp in axg.spines.values():
            sp.set_color(C['grid'])
        axg.set_title(PL("fgh"[j]) + LABELS[j], color=C['fg'], fontsize=11,
                      fontweight='bold', pad=6, loc='left')

    # i: the readout hub alone
    axo = fig.add_subplot(gs[1, 3])
    ro = comp == 'readout'
    draw_brain(axo, x[ro], y[ro], act[L][ro], comp[ro], C,
               PL('i') + 'Readout hub at layer 4', scale=2.4, titlesize=11, lims='auto')
    share = dev[L][ro]
    top = np.sort(share)[::-1]
    frac = top[:int(.05 * len(top))].sum() / max(top.sum(), 1e-9)
    if not args.bare:
        axo.text(.5, -.045, f'its busiest 5% of neurons carry {frac*100:.0f}% of the readout signal',
                 transform=axo.transAxes, ha='center', color=C['dim'], fontsize=7.6)

    # j: the labels that follow
    axp = fig.add_subplot(gs[1, 4]); axp.set_facecolor(C['panel'])
    names = ['SLVH', 'DLV', 'Composite', 'Normal']
    truth = [int(row.slvh), int(row.dlv), int(row.composite_slvh_dlv),
             1 - int(row.composite_slvh_dlv)]
    shown = np.concatenate([probs, [1.0 - probs[2]]])
    ypos = np.arange(4)[::-1]
    axp.barh(ypos, shown, color=BAR + ['#94a3b8'], height=.58, alpha=.9)
    cal = np.concatenate([p_cal, [1.0 - p_cal[2]]])
    axp.scatter(cal, ypos, marker='D', s=26, facecolor=C['bg'], edgecolor=C['fg'],
                linewidth=1.1, zorder=5, label='after calibration')
    axp.legend(fontsize=7.4, frameon=False, labelcolor=C['fg'], loc='upper right',
               bbox_to_anchor=(1.0, -.10), handletextpad=.3, borderpad=.1)
    axp.axvline(.5, color=C['fg'], ls='--', lw=1.2)
    for k, (v, t) in enumerate(zip(shown, truth)):
        wide = v > .25
        axp.text(.018 if wide else max(v, cal[k]) + .035, ypos[k], f'{v:.2f}', va='center',
                 ha='left', color='#0f172a' if wide else C['fg'], fontsize=9.0, fontweight='bold')
        axp.text(1.04, ypos[k], f'true label {t}', va='center', color=C['dim'], fontsize=8.4)
    axp.set_yticks(ypos)
    axp.set_yticklabels(names, color=C['fg'], fontsize=9.4, rotation=35,
                        ha='right', rotation_mode='anchor')
    axp.set_xlim(0, 1.32); axp.set_xticks([0, .25, .5, .75, 1])
    axp.tick_params(colors=C['dim'], labelsize=7.6)
    axp.set_xlabel('predicted probability', color=C['dim'], fontsize=8)
    for sp in axp.spines.values():
        sp.set_color(C['grid'])
    axp.set_title(PL('j') + 'Predicted labels', color=C['fg'], fontsize=11,
                  fontweight='bold', pad=6, loc='left')
    if not args.bare:
        axp.text(.0, -.155, 'SLVH = IVSd or LVPWd above threshold\nDLV = LVIDd above threshold\n'
                 'composite = SLVH or DLV\ndashed line: the 0.50 operating point',
                 transform=axp.transAxes, ha='left', va='top', color=C['dim'], fontsize=7.4)

    if args.bare:
        colour_key(fig, .022, x0=.045, C=C, labels=COMP_SHORT)
    else:
        fig.suptitle('From a chest radiograph to a diagnosis, through the fruit-fly connectome',
                     color=C['fg'], fontsize=16, fontweight='bold', y=.972)
        fig.text(.045, .930,
                 f'Trained connectome model {args.run} on one held-out test patient selected by a rule '
                 f'fixed in advance ({rule}). Every quantity shown is the model’s own output.',
                 color=C['dim'], fontsize=9.2)
        colour_key(fig, .898, x0=.045, C=C)
        footer(fig, 'Brightness in b to e and i is the image-induced deviation of a neuron’s hidden '
               'state, ‖h(radiograph) − h(blank image)‖, square-root compressed on one scale shared by '
               'those panels; grey dots are neurons below the display threshold. The Gaussians in f to h '
               'are the model’s predicted mean and standard deviation for each measurement, and the '
               'shaded tail beyond the sex-specific guideline threshold is the probability it reports. '
               'The figure describes one decision; whether the fly wiring contributes to it is decided by '
               'the matched comparison and the reservoir analysis, and both find it no better than its '
               'rewirings.', C, y=.062, x=.045, width=250)

    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=args.dpi, facecolor=C['bg'])
    plt.close(fig)
    json.dump({'run': args.run, 'case': args.case, 'rule': rule, 'row': row_idx,
               'patient_id': str(row.patient_id), 'cxr': str(row.cxr_filename),
               'labels': {'slvh': int(row.slvh), 'dlv': int(row.dlv),
                          'composite': int(row.composite_slvh_dlv)},
               'measured_cm': [float(v) for v in true_cm],
               'predicted_cm': [float(v) for v in mu_cm],
               'predicted_sd_cm': [float(v) for v in sg_cm],
               'threshold_cm': [float(v) for v in thr_cm],
               'p_exceed': [float(v) for v in exceed], 'p_label': [float(v) for v in probs],
               'p_label_calibrated': [float(v) for v in p_cal], 'pick': args.pick, 'rule': rule,
               'panel_a_image': 'raw jpeg' if args.raw_image else 'CLAHE, as the network receives it',
               'pct_neurons_reached_per_layer': reach, 'readout_top5_share': float(frac)},
              open(f'{out}.json', 'w'), indent=1)
    print(f'Written {out}.png / .pdf / .json')


if __name__ == '__main__':
    main()
