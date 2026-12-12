#!/usr/bin/env python3
"""
Fig. 4 of the manuscript: how the model reaches a decision, step by step, for one test patient, and how often the
same decision is reached after rewiring, for every test patient.

  a  an illustrative public-domain radiograph (not the patient's, which is under a data use agreement and is not
     reproduced; see scripts/illustrative_radiograph.py), with the 7 x 7 grid of the encoder's output
  b  what the graph receives: the change in each of the 49 feature vectors caused by the radiograph
  c  where the tokens are written: the 1,024 input neurons at their soma positions, coloured by the image position
     of the token each one receives
  d  the image-induced change in neuron states after each message-passing layer
  e  the same quantity averaged by region, for the connectome and for the rewired control
  f  the predicted distributions of the three echocardiographic measurements, with thresholds and measured values
  g  the resulting label probabilities, with a normal ventricle as one minus the composite, and the true labels
  h  composite probability from the connectome model against the rewired model, all test patients

Everything is measured on trained models of the matched comparison (default v2r_fly_s0, v2r_comp_s0; v2r_fly_s1 as
the between-run reference in h). The patient is chosen by a fixed rule (firing_common.pick_case). Panels b to h are
computed from that patient's radiograph whatever panel a shows.

    python3 scripts/make_decision_process_figure.py      # reports/figures/publication/ms_fig4_decision_process.{pdf,png,json}
    python3 scripts/make_decision_process_figure.py --study-radiograph    # panel a shows the patient's radiograph: local use only

The sidecar JSON holds aggregate values only (no patient identifier).
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch
from PIL import Image
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import figstyle as fs                                                                             # noqa: E402
from paths import RUNS, IMAGES                                                                    # noqa: E402
from dataset_v2 import get_dataloaders_v2, CONT_COLS, THRESHOLDS, CLAHE                           # noqa: E402
from firing_common import load_model, deviation, geometry, pick_case, LABELS                      # noqa: E402
from make_hero_figure import brain, project, STYLES, NO_POSITION                                  # noqa: E402
import illustrative_radiograph                                                                    # noqa: E402

S = STYLES['light']; REG = S['comp']
REGIONS = [('visual', 'Input neurons (optic lobe)'), ('central', 'Central brain'), ('vnc', 'Nerve cord'), ('visceral', 'Visceral'), ('readout', 'Readout')]
W, H = 7.2, 6.05                                              # inches (183 x 154 mm)
# image position -> colour: warm on the left of the image, cool on the right; lighter at the top
CORNER = {'tl': to_rgb('#E69F00'), 'tr': to_rgb('#56B4E9'), 'bl': to_rgb('#D55E00'), 'br': to_rgb('#0072B2')}


def position_colour(r, c, n=32):
    u, v = np.asarray(c) / (n - 1), np.asarray(r) / (n - 1)
    f = lambda k: np.array(CORNER[k])[None, :]
    return (1 - u)[:, None] * (1 - v)[:, None] * f('tl') + u[:, None] * (1 - v)[:, None] * f('tr') + (1 - u)[:, None] * v[:, None] * f('bl') + u[:, None] * v[:, None] * f('br')


def patient_level(run):
    z = np.load(RUNS / run / 'test_preds.npz')
    d = pd.DataFrame({'pid': z['patient'], 'p': z['p'][:, 2]}).groupby('pid').p.mean()
    return d


def compute(args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (_, _, tl), stats, _ = get_dataloaders_v2(batch_size=1, num_workers=2, seed=0)
    ds = tl.dataset; te = ds.df.reset_index(drop=True)
    p_fly = np.load(RUNS / args.fly / 'test_preds.npz')['p']
    row_idx, rule = pick_case(te, p_fly, args.case, seed=0, pick=args.pick); row = te.iloc[row_idx]
    img, clin, cont, ybin, thrz, meta = ds[row_idx]
    img, clin, thrz = img[None].to(dev), clin[None].to(dev), thrz[None].to(dev)

    G = geometry()
    ok = ~np.all(G['coords'][G['rep']] == NO_POSITION, axis=1)
    G['x'] = np.where(ok, G['x'], np.nan); G['y'] = np.where(ok, G['y'], np.nan)
    full = G['full']; coords = G['coords']
    out = {}
    for tag, run in (('fly', args.fly), ('null', args.null)):
        model, circuit, cfg, ck, remap = load_model(run, dev)
        R = deviation(model, img, clin, thrz, remap[G['rep']])
        sets = {'visual': circuit['idx_visual'], 'central': circuit['idx_central'], 'vnc': circuit['idx_vnc'], 'visceral': circuit['idx_visceral'],
                'readout': sorted(set(circuit['idx_descending']) | set(circuit['idx_motor']))}
        R['by_region'] = {k: R['dev_all'][:, np.asarray(v, dtype=np.int64)].mean(1) for k, v in sets.items()}
        if tag == 'fly':
            with torch.no_grad():
                t7 = model.token_proj(model.encoder(img)); t0 = model.token_proj(model.encoder(torch.zeros_like(img)))
                R['tok7'] = (t7 - t0).norm(dim=1)[0].cpu().numpy()
                up = lambda t: F.interpolate(t, size=(model.token_grid, model.token_grid), mode='bilinear', align_corners=False)
                R['tok32'] = (up(t7) - up(t0)).norm(dim=1)[0].cpu().numpy()
        out[tag] = R; del model; torch.cuda.empty_cache()

    # token i (row i // 32, column i % 32) is written to the i-th input neuron in index order
    inp = np.asarray(sorted(set(int(i) for i in full['idx_visual'])), dtype=np.int64)
    has = ~np.all(coords[inp] == NO_POSITION, axis=1)
    r, c = np.divmod(np.arange(len(inp)), 32)
    um = coords[inp] / 1000.0                                                     # nm -> micrometres
    grid = np.arange(1024).reshape(32, 32); pairs = np.r_[np.c_[grid[:, :-1].ravel(), grid[:, 1:].ravel()], np.c_[grid[:-1].ravel(), grid[1:].ravel()]]
    pairs = pairs[has[pairs[:, 0]] & has[pairs[:, 1]]]
    d_adj = np.linalg.norm(um[pairs[:, 0]] - um[pairs[:, 1]], axis=1)
    rng = np.random.default_rng(0); idx = np.flatnonzero(has); a, b = rng.choice(idx, 20000), rng.choice(idx, 20000)
    d_rand = np.linalg.norm(um[a] - um[b], axis=1)

    pf, pn, pf2 = patient_level(args.fly), patient_level(args.null), patient_level(args.fly2)
    pid_row = int(np.load(RUNS / args.fly / 'test_preds.npz')['patient'][row_idx])
    sd = np.array([stats[c_]['std'] for c_ in CONT_COLS]); mn = np.array([stats[c_]['mean'] for c_ in CONT_COLS])
    Rf = out['fly']
    return dict(G=G, res=out, hi=np.percentile(np.concatenate([out[t]['dev'].ravel() for t in out]), 97), rule=rule, L=Rf['dev'].shape[0] - 1,
                cxr=np.array(CLAHE()(Image.open(IMAGES / row.cxr_filename).convert('L'))) if args.study_radiograph else illustrative_radiograph.load(equalise=True),
                illustrative=not args.study_radiograph,
                inp_xy=project(coords[inp]), inp_has=has, tok_rc=(r, c), d_adj=d_adj, d_rand=d_rand,
                mu_cm=Rf['mu'] * sd + mn, sg_cm=Rf['sigma'] * sd, thr_cm=np.array([THRESHOLDS[c_]['M' if row.sex == 'M' else 'F'] for c_ in CONT_COLS]),
                meas_cm=np.array([float(row[c_]) for c_ in CONT_COLS]), true=[int(row.slvh), int(row.dlv), int(row.composite_slvh_dlv)],
                pf=pf, pn=pn, pf2=pf2, example=(float(pf.loc[pid_row]), float(pn.loc[pid_row])),
                rho_rewired=float(spearmanr(pf.values, pn.loc[pf.index].values)[0]), rho_seed=float(spearmanr(pf.values, pf2.loc[pf.index].values)[0]))


def draw(D):
    fs.apply()
    fig = plt.figure(figsize=(W, H))
    axi = lambda x, y, w, h, **kw: fig.add_axes([x / W, y / H, w / W, h / H], **kw)

    def title(letter, text, x, y):
        """Panel letter and title at a position given in inches."""
        fig.text(x / W, y / H, fs.letter(letter), fontsize=9, fontweight='bold', va='bottom', ha='left')
        fig.text((x + 0.16) / W, (y + 0.012) / H, text, fontsize=7, va='bottom', ha='left')

    def arrow(x0, x1, y):
        fig.add_artist(FancyArrowPatch((x0 / W, y / H), (x1 / W, y / H), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=7, lw=0.8, color='0.45'))

    def grid7(ax, alpha):
        for k in range(1, 7):
            ax.axhline(k, color='white', lw=0.3, alpha=alpha); ax.axvline(k, color='white', lw=0.3, alpha=alpha)
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values(): s_.set_visible(True); s_.set_linewidth(0.6); s_.set_color('0.3')

    G, res, L = D['G'], D['res'], D['L']; Rf = res['fly']
    act = lambda d: np.clip(d / max(D['hi'], 1e-6), 0, 1) ** .5
    T1, T2, T3 = 5.78, 3.66, 1.62                                                  # title baselines of the three rows (inches)

    # ---------------------------------------------------------------- a  radiograph with the encoder's grid
    ax = axi(0.20, T1 - 1.56, 1.50, 1.50)
    ax.imshow(D['cxr'], cmap='gray', vmin=0, vmax=255, extent=(0, 7, 7, 0)); grid7(ax, 0.45)
    title('a', 'Radiograph (illustrative)' if D['illustrative'] else 'Radiograph', 0.20, T1)
    ax.text(0.5, -0.04, 'grid: the 7 \u00d7 7 cells of the encoder output', transform=ax.transAxes, ha='center', va='top', fontsize=5.3, color='0.35')

    # ---------------------------------------------------------------- b  what the graph receives
    ax = axi(2.22, T1 - 1.24, 1.18, 1.18)
    im = ax.imshow(Rf['tok7'], cmap='viridis', extent=(0, 7, 7, 0)); grid7(ax, 0.6)
    cax = axi(2.22, T1 - 1.38, 1.18, 0.055); cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.2, length=1.5, width=0.4, pad=1); cb.set_label('change from a blank image (a.u.)', fontsize=5.6, labelpad=1.5)
    title('b', 'Encoder output: 49 vectors', 2.06, T1)
    arrow(1.76, 2.14, T1 - 0.66); arrow(3.47, 3.85, T1 - 0.66)

    # ---------------------------------------------------------------- c  where the tokens are written
    x, y = D['inp_xy']; has = D['inp_has']; r, c = D['tok_rc']
    ax = axi(3.90, T1 - 1.60, 2.42, 1.56); ax.set_facecolor('none')
    ax.scatter(G['x'], G['y'], c='#e4e7ed', s=0.8, lw=0, rasterized=True, zorder=1)
    ax.scatter(x[has], y[has], c=position_colour(r[has], c[has]), s=4.0, lw=0, rasterized=True, zorder=3)
    pad = 0.06; ax.set_xlim(np.nanmin(x[has]) - pad, np.nanmax(x[has]) + pad); ax.set_ylim(np.nanmin(y[has]) - pad, np.nanmax(y[has]) + pad); ax.axis('off')
    title('c', 'Tokens written onto 1,024 optic-lobe neurons', 3.90, T1)
    key = axi(6.44, T1 - 0.74, 0.56, 0.56)
    rr, cc = np.divmod(np.arange(1024), 32); key.imshow(position_colour(rr, cc).reshape(32, 32, 3), extent=(0, 1, 1, 0)); key.set_xticks([]); key.set_yticks([])
    for s_ in key.spines.values(): s_.set_visible(True); s_.set_linewidth(0.4); s_.set_color('0.3')
    fig.text(6.72 / W, (T1 - 0.14) / H, 'token position\nin the image', fontsize=5.3, color='0.25', ha='center', va='bottom', linespacing=1.15)
    fig.text(6.40 / W, (T1 - 0.86) / H, f"Soma distance, median:\nadjacent tokens\n{np.median(D['d_adj']):.0f} \u00b5m\nrandom pairs\n{np.median(D['d_rand']):.0f} \u00b5m",
             fontsize=5.2, color='0.25', va='top', linespacing=1.3)

    # ---------------------------------------------------------------- d  propagation, layer by layer
    w = 1.10
    for k in range(L):
        ax = axi(0.14 + k * (w + 0.06), T2 - 1.10, w, w * 0.92)
        brain(ax, G, act(Rf['dev'][k + 1]), S, fibres=False, scale=0.58)
        reached = 100 * float((Rf['dev'][k + 1] > 0.25 ** 2 * D['hi']).mean())
        ax.text(0.5, -0.01, f'layer {k + 1}', transform=ax.transAxes, ha='center', va='top', fontsize=6.2)
        ax.text(0.5, -0.125, f'{reached:.0f}% reached', transform=ax.transAxes, ha='center', va='top', fontsize=5.4, color='0.4')
    title('d', 'Change in neuron states caused by the radiograph, layer by layer', 0.20, T2)
    for i, (key_, name) in enumerate(REGIONS):
        fig.text((0.30 + i * 0.93) / W, (T2 - 1.46) / H, '\u25cf', color=REG[key_], fontsize=6, va='center')
        fig.text((0.42 + i * 0.93) / W, (T2 - 1.46) / H, name.replace(' (optic lobe)', ''), color='0.3', fontsize=5.4, va='center')

    # ---------------------------------------------------------------- e  the same quantity by region
    ax = axi(5.36, T2 - 1.16, 1.66, 1.06)
    for key_, name in REGIONS:
        for tag, ls, mk in (('fly', '-', 'o'), ('null', (0, (3, 2)), None)):
            v = res[tag]['by_region'][key_]; xs = np.arange(len(v)); m = v > 1e-6
            ax.plot(xs[m], v[m], ls=ls, color=REG[key_], lw=1.0 if tag == 'fly' else 0.8, marker=mk, ms=2.2, alpha=1 if tag == 'fly' else 0.75)
    ax.set_yscale('log'); ax.set_xticks(range(L + 1)); ax.tick_params(labelsize=5.6)
    ax.set_xlabel('Layer', fontsize=6.4, labelpad=1.5); ax.set_ylabel('Mean change (a.u.)', fontsize=6.4, labelpad=1.5)
    hx = [plt.Line2D([], [], color='0.3', lw=1.0, marker='o', ms=2.2), plt.Line2D([], [], color='0.3', lw=0.8, ls=(0, (3, 2)))]
    ax.legend(hx, ['connectome', 'rewired'], loc='lower right', fontsize=5.2, handlelength=1.8, labelspacing=0.25, borderaxespad=0.2)
    title('e', 'Mean change by region', 4.92, T2)

    # ---------------------------------------------------------------- f  predicted measurements
    mcol = [S['slvh'], S['slvh'], S['dlv']]
    for j in range(3):
        ax = axi(0.28 + j * 1.20, T3 - 1.16, 1.02, 0.94)
        mu, sg, thr = D['mu_cm'][j], D['sg_cm'][j], D['thr_cm'][j]
        xs = np.linspace(mu - 3.4 * sg, mu + 3.4 * sg, 300); pdf = norm.pdf(xs, mu, sg)
        ax.plot(xs, pdf, color=mcol[j], lw=1.1); ax.fill_between(xs, pdf, where=xs >= thr, color=mcol[j], alpha=.28, lw=0)
        ax.axvline(thr, color='0.15', lw=0.6, ls=(0, (3, 2)))
        ax.plot(D['meas_cm'][j], 0, marker='^', color='0.1', ms=4.0, clip_on=False, zorder=5)
        ax.set_yticks([]); ax.set_ylim(0, pdf.max() * 1.08); ax.spines['left'].set_visible(False); ax.tick_params(labelsize=5.6)
        ax.set_xlabel(f'{LABELS[j]} (cm)', fontsize=6.4, labelpad=1.5)
        ax.text(0.5, 1.03, f'P(> {thr:g} cm) = {Rf["exceed"][j]:.2f}', transform=ax.transAxes, ha='center', va='bottom', fontsize=5.6, color=mcol[j])
    title('f', 'Predicted measurements', 0.20, T3)

    # ---------------------------------------------------------------- g  label probabilities
    ax = axi(4.38, T3 - 1.10, 0.84, 0.92)
    probs = list(Rf['probs']) + [1 - Rf['probs'][2]]; truth = D['true'] + [1 - D['true'][2]]
    rows = [('SLVH', S['slvh']), ('DLV', S['dlv']), ('Composite', S['composite']), ('Normal', S['normal'])]
    for j, (name, col) in enumerate(rows):
        yy = 3 - j
        ax.barh(yy, 1, color=S['track'], height=0.62, lw=0); ax.barh(yy, probs[j], color=col, height=0.62, lw=0)
        ax.text(-0.05, yy, name, fontsize=5.8, va='center', ha='right')
        inside = probs[j] > 0.72
        ax.text(probs[j] - 0.04 if inside else probs[j] + 0.04, yy, f'{probs[j]:.2f}', color='white' if inside else '0.1', fontsize=5.6, va='center', ha='right' if inside else 'left', fontweight='bold')
        ax.text(1.08, yy, 'yes' if truth[j] else 'no', color='0.1' if truth[j] else '0.5', fontsize=5.6, va='center')
    ax.set_xlim(0, 1); ax.set_ylim(-0.5, 3.5); ax.axis('off')
    ax.text(1.08, 3.62, 'true', fontsize=5.4, color='0.4', va='bottom')
    title('g', 'Label probabilities', 3.86, T3)

    # ---------------------------------------------------------------- h  the same decision after rewiring
    ax = axi(5.92, T3 - 1.16, 1.04, 1.04)
    pf, pn = D['pf'], D['pn'].loc[D['pf'].index]
    ax.plot([0, 1], [0, 1], color='0.6', lw=0.6, zorder=1)
    ax.scatter(pf.values, pn.values, s=1.5, color='0.25', alpha=0.25, lw=0, rasterized=True, zorder=2)
    ax.plot(*D['example'], marker='o', ms=4.2, mfc='none', mec=fs.OKABE_ITO['vermillion'], mew=1.0, zorder=4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=5.6)
    ax.set_xlabel('P(composite), connectome', fontsize=6.2, labelpad=1.5); ax.set_ylabel('P(composite), rewired', fontsize=6.2, labelpad=1.5)
    ax.text(0.97, 0.05, f"\u03c1 = {D['rho_rewired']:.2f}\ntwo connectome\nruns: {D['rho_seed']:.2f}", transform=ax.transAxes, va='bottom', ha='right', fontsize=5.3, linespacing=1.25)
    title('h', 'All test patients', 5.50, T3)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fly', default='v2r_fly_s0'); ap.add_argument('--null', default='v2r_comp_s0'); ap.add_argument('--fly2', default='v2r_fly_s1')
    ap.add_argument('--case', default='composite'); ap.add_argument('--pick', default='max')
    ap.add_argument('--study-radiograph', action='store_true', help="draw the patient's own radiograph in panel a (data use agreement: do not distribute)")
    args = ap.parse_args()
    D = compute(args); fig = draw(D)
    fs.save(fig, 'ms_fig4_decision_process' if D['illustrative'] else 'ms_fig4_decision_process_study_radiograph')
    if not D['illustrative']:
        return                                                                    # the sidecar belongs to the distributed figure
    Rf = D['res']['fly']; L = D['L']
    json.dump({'panel_a': illustrative_radiograph.CREDIT + '; not the patient of panels b to h', 'fly_run': args.fly, 'null_run': args.null, 'second_fly_run': args.fly2, 'rule': D['rule'], 'labels': dict(zip(['slvh', 'dlv', 'composite'], D['true'])),
               'n_input_neurons': int(len(D['inp_has'])), 'input_neurons_with_position': int(D['inp_has'].sum()),
               'adjacent_token_soma_distance_um_median': float(np.median(D['d_adj'])), 'random_pair_soma_distance_um_median': float(np.median(D['d_rand'])),
               'pct_drawn_neurons_reached_per_layer': [float(100 * (Rf['dev'][k + 1] > 0.25 ** 2 * D['hi']).mean()) for k in range(L)],
               'mean_change_by_region_fly': {k: v.tolist() for k, v in Rf['by_region'].items()}, 'mean_change_by_region_rewired': {k: v.tolist() for k, v in D['res']['null']['by_region'].items()},
               'predicted_cm': D['mu_cm'].tolist(), 'predicted_sd_cm': D['sg_cm'].tolist(), 'threshold_cm': D['thr_cm'].tolist(),
               'p_exceed': Rf['exceed'].tolist(), 'p_label_fly': Rf['probs'].tolist(), 'p_normal_fly': float(1 - Rf['probs'][2]), 'p_label_rewired': D['res']['null']['probs'].tolist(),
               'n_test_patients': int(len(D['pf'])), 'spearman_fly_vs_rewired': D['rho_rewired'], 'spearman_fly_vs_second_fly_run': D['rho_seed']},
              open(fs.PUBLICATION / 'ms_fig4_decision_process.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
