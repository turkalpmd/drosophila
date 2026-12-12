#!/usr/bin/env python3
"""
One chest radiograph passing through the fly connectome, and through the same neurons rewired within cell classes.
Drawn in two styles from the same data:

  dark    graphical abstract (dark ground, glowing neurons)                    -> graphical_abstract.{pdf,png}   (default)
  light   the same on a white ground                                           -> ms_fig4_connectome.{pdf,png}

Fig. 4 of the manuscript is a different figure: scripts/make_decision_process_figure.py.

Everything shown is measured on trained models of the matched comparison (default v2r_fly_s0 and v2r_comp_s0):
neuron positions are BANC soma positions; a neuron's brightness is the image-induced deviation of its state,
||h(radiograph) - h(blank image)||, square-root compressed on one scale shared by every brain in the figure.
The patient is chosen by a fixed rule (firing_common.pick_case), not by eye. Panel a shows an illustrative
public-domain radiograph (scripts/illustrative_radiograph.py), not the patient's: study images are under a data use
agreement and are not reproduced. --study-radiograph draws the patient's own image, for local use only.

    python3 scripts/make_hero_figure.py                 # graphical abstract
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import ConnectionPatch
from PIL import Image
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from paths import RUNS, IMAGES                                                                   # noqa: E402
import illustrative_radiograph                                                                   # noqa: E402
from dataset_v2 import get_dataloaders_v2, CONT_COLS, THRESHOLDS, CLAHE                          # noqa: E402
from firing_common import load_model, deviation, geometry, pick_case, COMP_COLOR, LABELS         # noqa: E402

PUB = ROOT / 'reports' / 'figures' / 'publication'
NO_POSITION = np.array([480000., 250000., 150000.])      # default coordinate of neurons without a soma position
STYLES = {
    'dark': dict(bg='#04060c', fg='#f1f5f9', dim='#7c8aa0', dust='#2a3446', quiet='#3b475c', track='#131a27', rule='#1f2937', glow=True,
                 comp=COMP_COLOR, slvh='#fb7185', dlv='#60a5fa', composite='#34d399', normal='#94a3b8', title_weight='bold', out='graphical_abstract'),
    'light': dict(bg='#ffffff', fg='#111827', dim='#6b7280', dust='#e3e7ee', quiet='#cbd2dc', track='#eef1f5', rule='#d1d5db', glow=False,
                  comp={'visual': '#0e9fb8', 'central': '#3b6fe0', 'vnc': '#7c4ddb', 'visceral': '#e0325a', 'readout': '#e39a0b'},
                  slvh='#D55E00', dlv='#0072B2', composite='#009E73', normal='#8a94a3', title_weight='normal', out='ms_fig4_connectome'),
}


def project(c):
    """Same 2-D projection of soma positions as firing_common.geometry."""
    return (c[:, 0] - 480000.) / 460000., ((c[:, 2] - 140000.) / 150000.) * .65 - ((c[:, 1] - 160000.) / 400000.) * .55 + .18


def brain(ax, G, act, S, dust=None, fibres=True, scale=1.0, fire=0.25, lims=(-1.12, 1.12, -1.08, 0.98)):
    """Neurons at their soma positions: quiet ones as small grey points, active ones coloured by cell class and
    sized by activity (with halos that add up to a glow on the dark ground)."""
    ax.set_facecolor('none')
    x, y, comp, edges = G['x'], G['y'], G['comp'], G['edges']
    if dust is not None:
        ax.scatter(dust[0], dust[1], c=S['dust'], s=0.35 * scale, alpha=.55 if S['glow'] else .9, lw=0, zorder=1, rasterized=True)
    if fibres:
        e = edges[(act[edges[:, 0]] > fire) & (act[edges[:, 1]] > fire)]
        seg = np.stack([np.stack([x[e[:, 0]], y[e[:, 0]]], 1), np.stack([x[e[:, 1]], y[e[:, 1]]], 1)], 1)
        cols = [(*to_rgb(S['comp'][c]), 0.20 if S['glow'] else 0.16) for c in comp[e[:, 0]]]
        ax.add_collection(LineCollection(seg, colors=cols, linewidths=.22 * scale, zorder=2, rasterized=True))
    q = act < fire
    ax.scatter(x[q], y[q], c=S['quiet'], s=0.9 * scale, alpha=.6 if S['glow'] else .9, lw=0, zorder=2, rasterized=True)
    h = ~q
    if h.any():
        order = np.argsort(act[h]); a = act[h][order]; x_, y_ = x[h][order], y[h][order]
        col = np.array([to_rgb(S['comp'][c]) for c in comp])[h][order]
        if S['glow']:
            ax.scatter(x_, y_, c=col, s=a * 70 * scale, alpha=.030, lw=0, zorder=3, rasterized=True)
            ax.scatter(x_, y_, c=col, s=a * 15 * scale, alpha=.13, lw=0, zorder=4, rasterized=True)
            ax.scatter(x_, y_, c=col + (1 - col) * 0.55, s=a * 2.4 * scale, alpha=.95, lw=0, zorder=5, rasterized=True)
        else:
            ax.scatter(x_, y_, c=col, s=a * 13 * scale, alpha=.10, lw=0, zorder=3, rasterized=True)
            ax.scatter(x_, y_, c=col, s=a * 2.6 * scale, alpha=.92, lw=0, zorder=5, rasterized=True)
    ax.set_xlim(lims[0], lims[1]); ax.set_ylim(lims[2], lims[3]); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def compute(args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (_, _, tl), stats, _ = get_dataloaders_v2(batch_size=1, num_workers=2, seed=0)
    ds = tl.dataset; te = ds.df.reset_index(drop=True)
    p_fly = np.load(RUNS / args.fly / 'test_preds.npz')['p']
    row_idx, rule = pick_case(te, p_fly, args.case, seed=0, pick=args.pick); row = te.iloc[row_idx]
    img, clin, cont, ybin, thrz, meta = ds[row_idx]
    img, clin, thrz = img[None].to(dev), clin[None].to(dev), thrz[None].to(dev)

    G_big = geometry(n_visual=1024, n_central=9000, n_vnc=4500, n_visceral=226, n_readout=2121, n_fibres=14000, seed=0)
    G_small = geometry()
    for G in (G_big, G_small):
        ok = ~np.all(G['coords'][G['rep']] == NO_POSITION, axis=1)
        G['x'] = np.where(ok, G['x'], np.nan); G['y'] = np.where(ok, G['y'], np.nan)
        G['edges'] = G['edges'][ok[G['edges'][:, 0]] & ok[G['edges'][:, 1]]]
    dust = project(G_big['coords'][~np.all(G_big['coords'] == NO_POSITION, axis=1)])
    res = {}
    for tag, run in (('fly', args.fly), ('null', args.null)):
        model, circuit, cfg, ck, remap = load_model(run, dev)
        res[tag] = {'big': deviation(model, img, clin, thrz, remap[G_big['rep']]), 'small': deviation(model, img, clin, thrz, remap[G_small['rep']])}
        del model; torch.cuda.empty_cache()
    hi = np.percentile(np.concatenate([res[t]['small']['dev'].ravel() for t in res]), 97)       # one scale for every brain
    sd = np.array([stats[c]['std'] for c in CONT_COLS]); mn = np.array([stats[c]['mean'] for c in CONT_COLS])
    R = res['fly']['big']
    return dict(G_big=G_big, G_small=G_small, dust=dust, res=res, hi=hi, rule=rule, L=R['dev'].shape[0] - 1,
                cxr=np.array(CLAHE()(Image.open(IMAGES / row.cxr_filename).convert('L'))) if args.study_radiograph else illustrative_radiograph.load(equalise=True),
                illustrative=not args.study_radiograph,
                mu_cm=R['mu'] * sd + mn, sg_cm=R['sigma'] * sd, thr_cm=np.array([THRESHOLDS[c]['M' if row.sex == 'M' else 'F'] for c in CONT_COLS]),
                true=[int(row.slvh), int(row.dlv), int(row.composite_slvh_dlv)])


def draw(D, S):
    G_big, G_small, res, L = D['G_big'], D['G_small'], D['res'], D['L']
    R = res['fly']['big']; mu_cm, sg_cm, thr_cm = D['mu_cm'], D['sg_cm'], D['thr_cm']
    act = lambda d: np.clip(d / max(D['hi'], 1e-6), 0, 1) ** .5
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'], 'pdf.fonttype': 42, 'savefig.dpi': 400})
    W, H = 7.2, 5.25
    fig = plt.figure(figsize=(W, H), facecolor=S['bg'])
    lab = lambda x, y, s, **kw: fig.text(x, y, s, color=kw.pop('color', S['fg']), fontsize=kw.pop('fs', 6.4), **kw)
    head = lambda x, letter, title, y=0.956: (lab(x, y, letter, fs=9.5, fontweight='bold'), lab(x + 0.024, y + 0.001, title, fs=7.2, fontweight=S['title_weight']))

    # a, the radiograph
    ax_r = fig.add_axes([0.022, 0.475, 0.245, 0.245 * W / H], zorder=3)
    ax_r.imshow(D['cxr'], cmap='gray'); ax_r.set_xticks([]); ax_r.set_yticks([])
    for s in ax_r.spines.values(): s.set_color(S['comp']['visual']); s.set_linewidth(1.0)
    head(0.022, 'a', 'Radiograph (illustrative)' if D['illustrative'] else 'Chest radiograph')
    keys = [('visual', 'Optic lobe (input neurons)'), ('central', 'Central brain'), ('vnc', 'Nerve cord'), ('visceral', 'Visceral'), ('readout', 'Readout (descending, motor)')]
    for i, (c, name) in enumerate(keys):
        fig.text(0.026, 0.425 - 0.026 * i, '●', color=S['comp'][c], fontsize=6.5, va='center')
        fig.text(0.042, 0.425 - 0.026 * i, name, color=S['dim'], fontsize=5.8, va='center')

    # b, the connectome, large; a sparse fan of lines marks where the image enters
    ax_b = fig.add_axes([0.262, 0.262, 0.505, 0.70])
    brain(ax_b, G_big, act(R['dev'][L]), S, dust=D['dust'], scale=1.7)
    head(0.272, 'b', 'Fly connectome after four rounds of message passing')
    ring = G_big['ring']; ring = ring[np.isfinite(G_big['x'][ring])]
    for k in np.random.default_rng(1).choice(ring, 70, replace=False):
        near = G_big['x'][k] < 0
        fig.add_artist(ConnectionPatch(xyA=(1.0, np.random.default_rng(int(k)).uniform(0.06, 0.94)), coordsA=ax_r.transAxes, xyB=(G_big['x'][k], G_big['y'][k]),
                                       coordsB=ax_b.transData, color=S['comp']['visual'], lw=0.3, alpha=(0.30 if near else 0.12) if S['glow'] else (0.42 if near else 0.16), zorder=1))

    # c, the decision: three predicted measurements, then the label probabilities
    head(0.772, 'c', 'Decision')
    mcol = [S['slvh'], S['slvh'], S['dlv']]
    for j in range(3):
        ax = fig.add_axes([0.782, 0.822 - j * 0.143, 0.205, 0.090], facecolor=S['bg'])
        xs = np.linspace(mu_cm[j] - 3.4 * sg_cm[j], mu_cm[j] + 3.4 * sg_cm[j], 300); pdf = norm.pdf(xs, mu_cm[j], sg_cm[j])
        for lw, al in (((4.5, .10), (2.4, .22), (1.0, 1.0)) if S['glow'] else ((1.1, 1.0),)): ax.plot(xs, pdf, color=mcol[j], lw=lw, alpha=al, solid_capstyle='round')
        ax.fill_between(xs, pdf, where=xs >= thr_cm[j], color=mcol[j], alpha=.38 if S['glow'] else .28, lw=0)
        ax.axvline(thr_cm[j], color=S['fg'], lw=0.6, ls=(0, (3, 2)))
        ax.set_yticks([]); ax.set_ylim(0, pdf.max() * 1.25); ax.tick_params(axis='x', colors=S['dim'], labelsize=4.8, length=1.5, width=0.4, pad=1.5)
        for s in ('top', 'left', 'right'): ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color(S['dim']); ax.spines['bottom'].set_linewidth(0.4)
        ax.text(0.0, 1.02, f'{LABELS[j]} (cm)', transform=ax.transAxes, color=S['fg'], fontsize=5.8, va='bottom')
        ax.text(1.0, 1.02, f'P(> {thr_cm[j]:g}) = {R["exceed"][j]:.2f}', transform=ax.transAxes, color=mcol[j], fontsize=5.8, va='bottom', ha='right')
    probs = list(R['probs']) + [1 - R['probs'][2]]; truth = D['true'] + [1 - D['true'][2]]
    rows = [('SLVH', S['slvh']), ('DLV', S['dlv']), ('Composite', S['composite']), ('Normal', S['normal'])]
    ax = fig.add_axes([0.838, 0.262, 0.118, 0.128], facecolor=S['bg'])
    for j, (name, col) in enumerate(rows):
        yy = 3 - j
        ax.barh(yy, 1, color=S['track'], height=0.62, lw=0); ax.barh(yy, probs[j], color=col, height=0.62, lw=0)
        ax.text(-0.05, yy, name, color=S['fg'], fontsize=5.6, va='center', ha='right')
        inside = probs[j] > 0.72
        ax.text(probs[j] - 0.04 if inside else probs[j] + 0.04, yy, f'{probs[j]:.2f}', color='white' if inside else S['fg'], fontsize=5.4, va='center', ha='right' if inside else 'left', fontweight='bold')
        ax.text(1.07, yy, 'yes' if truth[j] else 'no', color=S['fg'] if truth[j] else S['dim'], fontsize=5.4, va='center')
    ax.set_xlim(0, 1); ax.set_ylim(-0.5, 3.5); ax.axis('off')
    lab(0.782, 0.404, 'Predicted probability', fs=5.6, color=S['dim']); lab(0.962, 0.404, 'True', fs=5.6, color=S['dim'])

    # d and e, layer by layer: connectome against the rewired control
    w, h, y0 = 0.111, 0.111 * W / H * 0.92, 0.045
    for g, (tag, title, x0) in enumerate((('fly', 'Fly connectome', 0.022), ('null', 'Rewired within cell classes', 0.512))):
        Sm = res[tag]['small']
        for k in range(L):
            ax = fig.add_axes([x0 + k * (w + 0.008), y0, w, h])
            brain(ax, G_small, act(Sm['dev'][k + 1]), S, fibres=False, scale=0.42)
            ax.text(0.5, -0.03, f'layer {k + 1}', transform=ax.transAxes, color=S['dim'], fontsize=5.4, ha='center', va='top')
        head(x0, 'de'[g], title, y=y0 + h + 0.022)
        lab(x0 + 4 * (w + 0.008) - 0.008, y0 + h + 0.023, f"P(composite) = {Sm['probs'][2]:.2f}", fs=6.0, ha='right', color=S['composite'])
    fig.add_artist(plt.Line2D([0.5, 0.5], [y0 - 0.02, y0 + h + 0.045], color=S['rule'], lw=0.6))
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fly', default='v2r_fly_s0'); ap.add_argument('--null', default='v2r_comp_s0')
    ap.add_argument('--case', default='composite'); ap.add_argument('--pick', default='max')
    ap.add_argument('--style', default='dark', choices=['both', 'light', 'dark'])
    ap.add_argument('--study-radiograph', action='store_true', help="draw the patient's own radiograph in panel a (data use agreement: do not distribute)")
    args = ap.parse_args()
    D = compute(args); PUB.mkdir(parents=True, exist_ok=True)
    for name in (['light', 'dark'] if args.style == 'both' else [args.style]):
        S = STYLES[name]; fig = draw(D, S)
        out = S['out'] if D['illustrative'] else S['out'] + '_study_radiograph'              # the study image is never written under the delivered name
        for ext in ('png', 'pdf'):
            fig.savefig(PUB / f"{out}.{ext}", dpi=400, facecolor=S['bg'])
        plt.close(fig); print(f"Written {PUB / out}.png / .pdf")

if __name__ == '__main__':
    main()
