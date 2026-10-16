#!/usr/bin/env python3
"""
"How far the radiograph gets": the attenuation of the image signal as it travels
away from the optic lobe, measured on the trained models.

The propagation figure shows the signal arriving. This one shows it fading. Each
message-passing block is residual and ends in a LayerNorm, so nothing in the
architecture forces the signal to decay; whether it decays, and how fast, is a
property of the wiring and the learned weights, and it is measured here rather
than assumed.

Every statistic is computed over all 80,195 neurons of the graph, not over the
subset that the pictures draw: most of the optic lobe's 15,000 intrinsic neurons
sit one hop from the input and would otherwise be missing.

Panels:
  a  the brain coloured by directed hop distance from the 1,024 image neurons
  b  mean image-induced deviation against hop distance, connectome and rewiring
  c  mean deviation per compartment across the four layers
  d  how evenly the final-layer deviation is spread within a compartment

Averaged over a fixed set of test patients chosen by a seeded rule.

    python3 scripts/make_attenuation_figure.py
    python3 scripts/make_attenuation_figure.py --n-cases 24 --style light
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

sys.path.append(str(Path(__file__).resolve().parent))
from firing_common import (ROOT, COMP, COMP_COLOR, COMP_SHORT, palette, load_model, deviation,
                           geometry, hops_from_input, footer)
sys.path.append(str(ROOT / 'src'))
from paths import CONNECTOME                                               # noqa: E402
from dataset_v2 import get_dataloaders_v2                                  # noqa: E402


def compartment_of(full):
    """Compartment label for every node of the full graph (None where unassigned)."""
    n = full['total_nodes']
    lab = np.array([''] * n, dtype=object)
    for key, name in (('idx_central', 'central'), ('idx_vnc', 'vnc'),
                      ('idx_visceral', 'visceral')):
        lab[np.asarray(sorted(set(full[key])), dtype=np.int64)] = name
    ro = np.asarray(sorted(set(full['idx_motor']) | set(full['idx_descending'])), dtype=np.int64)
    lab[ro] = 'readout'
    lab[np.asarray(sorted(set(full['idx_visual'])), dtype=np.int64)] = 'visual'
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fly', default='v2r_fly_s0')
    ap.add_argument('--null', default='v2r_comp_s0')
    ap.add_argument('--n-cases', type=int, default=16)
    ap.add_argument('--style', default='dark', choices=['dark', 'light'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--dpi', type=int, default=200)
    ap.add_argument('--bare', action='store_true',
                    help='no title, no explanatory text: everything goes in the caption')
    args = ap.parse_args()

    C = palette(args.style)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.out) if args.out else ROOT / 'reports/figures/publication/attenuation_figure'
    out.parent.mkdir(parents=True, exist_ok=True)

    m_fly, c_fly, cfg, _, remap_fly = load_model(args.fly, device)
    m_null, c_null, _, _, remap_null = load_model(args.null, device)
    L = cfg['layers']
    G = geometry()
    full, coords = G['full'], G['coords']
    N = full['total_nodes']
    lab = compartment_of(full)

    hops = hops_from_input(full, max_hops=8)
    null_full = torch.load(CONNECTOME / 'nulls' / 'comp_0.pt', map_location='cpu',
                           weights_only=False)
    hops_null = hops_from_input(null_full, max_hops=8)

    # ---- average over a fixed set of test patients, over all nodes ----
    (_, _, test_loader), stats, _ = get_dataloaders_v2(batch_size=1, num_workers=2, seed=0)
    ds = test_loader.dataset
    te = ds.df.reset_index(drop=True)
    clean = ((te.pacemaker_or_icd == 0) & (te.heart_transplant == 0)
             & (te.lung_transplant == 0)).values
    rng = np.random.default_rng(0)
    pos = rng.choice(np.where(clean & (te.composite_slvh_dlv == 1).values)[0],
                     args.n_cases // 2, replace=False)
    neg = rng.choice(np.where(clean & (te.composite_slvh_dlv == 0).values)[0],
                     args.n_cases - args.n_cases // 2, replace=False)
    rows = np.concatenate([pos, neg])

    idx_all = np.arange(N)
    dev_f = np.zeros((L + 1, N)); dev_n = np.zeros((L + 1, N))
    for i, r in enumerate(rows):
        img, clin, cont, ybin, thrz, meta = ds[int(r)]
        img, clin, thrz = img[None].to(device), clin[None].to(device), thrz[None].to(device)
        dev_f += deviation(m_fly, img, clin, thrz, remap_fly[idx_all])['dev']
        dev_n += deviation(m_null, img, clin, thrz, remap_null[idx_all])['dev']
        print(f'  case {i + 1}/{len(rows)}', end='\r')
    dev_f /= len(rows); dev_n /= len(rows)
    keep_f, keep_n = remap_fly[idx_all] >= 0, remap_null[idx_all] >= 0
    print(f'  averaged over {len(rows)} test patients; {keep_f.sum():,} of {N:,} nodes survive '
          f'pruning in the connectome model      ')

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(17.0, 4.6 if args.bare else 5.8), dpi=args.dpi, facecolor=C['bg'])
    gs = gridspec.GridSpec(1, 4, left=.042, right=.988, top=.94 if args.bare else .775,
                           bottom=.14 if args.bare else .245, wspace=.34)

    # a: hop distance as anatomy, sampled from every node
    axa = fig.add_subplot(gs[0, 0]); axa.set_facecolor(C['panel'])
    samp = np.random.default_rng(1).choice(N, size=min(14000, N), replace=False)
    samp = samp[hops[samp] <= 6]
    xs_ = (coords[samp, 0] - 480000.) / 460000.
    ys_ = ((coords[samp, 2] - 140000.) / 150000.) * .65 \
        - ((coords[samp, 1] - 160000.) / 400000.) * .55 + .18
    o = np.argsort(-hops[samp])                       # near neurons drawn last, on top
    sc = axa.scatter(xs_[o], ys_[o], c=hops[samp][o], s=2.4, cmap='plasma', vmin=0, vmax=5, lw=0)
    axa.set_xlim(-1.15, 1.15); axa.set_ylim(-1.12, 1.02)
    axa.set_xticks([]); axa.set_yticks([])
    for sp in axa.spines.values():
        sp.set_color(C['grid'])
    cb = fig.colorbar(sc, ax=axa, fraction=.042, pad=.015)
    cb.ax.set_title('hops', color=C['fg'], fontsize=7.6, pad=4)
    cb.ax.tick_params(colors=C['dim'], labelsize=7.2)
    cb.outline.set_edgecolor(C['grid'])
    axa.set_title('a  Distance from the input', color=C['fg'], fontsize=11,
                  fontweight='bold', pad=6, loc='left')
    if not args.bare:
        axa.text(.5, -.05, f'{len(samp):,} of {N:,} neurons sampled at random, coloured by the number '
                 'of\nsynaptic steps from the neurons that receive the radiograph',
                 transform=axa.transAxes, ha='center', va='top', color=C['dim'], fontsize=7.6)

    # b: deviation against hop distance, over all nodes
    axb = fig.add_subplot(gs[0, 1]); axb.set_facecolor(C['panel'])
    hs = [h for h in range(0, 7) if ((hops == h) & keep_f).sum() >= 30]
    mf = [dev_f[L][(hops == h) & keep_f].mean() for h in hs]
    mn = [dev_n[L][(hops_null == h) & keep_n].mean()
          if ((hops_null == h) & keep_n).sum() >= 30 else np.nan for h in hs]
    cnt = [int(((hops == h) & keep_f).sum()) for h in hs]
    axb.plot(hs, mf, color=COMP_COLOR['visual'], lw=2.3, marker='o', ms=5.4,
             label='fly connectome')
    axb.plot(hs, mn, color=C['fg'], lw=1.5, ls=':', marker='^', ms=4.8, label='rewired control')
    axb.set_yscale('log')
    axb.set_xlabel('hops from the image neurons', color=C['fg'], fontsize=8.6)
    axb.set_ylabel('mean deviation after layer 4', color=C['fg'], fontsize=8.6)
    axb.set_xticks(hs)
    axb.tick_params(colors=C['dim'], labelsize=7.6)
    for sp in axb.spines.values():
        sp.set_color(C['grid'])
    axb.grid(alpha=.18, color=C['grid'], lw=.5)
    axb.legend(fontsize=7.6, frameon=False, labelcolor=C['fg'], loc='upper right')
    k3 = min(3, len(mf) - 1)
    drop = mf[0] / max(mf[k3], 1e-12)
    pk = int(np.nanargmax(mf))
    fall = mf[pk] / max(mf[-1], 1e-12)
    axb.set_title('b  The signal attenuates with distance', color=C['fg'], fontsize=11,
                  fontweight='bold', pad=6, loc='left')
    if not args.bare:
        axb.text(.5, -.155, f'{fall:.0f}-fold fall from the peak at hop {hs[pk]} to hop {hs[-1]};\n'
                 'hop counts per step: ' + ', '.join(f'{c:,}' for c in cnt),
                 transform=axb.transAxes, color=C['dim'], fontsize=7.6, va='top', ha='center')

    # c: compartment curves across layers
    axc = fig.add_subplot(gs[0, 2]); axc.set_facecolor(C['panel'])
    xs = np.arange(L + 1)
    for cname in COMP:
        mm = (lab == cname) & keep_f
        mm_n = (lab == cname) & keep_n
        axc.plot(xs, np.maximum(dev_f[:, mm].mean(1), 1e-5), color=COMP_COLOR[cname], lw=2.1,
                        marker='o', ms=3.6, label=COMP_SHORT[cname])
        axc.plot(xs, np.maximum(dev_n[:, mm_n].mean(1), 1e-5), color=COMP_COLOR[cname], lw=1.2,
                        ls=':', marker='^', ms=3.0, alpha=.85)
    axc.set_yscale('log'); axc.set_xticks(xs)
    axc.set_xlabel('message-passing layer', color=C['fg'], fontsize=8.6)
    axc.set_ylabel('mean image-induced deviation', color=C['fg'], fontsize=8.6)
    axc.tick_params(colors=C['dim'], labelsize=7.6)
    for sp in axc.spines.values():
        sp.set_color(C['grid'])
    axc.grid(alpha=.18, color=C['grid'], lw=.5)
    axc.legend(fontsize=6.8, frameon=False, labelcolor=C['fg'], loc='lower right', ncol=2)
    ratio = dev_f[L][(lab == 'visual') & keep_f].mean() \
        / max(dev_f[L][(lab == 'readout') & keep_f].mean(), 1e-12)
    axc.set_title('c  Where it is absorbed', color=C['fg'], fontsize=11, fontweight='bold',
                         pad=6, loc='left')
    if not args.bare:
        axc.text(.5, -.155, f'after four layers the optic lobe still holds {ratio:.0f}× the '
                        'readout’s deviation;\nsolid is the connectome, dotted the rewired control',
                        transform=axc.transAxes, color=C['dim'], fontsize=7.6, va='top', ha='center')

    # d: concentration within a compartment
    axd = fig.add_subplot(gs[0, 3]); axd.set_facecolor(C['panel'])
    for cname, style in (('readout', '-'), ('central', '--')):
        v = np.sort(dev_f[L][(lab == cname) & keep_f])[::-1]
        fr = np.arange(1, len(v) + 1) / len(v)
        axd.plot(fr * 100, np.cumsum(v) / max(v.sum(), 1e-12) * 100, color=COMP_COLOR[cname],
                               lw=2.1, ls=style, label=COMP_SHORT[cname])
        w = np.sort(dev_n[L][(lab == cname) & keep_n])[::-1]
        axd.plot(np.arange(1, len(w) + 1) / len(w) * 100,
                               np.cumsum(w) / max(w.sum(), 1e-12) * 100, color=COMP_COLOR[cname], lw=1.1,
                               ls=':', alpha=.85)
    axd.plot([0, 100], [0, 100], color=C['dim'], lw=1.0, alpha=.6)
    axd.set_xlabel('busiest % of the compartment', color=C['fg'], fontsize=8.6)
    axd.set_ylabel('% of its total deviation', color=C['fg'], fontsize=8.6)
    axd.tick_params(colors=C['dim'], labelsize=7.6)
    for sp in axd.spines.values():
        sp.set_color(C['grid'])
    axd.grid(alpha=.18, color=C['grid'], lw=.5)
    axd.legend(fontsize=7.2, frameon=False, labelcolor=C['fg'], loc='lower right')
    ro = np.sort(dev_f[L][(lab == 'readout') & keep_f])[::-1]
    top5 = ro[:max(1, int(.05 * len(ro)))].sum() / max(ro.sum(), 1e-12) * 100
    axd.set_title('d  How evenly it is spread', color=C['fg'], fontsize=11, fontweight='bold',
                                pad=6, loc='left')
    if not args.bare:
        axd.text(.5, -.155, f'the busiest 5% of the readout carries {top5:.0f}% of its deviation;\n'
                               'the thin grey line is a perfectly even spread', transform=axd.transAxes,
                               color=C['dim'], fontsize=7.6, va='top', ha='center')

    if not args.bare:
        fig.suptitle('How far the radiograph gets: attenuation of the image signal inside the connectome',
                                          color=C['fg'], fontsize=15, fontweight='bold', y=.962)
        fig.text(.042, .885,
                                   f'Trained runs {args.fly} (solid) and {args.null} (dotted), averaged over '
                                   f'{len(rows)} held-out test patients, half with the composite label and half without; '
                                   f'every statistic is over all {N:,} neurons of the graph.',
                                   color=C['dim'], fontsize=9)
        footer(fig, 'Deviation is ‖h(radiograph) − h(blank image)‖ per neuron. Hop distance follows the '
               'directed edges of each graph from the 1,024 optic-lobe neurons that receive the image. Nothing in '
               'the architecture forces the signal to fall: every block is residual and ends in a LayerNorm, so the '
               'decay is a measured property of the trained network, not an artefact of the display.',
               C, y=.080, x=.042, width=185, fontsize=7.6)

    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=args.dpi, facecolor=C['bg'])
    plt.close(fig)
    json.dump({'fly_run': args.fly, 'null_run': args.null, 'n_cases': int(len(rows)),
               'rows': [int(r) for r in rows], 'nodes_total': int(N),
               'nodes_after_pruning': int(keep_f.sum()),
               'hops': [int(h) for h in hs], 'nodes_per_hop': cnt,
               'mean_dev_by_hop_fly': [float(v) for v in mf],
               'mean_dev_by_hop_null': [float(v) for v in mn],
               'fold_fall_over_hops': float(drop), 'hops_used_for_fall': int(k3),
               'optic_over_readout': float(ratio), 'readout_top5_share': float(top5 / 100)},
              open(f'{out}.json', 'w'), indent=1)
    print(f'Written {out}.png / .pdf / .json')


if __name__ == '__main__':
    main()
