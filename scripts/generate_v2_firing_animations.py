#!/usr/bin/env python3
"""
Firing animations for a trained v2 graph model.

Same visual language as archive/v1_reports/figures/real_model_firing_animations (which was
built from the old 80k checkpoint), with three substantive differences:

1. The image now enters the optic lobe. The old checkpoint wrote its 1,024 CXR
   tokens into node rows 0-1023 -- 555 ascending and 448 descending neurons, with
   468 of them sitting inside the readout hub itself -- so the retinotopic story
   the figures told was not the computation the model performed. v2 injects at
   `circuit['idx_visual']`, so the optic-lobe pathway in these panels is real.
2. Brightness is the image-induced deviation ||h(image) - h(blank image)||, not
   the raw hidden-state norm. Every block ends in a LayerNorm, so the raw norm is
   ~constant across all nodes and rescaling it per layer renders noise as firing.
3. The probability bars come from the guideline thresholds applied to predicted
   echo measurements, so each panel can also show the predicted IVSd / LVPWd /
   LVIDd against the cut-off that defines the label.

Usage:  python3 scripts/generate_v2_firing_animations.py --run v2_dn121_banc
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.feather as feather
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
from paths import CONNECTOME, IMAGES, RUNS                                  # noqa: E402
from dataset_v2 import get_dataloaders_v2, BIN_COLS, CONT_COLS, THRESHOLDS  # noqa: E402
from model_v2 import EchoRegressionModel, derive_probs                      # noqa: E402

NUM_FRAMES, FRAME_MS, FIRE = 22, 110, 0.35
COMP_COLOR = {'visual': '#22d3ee', 'central': '#3b82f6', 'vnc': '#8b5cf6',
              'visceral': '#f43f5e', 'readout': '#f59e0b'}
COMP_LABEL = {'visual': 'Optic lobe (receives the X-ray)', 'central': 'Central brain',
              'vnc': 'Ventral nerve cord', 'visceral': 'Visceral / circulatory',
              'readout': 'Readout hub (motor + descending)'}
BAR_COLORS = ['#F8766D', '#619CFF', '#00BA38']


def load_model(run_dir, device):
    cfg = json.load(open(run_dir / 'config.json'))
    files = {'banc80k': 'ultra_80k_connectome_cache.pt', 'random80k': 'random_80k_control_cache.pt'}
    circuit = torch.load(CONNECTOME / files[cfg['graph']], map_location='cpu', weights_only=False)
    if cfg.get('prune'):
        from graph_utils import prune_to_active_subgraph
        nodes = (np.arange(len(set(circuit['idx_visual']))) if cfg['inject'] == 'rows'
                 else sorted(set(circuit['idx_visual'])))
        circuit, _ = prune_to_active_subgraph(circuit, nodes, cfg['layers'],
                                              resting_state=not cfg['no_resting'])
    model = EchoRegressionModel(
        encoder=cfg['encoder'], pretrained=False, hidden=cfg['hidden'], clin_dim=2,
        circuit=circuit, layers=cfg['layers'], use_edge_weight=not cfg['no_edge_weight'],
        inject=cfg['inject'], sigma_floor=cfg['sigma_floor'],
        resting_state=not cfg['no_resting'], head=cfg.get('head', 'regression')).to(device)
    ck = torch.load(run_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model']); model.eval()
    return model, circuit, cfg, ck


@torch.no_grad()
def layer_states(model, img, clin, rep, blank=False):
    """Node states after every message-passing layer, restricted to the drawn
    subset. Mirrors EchoRegressionModel.forward exactly."""
    feats = model.encoder(torch.zeros_like(img) if blank else img)
    tok = model.token_proj(feats)
    tok = F.interpolate(tok, size=(model.token_grid, model.token_grid),
                        mode='bilinear', align_corners=False)
    tok = tok.flatten(2).permute(0, 2, 1)[:, :model.n_tokens, :]
    nodes = (model.resting.unsqueeze(0).expand(1, -1, -1).clone() if model.resting_state
             else torch.zeros(1, model.n_nodes, model.hidden, device=tok.device))
    nodes[:, model.input_nodes, :] = tok

    g = model.gnn
    B, n, H = nodes.shape
    h = nodes.permute(1, 0, 2).reshape(n, B * H)
    states = [h[rep].clone()]
    for i in range(len(g.lin_l)):
        h = g._layer(h, i, B, H)
        states.append(h[rep].clone())
    out = h.view(n, B, H).permute(1, 0, 2)
    vis = torch.cat([out[:, model.readout_nodes, :].mean(1),
                     out[:, model.visceral_nodes, :].mean(1)], dim=-1)
    z = model.trunk(torch.cat([vis, model.clin_enc(clin)], dim=1))
    mu = model.head_mu(z)
    sigma = F.softplus(model.head_logsigma(z)) + model.sigma_floor
    return torch.stack(states).cpu().numpy(), mu, sigma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='v2_dn121_banc')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    run_dir = RUNS / args.run
    out_dir = Path(args.out) if args.out else ROOT / f'reports/figures/{args.run}_firing_animations'
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'Loading {args.run} ...')
    model, circuit, cfg, ck = load_model(run_dir, device)
    print(f"  best val patient composite AUROC {ck['val_metrics']['composite_slvh_dlv']['auroc_patient']:.4f}"
          f" (epoch {ck['epoch']})")

    # ---- node coordinates, re-derived in the builder's order ----
    df_meta = feather.read_feather(CONNECTOME / 'banc_888_meta.feather',
                                   columns=['root_id', 'super_class', 'root_position_nm'])
    dfn = df_meta[~df_meta['super_class'].isin(['glia', 'trachea', 'not_a_neuron', None])] \
        .copy().reset_index(drop=True)
    mand = ['central_brain_intrinsic', 'ventral_nerve_cord_intrinsic', 'visceral_circulatory',
            'ascending_visceral_circulatory', 'descending', 'motor', 'sensory_ascending',
            'ascending', 'sensory_descending', 'visual_projection', 'visual_centrifugal']
    ids = dfn[dfn.super_class.isin(mand)]['root_id'].tolist()
    np.random.seed(42)
    ids += list(np.random.choice(dfn[dfn.super_class == 'optic_lobe_intrinsic']['root_id'].tolist(),
                                 15000, replace=False))
    ids += list(np.random.choice(dfn[dfn.super_class == 'sensory']['root_id'].tolist(),
                                 8000, replace=False))
    ids = list(dict.fromkeys(ids))
    assert len(ids) == circuit['total_nodes'], 'node ordering mismatch'
    pos = {r: p for r, p in zip(dfn['root_id'], dfn['root_position_nm'])}
    coords = np.array([[float(x) for x in pos[i].split(',')] if isinstance(pos.get(i), str)
                       else [480000., 250000., 150000.] for i in ids])

    # ---- representative neurons ----
    np.random.seed(42)
    quotas = {'visual': (circuit['idx_visual'], 1024), 'central': (circuit['idx_central'], 1200),
              'vnc': (circuit['idx_vnc'], 500), 'visceral': (circuit['idx_visceral'], 200),
              'readout': (circuit['idx_motor'] + circuit['idx_descending'], 600)}
    rep, comp = [], []
    for name, (pool, k) in quotas.items():
        pool = sorted(set(pool))
        pick = list(np.random.choice(pool, size=min(k, len(pool)), replace=False))
        rep += [int(x) for x in pick]; comp += [name] * len(pick)
    rep, comp = np.array(rep), np.array(comp)
    node2rep = {int(v): i for i, v in enumerate(rep)}
    print(f'  drawing {len(rep):,} neurons')

    src, dst = circuit['edge_index'].numpy(); ew = circuit['edge_weight'].numpy()
    m = np.isin(src, rep) & np.isin(dst, rep)
    top = np.argsort(ew[m])[-2500:]
    edges = np.array([[node2rep[int(src[m][i])], node2rep[int(dst[m][i])]] for i in top])
    x = (coords[rep, 0] - 480000.) / 460000.
    y = ((coords[rep, 2] - 140000.) / 150000.) * .65 - ((coords[rep, 1] - 160000.) / 400000.) * .55 + .18

    # ---- pre-specified, seeded case selection (unchanged rules) ----
    (_, _, test_loader), stats, (_, _, te_df) = get_dataloaders_v2(batch_size=1, num_workers=2, seed=0)
    ds = test_loader.dataset
    z = np.load(run_dir / 'test_preds.npz')
    pc = z['p'][:, 2]
    te = ds.df.reset_index(drop=True)
    clean = ((te.pacemaker_or_icd == 0) & (te.heart_transplant == 0) & (te.lung_transplant == 0)).values
    ys, yd, yc = te.slvh.values, te.dlv.values, te.composite_slvh_dlv.values
    rng, used = np.random.default_rng(0), set()

    def pick(mask, score, mode, rule, frac=.10):
        idx = np.where(mask & clean & ~te.patient_id.isin(used).values)[0]
        s = score[idx]
        if mode in ('top', 'bottom'):
            k = max(1, int(np.ceil(len(idx) * frac)))
            pool = idx[np.argsort(s)[-k:]] if mode == 'top' else idx[np.argsort(s)[:k]]
            c = int(rng.choice(pool))
        elif mode == 'near':
            c = int(rng.choice(idx[np.argsort(np.abs(s - .5))[:max(1, len(idx) // 100)]]))
        else:
            c = int(idx[np.argmax(s) if mode == 'argmax' else np.argmin(s)])
        used.add(te.patient_id.iloc[c]); return c, rule

    scen = [
        (1, 'slvh_true_positive', 'SLVH True Positive', '#F8766D',
         lambda: pick((ys == 1) & (yd == 0), z['p'][:, 0], 'top', 'SLVH=1, DLV=0; top 10% of P(SLVH)')),
        (2, 'dlv_true_positive', 'DLV True Positive', '#619CFF',
         lambda: pick((ys == 0) & (yd == 1), z['p'][:, 1], 'top', 'DLV=1, SLVH=0; top 10% of P(DLV)')),
        (3, 'composite_both_positive', 'Composite: SLVH and DLV Both Present', '#00BA38',
         lambda: pick((ys == 1) & (yd == 1), pc, 'top', 'both positive; top 10% of P(composite)')),
        (4, 'healthy_true_negative', 'Healthy Control: True Negative', '#9ca3af',
         lambda: pick(yc == 0, pc, 'bottom', 'all labels 0; bottom 10% of P(composite)')),
        (5, 'borderline_case', 'Borderline Case at the Decision Boundary', '#f59e0b',
         lambda: pick(np.ones(len(te), bool), pc, 'near', 'P(composite) closest to 0.50')),
        (6, 'false_positive', 'False Positive', '#a855f7',
         lambda: pick(yc == 0, pc, 'argmax', 'composite=0 with the highest P(composite)')),
        (7, 'false_negative', 'False Negative', '#ef4444',
         lambda: pick(yc == 1, pc, 'argmin', 'composite=1 with the lowest P(composite)')),
    ]

    manifest = {'run': args.run, 'checkpoint_epoch': int(ck['epoch']),
                'val_patient_composite_auroc': float(ck['val_metrics']['composite_slvh_dlv']['auroc_patient']),
                'graph': cfg['graph'], 'inject': cfg['inject'],
                'nodes': int(circuit['total_nodes']), 'edges': int(circuit['edge_index'].size(1)),
                'neurons_drawn': int(len(rep)), 'fibers_drawn': int(len(edges)),
                'metric': '||h(image) - h(blank image)|| per node per layer',
                'scenarios': []}
    steps = np.linspace(0, cfg['layers'], NUM_FRAMES)

    for n, slug, title, color, sel in scen:
        row_idx, rule = sel()
        row = te.iloc[row_idx]
        img, clin, cont, ybin, thrz, meta = ds[row_idx]
        img, clin, thrz = img[None].to(device), clin[None].to(device), thrz[None].to(device)
        S_real, mu, sigma = layer_states(model, img, clin, rep)
        S_blank, mu0, sg0 = layer_states(model, img, clin, rep, blank=True)
        probs, _ = derive_probs(mu, sigma, thrz)
        probs = probs[0].float().cpu().numpy()
        probs0 = derive_probs(mu0, sg0, thrz)[0][0].float().cpu().numpy()
        dev = np.linalg.norm(S_real - S_blank, axis=-1)
        # Brightness is a monotone (square-root) compression of the globally
        # scaled deviation. A global scale is what makes layers comparable, but
        # the optic lobe's deviation is ~18x the readout's, so a linear map would
        # render everything downstream of the optic lobe black. The square root
        # keeps the ordering exact while making the propagation visible; it is
        # NOT a per-layer rescale, which is what turns noise into "firing".
        acts = np.clip(dev / max(1e-6, np.percentile(dev, 97)), 0, 1) ** 0.5
        curves = {c: [float(dev[s][comp == c].mean()) for s in range(dev.shape[0])]
                  for c in COMP_COLOR}
        reached = [float((dev[s] > .01).mean()) for s in range(dev.shape[0])]

        mu_raw = (mu[0].cpu().numpy() * np.array([stats[c]['std'] for c in CONT_COLS])
                  + np.array([stats[c]['mean'] for c in CONT_COLS]))
        sx = 'M' if row.sex == 'M' else 'F'
        thr_raw = np.array([THRESHOLDS[c][sx] for c in CONT_COLS])
        labels = (int(row.slvh), int(row.dlv), int(row.composite_slvh_dlv))
        cxr = np.array(Image.open(IMAGES / row.cxr_filename).convert('L'))

        print(f'  {n}/7 {slug}: y={labels} p={probs.round(3)}')
        frames = []
        for s in steps:
            lo = int(np.floor(s)); hi = min(acts.shape[0] - 1, lo + 1); f = s - lo
            a = acts[lo] * (1 - f) + acts[hi] * f
            fig = plt.figure(figsize=(13.5, 6.8), dpi=100, facecolor='#080c14')
            gs = gridspec.GridSpec(2, 2, width_ratios=[1.6, 1.0], left=.04, right=.96,
                                   top=.86, bottom=.08, wspace=.18, hspace=.34)
            ax = fig.add_subplot(gs[:, 0]); ax.set_facecolor('#080c14')
            syn = (a[edges[:, 0]] + a[edges[:, 1]]) * .5
            for i in np.where(syn < FIRE)[0][::3]:
                u, v = edges[i]
                ax.plot([x[u], x[v]], [y[u], y[v]], color='#1e293b', alpha=.18, lw=.5, zorder=1)
            for i in np.where(syn >= FIRE)[0]:
                u, v = edges[i]
                ax.plot([x[u], x[v]], [y[u], y[v]], color=color,
                        alpha=min(.85, syn[i] * .95), lw=1.1, zorder=2)
            q = a < FIRE
            ax.scatter(x[q], y[q], c='#334155', s=3, alpha=.35, zorder=3)
            h = a >= FIRE
            if h.any():
                ax.scatter(x[h], y[h], c=color, s=a[h] * 45, alpha=.25, zorder=4)
                ax.scatter(x[h], y[h], c='#ffffff', s=a[h] * 12, alpha=.92, zorder=5)
            vis_m = comp == 'visual'
            ax.scatter(x[vis_m], y[vis_m], facecolors='none', edgecolors='#22d3ee',
                       s=16, linewidths=.45, alpha=.5, zorder=6)
            ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.05)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#1e293b')
            ax.text(-.86, .55, 'Left optic lobe', color='#22d3ee', fontsize=9, fontweight='bold')
            ax.text(.58, .55, 'Right optic lobe', color='#22d3ee', fontsize=9, fontweight='bold')
            ax.text(-.30, .78, 'Central brain', color='#94a3b8', fontsize=10, fontweight='bold')
            ax.text(-.42, -.98, 'Descending command & ventral nerve cord',
                    color='#64748b', fontsize=9, fontweight='bold')
            ax.text(-1.10, -1.10, 'cyan rings = optic-lobe nodes that receive the X-ray  |  '
                    'brightness = sqrt of ||h(image) - h(blank)||, one global scale',
                    color='#22d3ee', fontsize=7.4)
            lbl = f'{s:.1f}' if abs(s - round(s)) > 1e-9 else f'{int(round(s))}'
            ax.set_title(f'Message-passing layer {lbl} / {cfg["layers"]}   |   X-ray signal has '
                         f'reached {np.interp(s, np.arange(len(reached)), reached)*100:.0f}% of drawn neurons',
                         color='#f8fafc', fontsize=10.5, fontweight='bold', pad=8)
            axi = ax.inset_axes([.015, .02, .19, .28])
            axi.imshow(cxr, cmap='gray'); axi.set_xticks([]); axi.set_yticks([])
            for sp in axi.spines.values():
                sp.set_color('#22d3ee'); sp.set_linewidth(.8)
            axi.set_title('input CXR', color='#22d3ee', fontsize=7.5, pad=2)

            ax2 = fig.add_subplot(gs[0, 1]); ax2.set_facecolor('#0d131f')
            xs = np.arange(dev.shape[0])
            for c in COMP_COLOR:
                ax2.plot(xs, np.maximum(curves[c], 1e-4), color=COMP_COLOR[c], lw=1.9,
                         marker='o', markersize=3, label=COMP_LABEL[c])
            ax2.axvline(s, color='#fb7185', ls='--', lw=1.1, alpha=.8)
            ax2.set_yscale('log')
            ax2.set_xlim(0, cfg['layers']); ax2.set_ylim(1e-4, 200)
            ax2.set_xlabel('Message-passing layer', color='#94a3b8', fontsize=9)
            ax2.set_ylabel('Mean deviation (log)', color='#94a3b8', fontsize=9)
            ax2.tick_params(colors='#64748b', labelsize=8)
            for sp in ax2.spines.values():
                sp.set_color('#1e293b')
            ax2.grid(color='#1e293b', ls=':', lw=.6)
            ax2.legend(fontsize=6.4, loc='upper left', facecolor='#0d131f',
                       edgecolor='#1e293b', labelcolor='#cbd5e1', framealpha=.9)
            ax2.set_title('Per-compartment image-induced deviation (absolute, log scale)',
                          color='#f8fafc', fontsize=10, fontweight='bold')

            ax3 = fig.add_subplot(gs[1, 1]); ax3.set_facecolor('#0d131f')
            yp = np.arange(3)
            ax3.barh(yp, [1] * 3, color='#1e293b', height=.45, alpha=.5)
            ax3.barh(yp, probs, color=BAR_COLORS, height=.45)
            ax3.barh(yp, probs0, color='#ffffff', height=.12, alpha=.8, label='blank-image pass')
            for i, v in enumerate(probs):
                ax3.text(min(.78, v + .03), i, f'{v*100:.1f}%  (label {labels[i]})',
                         color='#fff', va='center', fontsize=8.5, fontweight='bold')
            ax3.axvline(.5, color='#64748b', ls='--', lw=1, alpha=.8)
            ax3.set_yticks(yp); ax3.set_yticklabels(['SLVH', 'DLV', 'Composite'],
                                                    color='#f8fafc', fontsize=9, fontweight='bold')
            ax3.set_xlim(0, 1.1); ax3.tick_params(colors='#64748b', labelsize=8)
            ax3.legend(fontsize=6.6, loc='lower right', facecolor='#0d131f',
                       edgecolor='#1e293b', labelcolor='#cbd5e1')
            meas = '   '.join(f'{c.upper()} {mu_raw[i]:.2f}/{thr_raw[i]:.1f}'
                              for i, c in enumerate(CONT_COLS))
            ax3.set_xlabel(f'predicted vs threshold ({sx}):  {meas} cm',
                           color='#94a3b8', fontsize=8)
            for sp in ax3.spines.values():
                sp.set_color('#1e293b')
            ax3.grid(axis='x', color='#1e293b', ls=':', lw=.6)
            ax3.set_title('Probabilities derived from the predicted echo measurements',
                          color='#cbd5e1', fontsize=9.5, fontweight='bold')

            fig.suptitle(f'Scenario {n}: {title}', color='#fff', fontsize=13,
                         fontweight='bold', y=.965)
            fig.text(.5, .915, f'{args.run}  |  patient {str(row.patient_id)[:10]}…  age '
                     f'{int(row.age)}, sex {row.sex}  |  truth SLVH={labels[0]} DLV={labels[1]} '
                     f'composite={labels[2]}  |  real activations — descriptive, not evidence',
                     color='#94a3b8', fontsize=8.5, ha='center')
            fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            frames.append(Image.fromarray(
                buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))).convert('RGB'))
            plt.close(fig)

        p = out_dir / f'animation_{n:02d}_{slug}.gif'
        frames[0].save(p, save_all=True, append_images=frames[1:], duration=FRAME_MS,
                       loop=0, optimize=True)
        manifest['scenarios'].append({
            'n': n, 'slug': slug, 'gif': str(p.relative_to(ROOT)), 'selection_rule': rule,
            'patient_id': str(row.patient_id), 'cxr_filename': str(row.cxr_filename),
            'age': int(row.age), 'sex': str(row.sex),
            'labels': dict(zip(BIN_COLS, map(int, labels))),
            'echo_true': {c: float(row[c]) for c in CONT_COLS},
            'echo_pred': {c: float(mu_raw[i]) for i, c in enumerate(CONT_COLS)},
            'threshold': {c: float(thr_raw[i]) for i, c in enumerate(CONT_COLS)},
            'probs': dict(zip(BIN_COLS, map(float, probs))),
            'probs_blank_image': dict(zip(BIN_COLS, map(float, probs0))),
            'fraction_reached_per_layer': reached,
            'mean_absolute_deviation_per_compartment': {c: curves[c] for c in COMP_COLOR}})
        print(f'      saved {p.name}')

    json.dump(manifest, open(out_dir / 'scenarios.json', 'w'), indent=2)
    print(f'\nDone -> {out_dir}')


if __name__ == '__main__':
    main()
