#!/usr/bin/env python3
"""
Static multi-panel figure: a chest radiograph propagating through the fly
connectome, next to the same radiograph propagating through the rewired control.

Everything shown is measured, not drawn by hand:

  * the two models are the trained matched-comparison runs (default v2r_fly_s0
    and v2r_comp_s0), loaded from their checkpoints;
  * the image enters at `circuit['idx_visual']`, the real optic-lobe neurons;
  * a neuron's brightness is the image-induced deviation of its hidden state,
    ||h(radiograph) - h(blank image)||, on one global scale shared by every
    panel of the figure, so panels and models are comparable;
  * neuron positions are the BANC soma positions of release 888.

The figure is descriptive. It shows what the trained network does with one
radiograph; it is not evidence that the wiring helps, which is what the
matched comparison and the reservoir analysis in the letter test.

    python3 scripts/make_firing_figure.py
    python3 scripts/make_firing_figure.py --case slvh --style light
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.feather as feather
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent))
from firing_common import COMP_SHORT, colour_key   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
from paths import CONNECTOME, IMAGES, RUNS                                  # noqa: E402
from graph_utils import prune_to_active_subgraph                            # noqa: E402
from dataset_v2 import get_dataloaders_v2, CONT_COLS, THRESHOLDS            # noqa: E402
from model_v2 import EchoRegressionModel, derive_probs                      # noqa: E402

COMP = ['visual', 'central', 'vnc', 'visceral', 'readout']
COMP_LABEL = {'visual': 'Optic lobe (receives the radiograph)', 'central': 'Central brain',
              'vnc': 'Ventral nerve cord', 'visceral': 'Visceral / circulatory',
              'readout': 'Readout hub (descending + motor)'}
DARK = dict(bg='#080c14', panel='#080c14', fg='#f8fafc', dim='#64748b', grid='#1e293b',
            quiet='#334155')
LIGHT = dict(bg='#ffffff', panel='#f8fafc', fg='#0f172a', dim='#64748b', grid='#cbd5e1',
             quiet='#cbd5e1')
COMP_COLOR = {'visual': '#22d3ee', 'central': '#60a5fa', 'vnc': '#a78bfa',
              'visceral': '#fb7185', 'readout': '#fbbf24'}


# ---------------------------------------------------------------- model loading
def load_model(run_name, device):
    run_dir = RUNS / run_name
    cfg = json.load(open(run_dir / 'config.json'))
    files = {'banc80k': 'ultra_80k_connectome_cache.pt', 'random80k': 'random_80k_control_cache.pt'}
    path = (CONNECTOME / files[cfg['graph']] if cfg['graph'] in files
            else CONNECTOME / 'nulls' / f"{cfg['graph']}.pt")
    circuit = torch.load(path, map_location='cpu', weights_only=False)
    nodes = np.asarray(sorted(set(circuit['idx_visual'])), dtype=np.int64)
    remap = np.arange(circuit['total_nodes'])
    if cfg.get('prune'):
        circuit, remap = prune_to_active_subgraph(circuit, nodes, cfg['layers'],
                                                  resting_state=not cfg['no_resting'],
                                                  verbose=False)
        nodes = remap[nodes]
    model = EchoRegressionModel(
        encoder=cfg['encoder'], pretrained=False, hidden=cfg['hidden'], clin_dim=2,
        circuit=circuit, layers=cfg['layers'], use_edge_weight=not cfg['no_edge_weight'],
        inject=cfg['inject'], sigma_floor=cfg['sigma_floor'],
        resting_state=not cfg['no_resting'], head=cfg.get('head', 'regression'),
        input_nodes=nodes).to(device)
    ck = torch.load(run_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, circuit, cfg, ck, remap


@torch.no_grad()
def layer_states(model, img, clin, blank=False):
    """Hidden state of every node after each message-passing layer, exactly as
    EchoRegressionModel.forward computes it."""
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
    states = [h.clone()]
    for i in range(len(g.lin_l)):
        h = g._layer(h, i, B, H)
        states.append(h.clone())
    out = h.view(n, B, H).permute(1, 0, 2)
    vis = torch.cat([out[:, model.readout_nodes, :].mean(1),
                     out[:, model.visceral_nodes, :].mean(1)], dim=-1)
    z = model.trunk(torch.cat([vis, model.clin_enc(clin)], dim=1))
    mu = model.head_mu(z)
    sigma = F.softplus(model.head_logsigma(z)) + model.sigma_floor
    return torch.stack(states).cpu().numpy(), mu, sigma


def deviation(model, img, clin, thrz, rep_new):
    """||h(image) - h(blank)|| per drawn neuron per layer, plus the predictions."""
    S, mu, sigma = layer_states(model, img, clin)
    S0, _, _ = layer_states(model, img, clin, blank=True)
    dev = np.linalg.norm((S - S0), axis=-1)            # (layers+1, n_nodes)
    out = np.zeros((dev.shape[0], len(rep_new)))
    ok = rep_new >= 0
    out[:, ok] = dev[:, rep_new[ok]]
    probs, _ = derive_probs(mu, sigma, thrz)
    return out, mu[0].cpu().numpy(), probs[0].float().cpu().numpy()


# ---------------------------------------------------------------- drawing
def draw_brain(ax, x, y, act, comp, C, title, edges=None, ring=None, fire=0.32,
               edge_color=None, edge_alpha=.22):
    ax.set_facecolor(C['panel'])
    if edges is not None:
        from matplotlib.collections import LineCollection
        seg = np.stack([np.stack([x[edges[:, 0]], y[edges[:, 0]]], 1),
                        np.stack([x[edges[:, 1]], y[edges[:, 1]]], 1)], 1)
        ax.add_collection(LineCollection(seg, colors=edge_color or C['grid'],
                                         alpha=edge_alpha, linewidths=.45, zorder=1))
    q = act < fire
    ax.scatter(x[q], y[q], c=C['quiet'], s=2.2, alpha=.38, lw=0, zorder=2)
    h = ~q
    if h.any():
        cols = np.array([COMP_COLOR[c] for c in comp])[h]
        ax.scatter(x[h], y[h], c=cols, s=act[h] * 26, alpha=.30, lw=0, zorder=3)
        ax.scatter(x[h], y[h], c=cols, s=act[h] * 7, alpha=.95, lw=0, zorder=4)
    if ring is not None:
        ax.scatter(x[ring], y[ring], facecolors='none', edgecolors=COMP_COLOR['visual'],
                   s=13, linewidths=.4, alpha=.55, zorder=5)
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.12, 1.02)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(C['grid'])
    if title:
        ax.set_title(title, color=C['fg'], fontsize=10, fontweight='bold', pad=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fly', default='v2r_fly_s0')
    ap.add_argument('--null', default='v2r_comp_s0')
    ap.add_argument('--case', default='composite', choices=['composite', 'slvh', 'dlv', 'negative'])
    ap.add_argument('--style', default='dark', choices=['dark', 'light'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--dpi', type=int, default=200)
    ap.add_argument('--bare', action='store_true',
                    help='no title, no explanatory text: everything goes in the caption')
    args = ap.parse_args()

    C = DARK if args.style == 'dark' else LIGHT
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.out) if args.out else ROOT / 'reports/figures/publication/firing_figure'
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f'Loading {args.fly} and {args.null} ...')
    m_fly, c_fly, cfg, ck_fly, remap_fly = load_model(args.fly, device)
    m_null, c_null, cfg_n, ck_null, remap_null = load_model(args.null, device)
    L = cfg['layers']

    # ---- neuron positions, re-derived in the builder's node order ----
    df = feather.read_feather(CONNECTOME / 'banc_888_meta.feather',
                              columns=['root_id', 'super_class', 'root_position_nm'])
    dfn = df[~df['super_class'].isin(['glia', 'trachea', 'not_a_neuron', None])] \
        .copy().reset_index(drop=True)
    mand = ['central_brain_intrinsic', 'ventral_nerve_cord_intrinsic', 'visceral_circulatory',
            'ascending_visceral_circulatory', 'descending', 'motor', 'sensory_ascending',
            'ascending', 'sensory_descending', 'visual_projection', 'visual_centrifugal']
    ids = dfn[dfn.super_class.isin(mand)]['root_id'].tolist()
    rng0 = np.random.RandomState(42)
    ids += list(rng0.choice(dfn[dfn.super_class == 'optic_lobe_intrinsic']['root_id'].tolist(),
                            15000, replace=False))
    ids += list(rng0.choice(dfn[dfn.super_class == 'sensory']['root_id'].tolist(),
                            8000, replace=False))
    ids = list(dict.fromkeys(ids))
    pos = {r: p for r, p in zip(dfn['root_id'], dfn['root_position_nm'])}
    coords = np.array([[float(v) for v in pos[i].split(',')] if isinstance(pos.get(i), str)
                       else [480000., 250000., 150000.] for i in ids])
    print(f'  {len(coords):,} neuron positions')

    # ---- representative neurons, chosen once in the original index space ----
    full = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu',
                      weights_only=False)
    assert len(ids) == full['total_nodes'], 'node ordering mismatch'
    quotas = {'visual': (full['idx_visual'], 1024), 'central': (full['idx_central'], 2600),
              'vnc': (full['idx_vnc'], 1000), 'visceral': (full['idx_visceral'], 226),
              'readout': (list(full['idx_motor']) + list(full['idx_descending']), 1400)}
    rng = np.random.default_rng(0)
    rep, comp = [], []
    for name, (pool, k) in quotas.items():
        pool = np.array(sorted(set(int(i) for i in pool)))
        pick = rng.choice(pool, size=min(k, len(pool)), replace=False)
        rep += [int(v) for v in pick]; comp += [name] * len(pick)
    rep, comp = np.array(rep), np.array(comp)
    x = (coords[rep, 0] - 480000.) / 460000.
    y = ((coords[rep, 2] - 140000.) / 150000.) * .65 - ((coords[rep, 1] - 160000.) / 400000.) * .55 + .18
    ring = np.where(comp == 'visual')[0]

    # fibres of the real connectome, among the drawn neurons
    src, dst = full['edge_index'].numpy(); ew = full['edge_weight'].numpy()
    node2rep = {int(v): i for i, v in enumerate(rep)}
    m = np.isin(src, rep) & np.isin(dst, rep)
    s_m, d_m, w_m = src[m], dst[m], ew[m]
    top = np.argsort(w_m)[-3000:]
    edges = np.array([[node2rep[int(s_m[i])], node2rep[int(d_m[i])]] for i in top])
    print(f'  drawing {len(rep):,} neurons and {len(edges):,} fibres')

    # ---- the case: seeded, device- and transplant-free, patient level ----
    (_, _, test_loader), stats, _ = get_dataloaders_v2(batch_size=1, num_workers=2, seed=0)
    ds = test_loader.dataset
    te = ds.df.reset_index(drop=True)
    p = np.load(RUNS / args.fly / 'test_preds.npz')['p']
    clean = ((te.pacemaker_or_icd == 0) & (te.heart_transplant == 0)
             & (te.lung_transplant == 0)).values
    sel = {'composite': ((te.slvh == 1) & (te.dlv == 1)).values,
           'slvh': ((te.slvh == 1) & (te.dlv == 0)).values,
           'dlv': ((te.dlv == 1) & (te.slvh == 0)).values,
           'negative': (te.composite_slvh_dlv == 0).values}[args.case]
    col = {'composite': 2, 'slvh': 0, 'dlv': 1, 'negative': 2}[args.case]
    idx = np.where(sel & clean)[0]
    order = np.argsort(p[idx, col])
    pool = idx[order[:max(1, len(idx) // 10)]] if args.case == 'negative' else idx[order[-max(1, len(idx) // 10):]]
    row_idx = int(np.random.default_rng(0).choice(pool))
    row = te.iloc[row_idx]
    print(f"  case row {row_idx}: patient {row.patient_id}, "
          f"labels SLVH={int(row.slvh)} DLV={int(row.dlv)}, P(comp)={p[row_idx, 2]:.3f}")

    img, clin, cont, ybin, thrz, meta = ds[row_idx]
    img, clin, thrz = img[None].to(device), clin[None].to(device), thrz[None].to(device)

    dev_fly, mu_fly, pr_fly = deviation(m_fly, img, clin, thrz, remap_fly[rep])
    dev_null, mu_null, pr_null = deviation(m_null, img, clin, thrz, remap_null[rep])

    # one global brightness scale for every panel of the figure
    hi = np.percentile(np.concatenate([dev_fly.ravel(), dev_null.ravel()]), 97)
    act_fly = np.clip(dev_fly / max(hi, 1e-6), 0, 1) ** .5
    act_null = np.clip(dev_null / max(hi, 1e-6), 0, 1) ** .5

    # ---- figure ----
    fig = plt.figure(figsize=(17.5, 8.0 if args.bare else 9.0), dpi=args.dpi, facecolor=C['bg'])
    gs = gridspec.GridSpec(2, 5, width_ratios=[1.22, 1, 1, 1, 1], left=.052, right=.988,
                           top=.955 if args.bare else .845,
                           bottom=.075 if args.bare else .105, wspace=.06, hspace=.15)

    # panel a: anatomy with fibres and the injection sites
    ax = fig.add_subplot(gs[0, 0])
    draw_brain(ax, x, y, np.zeros(len(rep)), comp, C,
               'a  Adult Drosophila connectome', edges=edges, ring=ring,
               edge_color='#38bdf8' if args.style == 'dark' else '#94a3b8', edge_alpha=.16)
    for cname in COMP:
        mm = comp == cname
        ax.scatter(x[mm], y[mm], c=COMP_COLOR[cname], s=2.6, alpha=.55, lw=0, zorder=3)
    axi = ax.inset_axes([.015, .60, .25, .33])
    axi.imshow(np.array(Image.open(IMAGES / row.cxr_filename).convert('L')), cmap='gray')
    axi.set_xticks([]); axi.set_yticks([])
    for sp in axi.spines.values():
        sp.set_color(COMP_COLOR['visual']); sp.set_linewidth(.9)
    axi.set_title('input radiograph', color=COMP_COLOR['visual'], fontsize=7.5, pad=2)
    if not args.bare:
        ax.text(-1.10, -1.07, f"{full['total_nodes']:,} neurons, {full['edge_index'].shape[1]:,} connections "
                f"(BANC release 888)\n{len(rep):,} neurons and {len(edges):,} fibres drawn, in soma position",
                color=C['dim'], fontsize=6.8, va='bottom')

    # panel f: compartment curves
    axc = fig.add_subplot(gs[1, 0]); axc.set_facecolor(C['panel'])
    xs = np.arange(L + 1)
    for cname in COMP:
        mm = comp == cname
        axc.plot(xs, np.maximum(dev_fly[:, mm].mean(1), 1e-5), color=COMP_COLOR[cname],
                 lw=2.0, marker='o', ms=3.4, label=COMP_LABEL[cname])
        axc.plot(xs, np.maximum(dev_null[:, mm].mean(1), 1e-5), color=COMP_COLOR[cname],
                 lw=1.3, ls=':', marker='^', ms=3.0, alpha=.85)
    axc.set_yscale('log')
    axc.set_xlabel('message-passing layer', color=C['fg'], fontsize=8.5, labelpad=2)
    axc.set_ylabel('mean image-induced deviation', color=C['fg'], fontsize=8.5)
    axc.set_xticks(xs)
    axc.tick_params(colors=C['dim'], labelsize=7.5)
    for sp in axc.spines.values():
        sp.set_color(C['grid'])
    axc.grid(alpha=.18, color=C['grid'], lw=.5)
    axc.set_title('f  Where the signal goes', color=C['fg'], fontsize=10, fontweight='bold',
                  pad=5, loc='left')
    axc.text(.98, .04, 'solid: connectome\ndotted: rewired control', transform=axc.transAxes,
             ha='right', va='bottom', color=C['dim'], fontsize=7.4)

    # panels b-e and g-j: the propagation itself
    tag = 'bcde'
    for k in range(L):
        a1 = fig.add_subplot(gs[0, k + 1])
        draw_brain(a1, x, y, act_fly[k + 1], comp, C,
                   f'{tag[k]}  Fly connectome, layer {k + 1}', ring=ring if k == 0 else None)
        a2 = fig.add_subplot(gs[1, k + 1])
        draw_brain(a2, x, y, act_null[k + 1], comp, C,
                   f'{"ghij"[k]}  Rewired control, layer {k + 1}', ring=ring if k == 0 else None)

    # ---- headline and footer ----
    sx = 'M' if row.sex == 'M' else 'F'
    thr = np.array([THRESHOLDS[c][sx] for c in CONT_COLS])
    raw = mu_fly * np.array([stats[c]['std'] for c in CONT_COLS]) \
        + np.array([stats[c]['mean'] for c in CONT_COLS])
    if args.bare:
        colour_key(fig, .022, x0=.052, C=C, labels=COMP_SHORT)
    else:
        fig.suptitle('A chest radiograph propagating through the adult Drosophila connectome, '
                     'and through the same connectome rewired',
                     color=C['fg'], fontsize=15.5, fontweight='bold', y=.972)
        fig.text(.052, .930,
                 f"Test-set patient {row.patient_id} \u00b7 SLVH {int(row.slvh)} \u00b7 DLV {int(row.dlv)} \u00b7 "
                 f"connectome model P(composite) = {pr_fly[2]:.2f}, rewired model {pr_null[2]:.2f} \u00b7 "
                 f"predicted IVSd {raw[0]:.2f}, LVPWd {raw[1]:.2f}, LVIDd {raw[2]:.2f} cm "
                 f"(thresholds {thr[0]:.1f} / {thr[1]:.1f} / {thr[2]:.1f} cm for this sex)",
                 color=C['dim'], fontsize=9.2)
        xk = .052
        for cname in COMP:
            fig.text(xk, .898, '\u25cf', color=COMP_COLOR[cname], fontsize=11, va='center')
            fig.text(xk + .011, .898, COMP_LABEL[cname], color=C['fg'], fontsize=8.6, va='center')
            xk += .013 + len(COMP_LABEL[cname]) * .0050
        foot = ('Brightness is the image-induced deviation of a neuron\u2019s hidden state, '
                '\u2016h(radiograph) \u2212 h(blank image)\u2016, square-root compressed on one global scale shared by all eight '
                'brain panels; grey dots are neurons below the display threshold. Trained matched-comparison runs '
                f'{args.fly} and {args.null}; the radiograph enters at the 1,024 optic-lobe neurons. The panels describe '
                'what the trained networks do with one radiograph. They are not evidence that the wiring helps: that is '
                'what the matched comparison and the reservoir analysis test, and both find the connectome no better '
                'than its rewirings.')
        import textwrap
        for i, line in enumerate(textwrap.wrap(foot, 205)):
            fig.text(.052, .040 - i * .0145, line, color=C['dim'], fontsize=7.4)

    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=args.dpi, facecolor=C['bg'])
    plt.close(fig)
    meta_out = {'fly_run': args.fly, 'null_run': args.null, 'case': args.case,
                'row': row_idx, 'patient_id': str(row.patient_id),
                'cxr': str(row.cxr_filename),
                'labels': {'slvh': int(row.slvh), 'dlv': int(row.dlv),
                           'composite': int(row.composite_slvh_dlv)},
                'p_fly': [float(v) for v in pr_fly], 'p_null': [float(v) for v in pr_null],
                'neurons_drawn': int(len(rep)), 'fibres_drawn': int(len(edges)),
                'brightness_scale_p97': float(hi),
                'metric': '||h(image) - h(blank image)|| per node per layer, global sqrt scale'}
    json.dump(meta_out, open(f'{out}.json', 'w'), indent=1)
    print(f'Written {out}.png / .pdf / .json')


if __name__ == '__main__':
    main()
