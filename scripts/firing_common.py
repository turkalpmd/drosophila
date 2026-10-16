#!/usr/bin/env python3
"""
Shared machinery for the connectome activation figures.

Everything the figures draw is measured from a trained checkpoint:

  * `load_model` rebuilds the exact graph the run was trained on (including the
    lossless pruning) and loads its weights;
  * `layer_states` reproduces EchoRegressionModel.forward step by step and keeps
    the node states after every message-passing layer;
  * `deviation` reports the image-induced deviation ||h(radiograph) - h(blank)||
    per node per layer, which is the only honest brightness for a network whose
    every block ends in a LayerNorm (the raw norm is near-constant, so rescaling
    it per layer renders noise as firing);
  * `geometry` re-derives the BANC soma positions in the builder's node order;
  * `pick_case` selects a test patient by a rule fixed in advance, with a seed.

Used by make_firing_figure.py, make_decision_figure.py and
make_attenuation_figure.py.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np
import pyarrow.feather as feather
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
from paths import CONNECTOME, RUNS                                          # noqa: E402
from graph_utils import prune_to_active_subgraph, _bfs_levels               # noqa: E402
from model_v2 import EchoRegressionModel, derive_probs                      # noqa: E402

COMP = ['visual', 'central', 'vnc', 'visceral', 'readout']
COMP_LABEL = {'visual': 'Optic lobe (receives the radiograph)', 'central': 'Central brain',
              'vnc': 'Ventral nerve cord', 'visceral': 'Visceral / circulatory',
              'readout': 'Readout hub (descending + motor)'}
COMP_SHORT = {'visual': 'Optic lobe', 'central': 'Central brain', 'vnc': 'Ventral nerve cord',
              'visceral': 'Visceral', 'readout': 'Readout hub'}
COMP_COLOR = {'visual': '#22d3ee', 'central': '#60a5fa', 'vnc': '#a78bfa',
              'visceral': '#fb7185', 'readout': '#fbbf24'}
DARK = dict(bg='#080c14', panel='#080c14', fg='#f8fafc', dim='#64748b', grid='#1e293b',
            quiet='#334155')
LIGHT = dict(bg='#ffffff', panel='#ffffff', fg='#0f172a', dim='#64748b', grid='#cbd5e1',
             quiet='#9aa8bd')
LABELS = ('IVSd', 'LVPWd', 'LVIDd')


def palette(style):
    return DARK if style == 'dark' else LIGHT


# ---------------------------------------------------------------- model
def load_model(run_name, device):
    """The trained model, the circuit it was trained on, its config, checkpoint
    and the map from original node index to the pruned index (-1 if dropped)."""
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
    """Node states after every message-passing layer, exactly as forward computes them."""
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
    """||h(image) - h(blank)|| for the drawn neurons, per layer, plus predictions."""
    S, mu, sigma = layer_states(model, img, clin)
    S0, _, _ = layer_states(model, img, clin, blank=True)
    dev_all = np.linalg.norm(S - S0, axis=-1)                # (layers+1, n_nodes)
    out = np.zeros((dev_all.shape[0], len(rep_new)))
    ok = rep_new >= 0
    out[:, ok] = dev_all[:, rep_new[ok]]
    probs, exceed = derive_probs(mu, sigma, thrz)
    return dict(dev=out, dev_all=dev_all, mu=mu[0].cpu().numpy(), sigma=sigma[0].cpu().numpy(),
                probs=probs[0].float().cpu().numpy(), exceed=exceed[0].float().cpu().numpy())


# ---------------------------------------------------------------- geometry
def geometry(n_visual=1024, n_central=2600, n_vnc=1000, n_visceral=226, n_readout=1400,
             n_fibres=3000, seed=0):
    """Soma positions in the builder's node order, a representative subset to
    draw, its 2-D projection, and the strongest fibres among it."""
    df = feather.read_feather(CONNECTOME / 'banc_888_meta.feather',
                              columns=['root_id', 'super_class', 'root_position_nm'])
    dfn = df[~df['super_class'].isin(['glia', 'trachea', 'not_a_neuron', None])] \
        .copy().reset_index(drop=True)
    mand = ['central_brain_intrinsic', 'ventral_nerve_cord_intrinsic', 'visceral_circulatory',
            'ascending_visceral_circulatory', 'descending', 'motor', 'sensory_ascending',
            'ascending', 'sensory_descending', 'visual_projection', 'visual_centrifugal']
    ids = dfn[dfn.super_class.isin(mand)]['root_id'].tolist()
    r = np.random.RandomState(42)
    ids += list(r.choice(dfn[dfn.super_class == 'optic_lobe_intrinsic']['root_id'].tolist(),
                         15000, replace=False))
    ids += list(r.choice(dfn[dfn.super_class == 'sensory']['root_id'].tolist(),
                         8000, replace=False))
    ids = list(dict.fromkeys(ids))
    pos = {k: v for k, v in zip(dfn['root_id'], dfn['root_position_nm'])}
    coords = np.array([[float(v) for v in pos[i].split(',')] if isinstance(pos.get(i), str)
                       else [480000., 250000., 150000.] for i in ids])

    full = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu',
                      weights_only=False)
    assert len(ids) == full['total_nodes'], 'node ordering mismatch'
    quotas = {'visual': (full['idx_visual'], n_visual), 'central': (full['idx_central'], n_central),
              'vnc': (full['idx_vnc'], n_vnc), 'visceral': (full['idx_visceral'], n_visceral),
              'readout': (list(full['idx_motor']) + list(full['idx_descending']), n_readout)}
    rng = np.random.default_rng(seed)
    rep, comp = [], []
    for name, (pool, k) in quotas.items():
        pool = np.array(sorted(set(int(i) for i in pool)))
        pick = rng.choice(pool, size=min(k, len(pool)), replace=False)
        rep += [int(v) for v in pick]; comp += [name] * len(pick)
    rep, comp = np.array(rep), np.array(comp)
    x = (coords[rep, 0] - 480000.) / 460000.
    y = ((coords[rep, 2] - 140000.) / 150000.) * .65 \
        - ((coords[rep, 1] - 160000.) / 400000.) * .55 + .18

    src, dst = full['edge_index'].numpy(); ew = full['edge_weight'].numpy()
    node2rep = {int(v): i for i, v in enumerate(rep)}
    m = np.isin(src, rep) & np.isin(dst, rep)
    s_m, d_m, w_m = src[m], dst[m], ew[m]
    top = np.argsort(w_m)[-n_fibres:]
    edges = np.array([[node2rep[int(s_m[i])], node2rep[int(d_m[i])]] for i in top])
    return dict(full=full, coords=coords, rep=rep, comp=comp, x=x, y=y, edges=edges,
                ring=np.where(comp == 'visual')[0])


def hops_from_input(circuit, max_hops=8):
    """Directed hop distance from the 1,024 image neurons to every node."""
    import scipy.sparse as sp
    n = circuit['total_nodes']
    src, dst = circuit['edge_index'].numpy()
    A = sp.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n))
    seeds = np.asarray(sorted(set(circuit['idx_visual'])), dtype=np.int64)
    return _bfs_levels(A.T.tocsr(), seeds, n, max_hops)


# ---------------------------------------------------------------- case selection
def pick_case(te, p, kind, seed=0, exclude=(), pick='decile'):
    """A test row chosen by a rule fixed before looking at the activations.

    kind: 'composite' both labels positive, 'slvh', 'dlv', 'negative' all labels
    zero. Patients with a pacemaker, defibrillator or transplant are excluded, as
    the letter's subgroup analysis does. pick='decile' draws at random from the
    top (or bottom) tenth with a fixed seed; pick='max' takes the single most
    confident case, which is deterministic and needs no seed."""
    clean = ((te.pacemaker_or_icd == 0) & (te.heart_transplant == 0)
             & (te.lung_transplant == 0)).values
    sel = {'composite': ((te.slvh == 1) & (te.dlv == 1)).values,
           'slvh': ((te.slvh == 1) & (te.dlv == 0)).values,
           'dlv': ((te.dlv == 1) & (te.slvh == 0)).values,
           'negative': (te.composite_slvh_dlv == 0).values}[kind]
    col = {'composite': 2, 'slvh': 0, 'dlv': 1, 'negative': 2}[kind]
    keep = sel & clean & ~te.patient_id.isin(list(exclude)).values
    idx = np.where(keep)[0]
    order = np.argsort(p[idx, col])
    if pick == 'max':
        row_idx = int(idx[order[0]] if kind == 'negative' else idx[order[-1]])
        how = ('the lowest P(composite) of any patient with no abnormality' if kind == 'negative'
               else f'the highest P({kind}) of any patient with that label')
    else:
        k = max(1, len(idx) // 10)
        pool = idx[order[:k]] if kind == 'negative' else idx[order[-k:]]
        row_idx = int(np.random.default_rng(seed).choice(pool))
        how = ('all labels 0, bottom decile of P(composite)' if kind == 'negative'
               else f'label positive, top decile of P({kind})')
    rule = (f'{kind}: ' + how
            + '; no pacemaker, defibrillator or transplant'
            + ('' if pick == 'max' else f'; seed {seed}'))
    return row_idx, rule


# ---------------------------------------------------------------- drawing
def draw_brain(ax, x, y, act, comp, C, title=None, edges=None, ring=None, fire=0.32,
               edge_color=None, edge_alpha=.22, scale=1.0, titlesize=10, lims=None):
    from matplotlib.collections import LineCollection
    ax.set_facecolor(C['panel'])
    if edges is not None:
        seg = np.stack([np.stack([x[edges[:, 0]], y[edges[:, 0]]], 1),
                        np.stack([x[edges[:, 1]], y[edges[:, 1]]], 1)], 1)
        ax.add_collection(LineCollection(seg, colors=edge_color or C['grid'],
                                         alpha=edge_alpha, linewidths=.45, zorder=1))
    q = act < fire
    ax.scatter(x[q], y[q], c=C['quiet'], s=2.2 * scale,
               alpha=.38 if C is DARK else .30, lw=0, zorder=2)
    h = ~q
    if h.any():
        cols = np.array([COMP_COLOR[c] for c in comp])[h]
        ax.scatter(x[h], y[h], c=cols, s=act[h] * 26 * scale, alpha=.30, lw=0, zorder=3)
        ax.scatter(x[h], y[h], c=cols, s=act[h] * 7 * scale, alpha=.95, lw=0, zorder=4)
    if ring is not None:
        ax.scatter(x[ring], y[ring], facecolors='none', edgecolors=COMP_COLOR['visual'],
                   s=13 * scale, linewidths=.4, alpha=.55, zorder=5)
    if lims == 'auto':
        mx, my = (x.max() - x.min()) * .10, (y.max() - y.min()) * .06
        ax.set_xlim(x.min() - mx, x.max() + mx); ax.set_ylim(y.min() - my, y.max() + my)
    else:
        ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.12, 1.02)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(C['grid'])
    if title:
        ax.set_title(title, color=C['fg'], fontsize=titlesize, fontweight='bold', pad=5)


def colour_key(fig, y, x0=.052, fontsize=8.6, C=DARK, labels=None):
    labels = labels or COMP_LABEL
    xk = x0
    for cname in COMP:
        fig.text(xk, y, '●', color=COMP_COLOR[cname], fontsize=fontsize + 2.4, va='center')
        fig.text(xk + .011, y, labels[cname], color=C['fg'], fontsize=fontsize, va='center')
        xk += .013 + len(labels[cname]) * .0050
    return xk


def footer(fig, text, C, y=.040, width=205, fontsize=7.4, x=.052, dy=None):
    import textwrap
    if dy is None:
        dy = (fontsize * 1.85) / (fig.get_figheight() * 72)
    for i, line in enumerate(textwrap.wrap(text, width)):
        fig.text(x, y - i * dy, line, color=C['dim'], fontsize=fontsize)
