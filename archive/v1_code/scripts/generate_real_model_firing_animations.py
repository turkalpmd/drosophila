#!/usr/bin/env python3
"""
==============================================================================
Real-Activation Firing Animations for the Trained 80k BANC Bio-GNN
==============================================================================
Every frame in this package is derived from the TRAINED model running on a REAL
test-set chest X-ray. Nothing is hand-authored:

  * checkpoint : checkpoints/ultra_2026_banc_multimodal_best.pt  (val mean AUROC 0.7238)
  * graph      : 80,195 proofread BANC neurons / 2,525,502 real synapses
  * per-node   : L2 norm of the 256-d hidden state after each of the 6 SAGEConv
                 layers (7 time steps: input state h0 + layers 1..6)
  * outputs    : the model's own sigmoid probabilities for SLVH / DLV / composite

HONEST-VISUALISATION NOTE
-------------------------
The trained model writes the 1,024 CXR tokens into node rows 0-1023, NOT into
`circuit['idx_visual']` (which spans rows 57,203-58,226). Rows 0-1023 are
555 ascending, 448 descending, 16 motor, 4 visceral, 1 central-brain neurons.
So in THIS checkpoint the image does not enter the optic lobe. The panels label
the true image-driven nodes and never claim a retinotopic optic-lobe pathway.
The mis-wiring is a separate fix (requires retraining); see improvement_plan.md.

Case selection is pre-specified and seeded (no cherry-picking):
  - test split only, rebuilt exactly as src/dataset.py does
  - one unique patient per scenario (no pseudoreplication)
  - pacemaker/ICD, heart-transplant and lung-transplant cases excluded
  - the rule for each scenario is written to scenarios.json

These GIFs are DESCRIPTIVE, not evidence. Titles state model outputs and the
ground-truth label; they make no diagnostic claim.
==============================================================================
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import pyarrow.feather as feather
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, 'src'))

from dataset import get_dataloaders                                  # noqa: E402
from ultra_2026_banc_builder import build_ultra_2026_banc_connectome  # noqa: E402
from ultra_2026_multimodal_model import Ultra2026MultimodalBioGNN     # noqa: E402

OUT_DIR = os.path.join(ROOT, 'reports/figures/real_model_firing_animations')
BANC_DIR = os.path.join(ROOT, 'data/connectome/banc')
META_PATH = os.path.join(BANC_DIR, 'banc_888_meta.feather')
CKPT_PATH = os.path.join(ROOT, 'checkpoints/ultra_2026_banc_multimodal_best.pt')
IMAGES_DIR = os.path.join(ROOT, 'data/chexchonet/images')
METADATA_CSV = os.path.join(ROOT, 'data/chexchonet/metadata.csv')
REF_ROC_CSV = os.path.join(ROOT, 'reports/archive/ultra80k_test_roc_2026-09-18.csv')
os.makedirs(OUT_DIR, exist_ok=True)

NUM_FRAMES = 22          # matches the look of decision_firing_animations_en
FRAME_MS = 110
FIRE_THRESHOLD = 0.35
SEED = 0

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("=" * 78)
print("REAL-ACTIVATION FIRING ANIMATIONS — trained 80k BANC Bio-GNN")
print(f"Device: {device}")
print("=" * 78)

# ------------------------------------------------------------------------------
# 1. Circuit + trained model
# ------------------------------------------------------------------------------
print("\n[1/6] Loading connectome cache and trained checkpoint...")
circuit = build_ultra_2026_banc_connectome()
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
model = Ultra2026MultimodalBioGNN(circuit, hidden_dim=256, clin_dim=3).to(device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"   Checkpoint epoch {ckpt['epoch']} | best val mean AUROC {ckpt['val_mean_auc']:.4f}")

N_NODES = circuit['total_nodes']
N_VISUAL_TOKENS = 1024
INPUT_NODES = np.arange(N_VISUAL_TOKENS)        # where the CXR actually lands
READOUT_NODES = np.array(sorted(set(model.motor_nodes) | set(model.visceral_nodes)))

# ------------------------------------------------------------------------------
# 2. Node order -> BANC 3D coordinates (re-derived exactly like the builder)
# ------------------------------------------------------------------------------
print("[2/6] Re-deriving node ordering and BANC 3D coordinates...")
df_meta = feather.read_feather(META_PATH, columns=['root_id', 'super_class', 'root_position_nm'])
neuron_mask = ~df_meta['super_class'].isin(['glia', 'trachea', 'not_a_neuron', None])
df_neurons = df_meta[neuron_mask].copy().reset_index(drop=True)

mand_classes = [
    'central_brain_intrinsic', 'ventral_nerve_cord_intrinsic',
    'visceral_circulatory', 'ascending_visceral_circulatory',
    'descending', 'motor', 'sensory_ascending', 'ascending',
    'sensory_descending', 'visual_projection', 'visual_centrifugal'
]
mandatory_ids = df_neurons[df_neurons['super_class'].isin(mand_classes)]['root_id'].tolist()
optic_all = df_neurons[df_neurons['super_class'] == 'optic_lobe_intrinsic']['root_id'].tolist()
sensory_all = df_neurons[df_neurons['super_class'] == 'sensory']['root_id'].tolist()

np.random.seed(42)   # identical to ultra_2026_banc_builder.py
selected_optic = list(np.random.choice(optic_all, size=min(15000, len(optic_all)), replace=False))
selected_sensory = list(np.random.choice(sensory_all, size=min(8000, len(sensory_all)), replace=False))
all_selected = list(dict.fromkeys(mandatory_ids + selected_optic + selected_sensory))
assert len(all_selected) == N_NODES, "node ordering mismatch vs. cached circuit"

id_to_meta_idx = {rid: i for i, rid in enumerate(df_neurons['root_id'])}
coords_raw = np.empty((N_NODES, 3), dtype=np.float64)
super_classes = []
default_pos = [480000.0, 250000.0, 150000.0]
for i, rid in enumerate(all_selected):
    m_idx = id_to_meta_idx[rid]
    pos_str = df_neurons['root_position_nm'].iloc[m_idx]
    coords_raw[i] = ([float(x.strip()) for x in pos_str.split(',')]
                     if isinstance(pos_str, str) and pos_str else default_pos)
    super_classes.append(df_neurons['super_class'].iloc[m_idx])
super_classes = np.array(super_classes)

sc_in = pd.Series(super_classes[INPUT_NODES]).value_counts().to_dict()
print(f"   Image-driven rows 0-1023 super-classes: {sc_in}")

# ------------------------------------------------------------------------------
# 3. Representative neurons to draw + real synaptic fibers
# ------------------------------------------------------------------------------
print("[3/6] Selecting representative neurons and real synaptic fibers...")
np.random.seed(42)
rep_quotas = {
    'optic':    (circuit['idx_visual'], 800),
    'central':  (circuit['idx_central'], 1200),
    'vnc':      (circuit['idx_vnc'], 500),
    'visceral': (circuit['idx_visceral'], 200),
    'readout':  (circuit['idx_motor'] + circuit['idx_descending'], 600),
}
rep_indices, rep_compartments = [], []
for comp_name, (pool, n_pick) in rep_quotas.items():
    pool_unique = sorted(set(pool))
    chosen = list(np.random.choice(pool_unique, size=min(n_pick, len(pool_unique)), replace=False))
    rep_indices.extend(chosen)
    rep_compartments.extend([comp_name] * len(chosen))

# add ALL image-driven nodes (they are the actual input layer of this model)
already = set(rep_indices)
for n in INPUT_NODES:
    if n not in already:
        rep_indices.append(int(n))
        rep_compartments.append('image_input')
    else:  # relabel: being image-driven dominates its role in this figure
        rep_compartments[rep_indices.index(n)] = 'image_input'

rep_indices = np.array(rep_indices)
rep_compartments = np.array(rep_compartments)
NUM_REP = len(rep_indices)
print(f"   Neurons drawn: {NUM_REP:,} "
      f"({dict(zip(*np.unique(rep_compartments, return_counts=True)))})")

node_to_rep = {int(nid): i for i, nid in enumerate(rep_indices)}
edge_src = circuit['edge_index'][0].numpy()
edge_dst = circuit['edge_index'][1].numpy()
edge_w = circuit['edge_weight'].numpy()
mask = np.isin(edge_src, rep_indices) & np.isin(edge_dst, rep_indices)
sub_src, sub_dst, sub_w = edge_src[mask], edge_dst[mask], edge_w[mask]
top_fiber = np.argsort(sub_w)[-2500:]
display_edges = np.array([[node_to_rep[int(sub_src[i])], node_to_rep[int(sub_dst[i])]]
                          for i in top_fiber])
print(f"   Real synaptic fibers drawn: {len(display_edges):,}")

# fixed affine 2D projection (same constants as the _en animation package)
x_raw, y_raw, z_raw = (coords_raw[rep_indices, 0], coords_raw[rep_indices, 1],
                       coords_raw[rep_indices, 2])
x_proj = (x_raw - 480000.0) / 460000.0
y_proj = ((z_raw - 140000.0) / 150000.0) * 0.65 - ((y_raw - 160000.0) / 400000.0) * 0.55 + 0.18

# ------------------------------------------------------------------------------
# 4. Inference: real layer-by-layer activations
# ------------------------------------------------------------------------------
COMPARTMENT_ORDER = ['image_input', 'central', 'vnc', 'visceral', 'readout', 'optic']
COMPARTMENT_LABEL = {
    'image_input': 'Image-driven nodes (rows 0-1023)',
    'central': 'Central brain',
    'vnc': 'Ventral nerve cord',
    'visceral': 'Visceral / circulatory',
    'readout': 'Readout hub (motor + descending)',
    'optic': 'Optic lobe (resting state only)',
}
COMPARTMENT_COLOR = {
    'image_input': '#22d3ee', 'central': '#3b82f6', 'vnc': '#8b5cf6',
    'visceral': '#f43f5e', 'readout': '#f59e0b', 'optic': '#64748b',
}


@torch.no_grad()
def run_layers(img, clin, zero_image=False):
    """Manual forward pass mirroring Ultra2026MultimodalBioGNN.forward (B=1),
    keeping every intermediate node-state tensor."""
    feats = model.encoder(img)
    vis = feats.flatten(2).permute(0, 2, 1)
    if zero_image:
        vis = torch.zeros_like(vis)
    internal = model.internal_state.unsqueeze(0)
    flat = torch.cat([vis, internal], dim=1).view(-1, model.hidden_dim)
    edges = model.edge_index

    hs = [flat]
    for i in range(1, 7):
        conv = getattr(model, f'conv{i}')
        norm = getattr(model, f'norm{i}')
        hs.append(norm(F.silu(conv(hs[-1], edges)) + hs[-1]))

    node_out = hs[-1].view(1, model.total_nodes, model.hidden_dim)
    bio = model.hub_projector(torch.cat([
        node_out[:, model.motor_nodes, :].mean(dim=1),
        node_out[:, model.visceral_nodes, :].mean(dim=1)], dim=-1))
    clin_emb = model.clinical_encoder(clin * torch.sigmoid(model.feature_importance))
    fused = torch.cat([bio, clin_emb], dim=1)
    probs = (float(torch.sigmoid(model.head_slvh(fused)).item()),
             float(torch.sigmoid(model.head_dlv(fused)).item()),
             float(torch.sigmoid(model.head_composite(fused)).item()))
    states = torch.stack([h[rep_indices] for h in hs]).cpu().numpy()  # (7, NUM_REP, 256)
    return states, probs


def image_deviation(states_real, states_zero):
    """Per-node, per-layer ||h(image) - h(zero-image)||.

    Why not the plain hidden-state norm (what the earlier script showed)? Because
    every SAGEConv block ends in a LayerNorm, so after layer 1 EVERY node has an
    L2 norm of 16.0 +/- 0.1 (coefficient of variation 0.5-1.7%). Per-layer
    percentile rescaling stretches that 0.6% numerical spread across the full
    colour range, i.e. it renders noise as "firing". The deviation from a
    zero-image pass is the quantity that actually tracks where the X-ray signal
    has reached, and it is zero everywhere except the input nodes at layer 0."""
    return np.linalg.norm(states_real - states_zero, axis=-1)          # (7, NUM_REP)


def scale_shared(vals, hi_pct=97.0):
    """One percentile window across ALL layers so brightness is comparable
    between layers (the earlier script rescaled per layer, which is misleading)."""
    hi = np.percentile(vals, hi_pct)
    return np.clip(vals / max(1e-6, hi), 0.0, 1.0)


def compartment_curves(acts):
    out = {}
    for c in COMPARTMENT_ORDER:
        m = rep_compartments == c
        out[c] = [float(acts[s][m].mean()) for s in range(acts.shape[0])] if m.any() else [0.0] * acts.shape[0]
    return out

# ------------------------------------------------------------------------------
# 5. Pre-specified, seeded case selection
# ------------------------------------------------------------------------------
print("[4/6] Selecting test cases (pre-specified rules, seed=%d)..." % SEED)
target_cols = ['slvh', 'dlv', 'composite_slvh_dlv']
_, _, test_loader = get_dataloaders(target_cols=target_cols, batch_size=1,
                                    num_workers=2, return_clinical=True)
test_ds = test_loader.dataset
test_df = test_ds.df.reset_index(drop=True)

# model probabilities already computed for this exact test set (row-aligned)
ref = pd.read_csv(REF_ROC_CSV)
assert len(ref) == len(test_df), "reference ROC csv does not match the test split"
assert (ref['slvh_true'].values.astype(int) == test_df['slvh'].values.astype(int)).all()
p_slvh_all = ref['slvh_prob'].values
p_dlv_all = ref['dlv_prob'].values
p_comp_all = ref['composite_prob'].values

clean = ((test_df['pacemaker_or_icd'] == 0) & (test_df['heart_transplant'] == 0)
         & (test_df['lung_transplant'] == 0)).values
print(f"   Confounder-free test rows: {clean.sum():,} / {len(test_df):,}")

rng = np.random.default_rng(SEED)
used_patients = set()


def pick(mask, score, mode, rule, frac=0.10):
    """mode 'top'/'bottom': random draw from the top/bottom `frac` of `score`
    within `mask`; 'argmax'/'argmin': the single extreme; 'near': closest to 0.5."""
    m = mask & clean & ~test_df['patient_id'].isin(used_patients).values
    idx = np.where(m)[0]
    if len(idx) == 0:
        raise RuntimeError(f"no candidate rows for rule: {rule}")
    s = score[idx]
    if mode == 'top':
        k = max(1, int(np.ceil(len(idx) * frac)))
        pool = idx[np.argsort(s)[-k:]]
        chosen = int(rng.choice(pool))
    elif mode == 'bottom':
        k = max(1, int(np.ceil(len(idx) * frac)))
        pool = idx[np.argsort(s)[:k]]
        chosen = int(rng.choice(pool))
    elif mode == 'argmax':
        chosen = int(idx[np.argmax(s)])
    elif mode == 'argmin':
        chosen = int(idx[np.argmin(s)])
    elif mode == 'near':
        pool = idx[np.argsort(np.abs(s - 0.5))[:max(1, int(np.ceil(len(idx) * 0.01)))]]
        chosen = int(rng.choice(pool))
    else:
        raise ValueError(mode)
    used_patients.add(test_df['patient_id'].iloc[chosen])
    return chosen, rule


y_slvh = test_df['slvh'].values.astype(int)
y_dlv = test_df['dlv'].values.astype(int)
y_comp = test_df['composite_slvh_dlv'].values.astype(int)

SCENARIOS = [
    dict(n=1, slug='slvh_true_positive', name='SLVH True Positive',
         color='#F8766D', focus='slvh',
         sel=lambda: pick((y_slvh == 1) & (y_dlv == 0), p_slvh_all, 'top',
                          'SLVH=1, DLV=0; random draw from top 10% of P(SLVH); seed 0')),
    dict(n=2, slug='dlv_true_positive', name='DLV True Positive',
         color='#619CFF', focus='dlv',
         sel=lambda: pick((y_slvh == 0) & (y_dlv == 1), p_dlv_all, 'top',
                          'DLV=1, SLVH=0; random draw from top 10% of P(DLV); seed 0')),
    dict(n=3, slug='composite_both_positive', name='Composite: SLVH and DLV Both Present',
         color='#00BA38', focus='composite',
         sel=lambda: pick((y_slvh == 1) & (y_dlv == 1), p_comp_all, 'top',
                          'SLVH=1 and DLV=1; random draw from top 10% of P(composite); seed 0')),
    dict(n=4, slug='healthy_true_negative', name='Healthy Control: True Negative',
         color='#9ca3af', focus='composite',
         sel=lambda: pick(y_comp == 0, p_comp_all, 'bottom',
                          'all labels 0; random draw from bottom 10% of P(composite); seed 0')),
    dict(n=5, slug='borderline_case', name='Borderline Case near the 0.5 Decision Boundary',
         color='#f59e0b', focus='composite',
         sel=lambda: pick(np.ones(len(test_df), bool), p_comp_all, 'near',
                          'P(composite) closest to 0.50 (nearest 1%); random draw; seed 0')),
    dict(n=6, slug='false_positive', name='False Positive: Model Wrong, Label Negative',
         color='#a855f7', focus='composite',
         sel=lambda: pick(y_comp == 0, p_comp_all, 'argmax',
                          'composite=0 with the single highest P(composite)')),
    dict(n=7, slug='false_negative', name='False Negative: Model Missed a Positive',
         color='#ef4444', focus='composite',
         sel=lambda: pick(y_comp == 1, p_comp_all, 'argmin',
                          'composite=1 with the single lowest P(composite)')),
]

cases = []
for sc in SCENARIOS:
    row_idx, rule = sc['sel']()
    row = test_df.iloc[row_idx]
    img_t, clin_t, _ = test_ds[row_idx]
    img_c, clin_c = img_t.unsqueeze(0).to(device), clin_t.unsqueeze(0).to(device)
    st_real, probs = run_layers(img_c, clin_c)
    st_zero, probs_zero = run_layers(img_c, clin_c, zero_image=True)
    deviation = image_deviation(st_real, st_zero)
    ref_p = (p_slvh_all[row_idx], p_dlv_all[row_idx], p_comp_all[row_idx])
    dev = max(abs(a - b) for a, b in zip(probs, ref_p))
    cases.append(dict(scenario=sc, row_idx=row_idx, rule=rule, row=row,
                      deviation=deviation, probs=probs, probs_zero=probs_zero,
                      ref_probs=ref_p, ref_max_dev=dev,
                      img_tensor=img_t, clin_tensor=clin_t))
    print(f"   {sc['n']}. {sc['slug']:26s} row {row_idx:5d} | y=({row.slvh},{row.dlv},{row.composite_slvh_dlv})"
          f" | p=({probs[0]:.3f},{probs[1]:.3f},{probs[2]:.3f}) | dev vs archive {dev:.2e}")

# scenario 8: same CXR as scenario 1, shown as an explicit ablation contrast
base = cases[0]
cases.append(dict(
    scenario=dict(n=8, slug='input_ablation_contrast', color='#14b8a6', focus='composite',
                  name='Image Ablation: How Much of the Wave Comes from the X-Ray?'),
    row_idx=base['row_idx'],
    rule='same CXR as scenario 1; the model is run a second time with the 1,024 image tokens set to zero',
    row=base['row'], deviation=base['deviation'], probs=base['probs'],
    probs_zero=base['probs_zero'], ref_probs=base['ref_probs'],
    ref_max_dev=base['ref_max_dev'], img_tensor=base['img_tensor'],
    clin_tensor=base['clin_tensor'], ablation=True))
pz = base['probs_zero']
print(f"   8. input_ablation_contrast   zero-image p=({pz[0]:.3f},{pz[1]:.3f},{pz[2]:.3f})")

# ------------------------------------------------------------------------------
# 6. Rendering
# ------------------------------------------------------------------------------
BAR_COLORS = ['#F8766D', '#619CFF', '#00BA38']
STEPS = np.linspace(0, 6, NUM_FRAMES)


def interp(acts, s):
    lo = int(np.floor(s)); hi = min(6, lo + 1); f = s - lo
    return acts[lo] * (1 - f) + acts[hi] * f


def render(case):
    sc = case['scenario']
    row = case['row']
    p_color = sc['color']
    ablation = case.get('ablation')
    out_path = os.path.join(OUT_DIR, f"animation_{sc['n']:02d}_{sc['slug']}.gif")
    print(f"   Rendering {sc['n']}/8: {sc['name']}...")
    t0 = time.time()

    acts = scale_shared(case['deviation'])
    curves = compartment_curves(acts)
    reached = [float((case['deviation'][s_] > 0.01).mean()) for s_ in range(7)]
    p_slvh, p_dlv, p_comp = case['probs']
    labels = (int(row['slvh']), int(row['dlv']), int(row['composite_slvh_dlv']))

    cxr = Image.open(os.path.join(IMAGES_DIR, row['cxr_filename'])).convert('L')

    frames = []
    for t_idx, s in enumerate(STEPS):
        act_now = interp(acts, s)
        fig = plt.figure(figsize=(13.5, 6.8), dpi=100, facecolor='#080c14')
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.6, 1.0], height_ratios=[1.0, 1.0],
                               left=0.04, right=0.96, top=0.86, bottom=0.08,
                               wspace=0.18, hspace=0.34)

        # ---------------- Panel 1: connectome ----------------
        ax = fig.add_subplot(gs[:, 0]); ax.set_facecolor('#080c14')
        pre, post = display_edges[:, 0], display_edges[:, 1]
        syn = (act_now[pre] + act_now[post]) * 0.5

        q = np.where(syn < FIRE_THRESHOLD)[0][::3]
        for i in q:
            u, v = display_edges[i]
            ax.plot([x_proj[u], x_proj[v]], [y_proj[u], y_proj[v]],
                    color='#1e293b', alpha=0.18, linewidth=0.5, zorder=1)
        for i in np.where(syn >= FIRE_THRESHOLD)[0]:
            u, v = display_edges[i]
            ax.plot([x_proj[u], x_proj[v]], [y_proj[u], y_proj[v]],
                    color=p_color, alpha=min(0.85, syn[i] * 0.95), linewidth=1.1, zorder=2)

        quiet = act_now < FIRE_THRESHOLD
        ax.scatter(x_proj[quiet], y_proj[quiet], c='#334155', s=3.0, alpha=0.35, zorder=3)
        hot = act_now >= FIRE_THRESHOLD
        if hot.any():
            inten = act_now[hot]
            ax.scatter(x_proj[hot], y_proj[hot], c=p_color, s=inten * 45, alpha=0.25, zorder=4)
            ax.scatter(x_proj[hot], y_proj[hot], c='#ffffff', s=inten * 12, alpha=0.92, zorder=5)

        # the image-driven nodes get a permanent cyan ring: they are the input layer
        inp = rep_compartments == 'image_input'
        ax.scatter(x_proj[inp], y_proj[inp], facecolors='none', edgecolors='#22d3ee',
                   s=16, linewidths=0.45, alpha=0.5, zorder=6)

        ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.05)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#1e293b')
        ax.text(-0.80, 0.55, "Left optic lobe\n(resting state, no image)", color="#64748b",
                fontsize=8.5, fontweight="bold")
        ax.text(0.50, 0.55, "Right optic lobe\n(resting state, no image)", color="#64748b",
                fontsize=8.5, fontweight="bold")
        ax.text(-0.30, 0.78, "Central brain", color="#94a3b8", fontsize=10, fontweight="bold")
        ax.text(-0.42, -0.98, "Descending command & ventral nerve cord", color="#64748b",
                fontsize=9, fontweight="bold")
        ax.text(-1.10, -1.10, "cyan rings = the 1,024 nodes that receive the X-ray  |  "
                "brightness = ||h(image) - h(zero-image)||",
                color="#22d3ee", fontsize=7.6)
        layer_lbl = f"{s:.1f}" if abs(s - round(s)) > 1e-9 else f"{int(round(s))}"
        frac = np.interp(s, np.arange(7), reached)
        ax.set_title(f"Message-passing layer {layer_lbl} / 6   |   "
                     f"X-ray signal has reached {frac*100:.0f}% of drawn neurons",
                     color='#f8fafc', fontsize=10.5, fontweight="bold", pad=8)

        # inset: the actual chest X-ray
        axi = ax.inset_axes([0.015, 0.02, 0.19, 0.28])
        axi.imshow(np.array(cxr), cmap='gray'); axi.set_xticks([]); axi.set_yticks([])
        for sp in axi.spines.values():
            sp.set_color('#22d3ee'); sp.set_linewidth(0.8)
        axi.set_title("input CXR", color='#22d3ee', fontsize=7.5, pad=2)

        # ---------------- Panel 2: compartment activation ----------------
        ax2 = fig.add_subplot(gs[0, 1]); ax2.set_facecolor('#0d131f')
        xs = np.arange(7)
        for c in COMPARTMENT_ORDER:
            ax2.plot(xs, curves[c], color=COMPARTMENT_COLOR[c], linewidth=1.9,
                     label=COMPARTMENT_LABEL[c], marker='o', markersize=3)
        ax2.axvline(s, color='#fb7185', linestyle='--', linewidth=1.1, alpha=0.8)
        ax2.set_xlim(0, 6); ax2.set_ylim(0, 1.02)
        ax2.set_xlabel("Message-passing layer", color="#94a3b8", fontsize=9)
        ax2.set_ylabel("Mean deviation (scaled)", color="#94a3b8", fontsize=9)
        ax2.tick_params(colors="#64748b", labelsize=8)
        for sp in ax2.spines.values():
            sp.set_color('#1e293b')
        ax2.grid(color='#1e293b', linestyle=':', linewidth=0.6)
        leg = ax2.legend(fontsize=6.4, loc='upper left', facecolor='#0d131f',
                         edgecolor='#1e293b', labelcolor='#cbd5e1', framealpha=0.9)
        leg.get_frame().set_linewidth(0.5)
        ax2.set_title("Per-compartment mean image-induced deviation",
                      color='#f8fafc', fontsize=10, fontweight="bold")

        # ---------------- Panel 3: model outputs ----------------
        ax3 = fig.add_subplot(gs[1, 1]); ax3.set_facecolor('#0d131f')
        names = ['SLVH', 'DLV', 'Composite']
        vals = [p_slvh, p_dlv, p_comp]
        y_pos = np.arange(3)
        ax3.barh(y_pos, [1.0] * 3, color='#1e293b', height=0.45, alpha=0.5)
        ax3.barh(y_pos, vals, color=BAR_COLORS, height=0.45)
        if ablation:
            ax3.barh(y_pos, case['probs_zero'], color='#ffffff', height=0.12, alpha=0.85,
                     label='zero-image pass')
            ax3.legend(fontsize=6.6, loc='lower right', facecolor='#0d131f',
                       edgecolor='#1e293b', labelcolor='#cbd5e1')
        for i, v in enumerate(vals):
            ax3.text(min(0.80, v + 0.03), i, f"{v*100:.1f}%  (label {labels[i]})",
                     color='#ffffff', va='center', fontsize=8.5, fontweight='bold')
        ax3.axvline(0.5, color='#64748b', linestyle='--', linewidth=1.0, alpha=0.8)
        ax3.set_yticks(y_pos); ax3.set_yticklabels(names, color='#f8fafc', fontsize=9, fontweight='bold')
        ax3.set_xlim(0, 1.1); ax3.tick_params(colors="#64748b", labelsize=8)
        ax3.set_xlabel("Model output probability (uncalibrated; threshold 0.5 dashed)",
                       color="#94a3b8", fontsize=8.5)
        for sp in ax3.spines.values():
            sp.set_color('#1e293b')
        ax3.grid(axis='x', color='#1e293b', linestyle=':', linewidth=0.6)
        ax3.set_title(f"Model output — constant across layers (read out at layer 6)",
                      color='#cbd5e1', fontsize=9.5, fontweight="bold")

        # ---------------- headers ----------------
        fig.suptitle(f"Scenario {sc['n']}: {sc['name']}", color='#ffffff',
                     fontsize=13, fontweight='bold', y=0.965)
        sub = (f"Patient {str(row['patient_id'])[:10]}…  |  age {int(row['age'])}, sex {row['sex']}  |  "
               f"ground truth SLVH={labels[0]} DLV={labels[1]} composite={labels[2]}  |  "
               f"real activations from the trained 80k BANC checkpoint — descriptive, not evidence")
        fig.text(0.5, 0.915, sub, color='#94a3b8', fontsize=8.5, ha='center')

        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        frames.append(Image.fromarray(buf).convert('RGB'))
        plt.close(fig)

    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=FRAME_MS, loop=0, optimize=True)
    print(f"      saved {out_path}  ({frames[0].size[0]}x{frames[0].size[1]}, "
          f"{len(frames)} frames, {time.time()-t0:.1f}s)")
    return out_path


print("[5/6] Rendering animations...")
paths = [render(c) for c in cases]

# ------------------------------------------------------------------------------
# 7. Provenance
# ------------------------------------------------------------------------------
print("[6/6] Writing scenarios.json and README.md...")
abl_delta = cases[-1]['deviation']
input_mask = rep_compartments == 'image_input'
manifest = {
    'generated': pd.Timestamp.now().isoformat(),
    'checkpoint': os.path.relpath(CKPT_PATH, ROOT),
    'checkpoint_epoch': int(ckpt['epoch']),
    'checkpoint_val_mean_auroc': float(ckpt['val_mean_auc']),
    'graph': {'nodes': int(N_NODES), 'edges': int(circuit['edge_index'].size(1))},
    'seed': SEED,
    'frames_per_gif': NUM_FRAMES, 'frame_ms': FRAME_MS,
    'neurons_drawn': int(NUM_REP), 'fibers_drawn': int(len(display_edges)),
    'image_driven_nodes': {'rows': '0-1023', 'super_classes': {k: int(v) for k, v in sc_in.items()},
                           'note': "the trained model does NOT feed the image into circuit['idx_visual']"},
    'exclusions': 'pacemaker_or_icd, heart_transplant, lung_transplant all == 0; one unique patient per scenario',
    'layernorm_note': ('per-node hidden-state L2 norm is ~16.0 +/- 0.1 after every '
                       'LayerNorm block (CV 0.5-1.7%), so it carries almost no per-node '
                       'information; brightness therefore uses ||h(image)-h(zero-image)||'),
    'ablation_check': {
        'probs_real': list(cases[-1]['probs']),
        'probs_zero_image': list(cases[-1]['probs_zero']),
        'mean_deviation_image_nodes': float(abl_delta[:, input_mask].mean()),
        'mean_deviation_other_nodes': float(abl_delta[:, ~input_mask].mean()),
        'fraction_of_drawn_neurons_reached_per_layer':
            [float((abl_delta[s_] > 0.01).mean()) for s_ in range(7)],
    },
    'scenarios': [],
}
for c, p in zip(cases, paths):
    r = c['row']
    manifest['scenarios'].append({
        'n': c['scenario']['n'], 'slug': c['scenario']['slug'], 'name': c['scenario']['name'],
        'gif': os.path.relpath(p, ROOT), 'selection_rule': c['rule'],
        'test_row_index': int(c['row_idx']),
        'patient_id': str(r['patient_id']), 'cxr_filename': str(r['cxr_filename']),
        'age': int(r['age']), 'sex': str(r['sex']), 'cxr_year': int(r['cxr_year']),
        'labels': {'slvh': int(r['slvh']), 'dlv': int(r['dlv']),
                   'composite': int(r['composite_slvh_dlv'])},
        'echo': {'ivsd': float(r['ivsd']), 'lvpwd': float(r['lvpwd']), 'lvidd': float(r['lvidd'])},
        'model_probs': {'slvh': c['probs'][0], 'dlv': c['probs'][1], 'composite': c['probs'][2]},
        'model_probs_zero_image': {'slvh': c['probs_zero'][0], 'dlv': c['probs_zero'][1],
                                   'composite': c['probs_zero'][2]},
        'archive_probs': {'slvh': float(c['ref_probs'][0]), 'dlv': float(c['ref_probs'][1]),
                          'composite': float(c['ref_probs'][2])},
        'max_deviation_vs_archive': float(c['ref_max_dev']),
    })
with open(os.path.join(OUT_DIR, 'scenarios.json'), 'w') as f:
    json.dump(manifest, f, indent=2)

readme = f"""# Real-activation firing animations — trained 80k BANC Bio-GNN

Generated {manifest['generated']} by `scripts/generate_real_model_firing_animations.py`.

## What these are
Every neuron's brightness is its **image-induced deviation**: the model is run twice on the
same case, once normally and once with the 1,024 image tokens zeroed, and the brightness is
`||h_node(image) - h_node(zero-image)||` at each layer. This is computed with the **trained**
model (`{manifest['checkpoint']}`, epoch {manifest['checkpoint_epoch']}, best validation mean
AUROC {manifest['checkpoint_val_mean_auroc']:.4f}) on a **real test-set chest X-ray**. The 7
time steps are the input state plus the 6 SAGEConv message-passing layers; the 22 frames
interpolate linearly between them. The probability bars are the model's own sigmoid outputs,
read out once at layer 6.

### Why not the plain hidden-state norm
Every message-passing block ends in a LayerNorm, so after layer 1 **every one of the 80,195
nodes has an L2 norm of 16.0 +/- 0.1** (coefficient of variation 0.5-1.7%). Rescaling that
per layer, as `scripts/generate_model_synaptic_firing_simulation.py` does, stretches a 0.6%
numerical spread across the full colour range: it renders noise as "firing". The deviation
from a zero-image pass is zero everywhere except the input nodes at layer 0 and then spreads
along real synapses, so it tracks where the X-ray signal actually goes.

Contrast this with `reports/figures/decision_firing_animations_en/`, where the neuron
activity is hand-authored sigmoid/sine envelopes on a synthetic distance-based graph and
no model or image is loaded at all.

## Honest-visualisation note
The trained model writes the 1,024 image tokens into node rows 0-1023, which are
{sc_in} — **not** the optic-lobe neurons in `circuit['idx_visual']`. The cyan rings in
the left panel mark the nodes that actually receive the X-ray. The optic lobe carries only
the learned resting state. This is a wiring bug in `ultra_2026_multimodal_model.py`;
fixing it requires retraining and is tracked in `improvement_plan.md`.

## Ablation check (scenario 8)
Same X-ray, second pass with the image tokens zeroed:

| | SLVH | DLV | Composite |
|---|---|---|---|
| real image | {cases[-1]['probs'][0]:.3f} | {cases[-1]['probs'][1]:.3f} | {cases[-1]['probs'][2]:.3f} |
| zero image | {cases[-1]['probs_zero'][0]:.3f} | {cases[-1]['probs_zero'][1]:.3f} | {cases[-1]['probs_zero'][2]:.3f} |

Mean image-induced deviation: **{manifest['ablation_check']['mean_deviation_image_nodes']:.2f}**
on the image-driven nodes vs **{manifest['ablation_check']['mean_deviation_other_nodes']:.2f}** elsewhere.
Fraction of drawn neurons reached by the image signal, layer 0 to 6:
{', '.join(f"{v*100:.0f}%" for v in manifest['ablation_check']['fraction_of_drawn_neurons_reached_per_layer'])}.

## Case selection
Pre-specified and seeded (seed {SEED}); no cherry-picking. Test split only, rebuilt exactly
as `src/dataset.py` does. Pacemaker/ICD, heart-transplant and lung-transplant patients are
excluded, and each scenario uses a different patient. Per-scenario rules, patient ids and
probabilities are in `scenarios.json`.

## Status
These GIFs are **descriptive, not evidence**. They show what the network does on single
cases; they do not test any hypothesis and do not support a claim that connectome topology
helps. That question is what the controlled grid in `improvement_plan.md` is for.
"""
with open(os.path.join(OUT_DIR, 'README.md'), 'w') as f:
    f.write(readme)

print("\n" + "=" * 78)
print(f"Done. {len(paths)} GIFs + scenarios.json + README.md in {os.path.relpath(OUT_DIR, ROOT)}")
print("=" * 78)
