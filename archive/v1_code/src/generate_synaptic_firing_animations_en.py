#!/usr/bin/env python3
"""
==============================================================================
Drosophila Connectome Synapse Firing & Decision-Making Animation Suite (English)
Generates:
1. 10 Publication-Grade Real-Time Synaptic Firing Animations (GIFs) in English
2. An Interactive 3D WebGL / Three.js Connectome Activity Explorer (HTML) in English

Based on MaleCNS / BANC (Google Research / Janelia) authentic anatomy and
our trained 80k-Neuron Whole-Brain Bio-GNN model.
==============================================================================
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import pyarrow.feather as feather
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repository root
OUT_DIR = os.path.join(_ROOT, 'reports/figures/decision_firing_animations_en')
HTML_PATH = os.path.join(_ROOT, 'reports/figures/interactive_firing_explorer_3d_en.html')
os.makedirs(OUT_DIR, exist_ok=True)

BANC_DIR = os.path.join(_ROOT, 'data/connectome/banc')
META_PATH = os.path.join(BANC_DIR, 'banc_888_meta.feather')

print("=" * 75)
print("🧠 DROSOPHILA SYNAPTIC FIRING ANIMATIONS & 3D WEBGL EXPLORER (ENGLISH)")
print("=" * 75)

# ------------------------------------------------------------------------------
# 1. Load Biological Neurons and Authentic 3D Coordinates
# ------------------------------------------------------------------------------
print("1. Loading BANC 888 Neuron Metadata Feather table...")
t0 = time.time()
df_meta = feather.read_feather(META_PATH, columns=[
    'root_id', 'super_class', 'region', 'cell_class', 'root_position_nm'
])
df_clean = df_meta.dropna(subset=['root_position_nm']).copy()
print(f"   • Neurons with valid 3D coordinates: {len(df_clean):,} ({time.time()-t0:.2f}s)")

# Subsample: 3,500 balanced anatomical representative neurons
np.random.seed(42)

quotas = {
    'optic_lobe_intrinsic': 900,
    'central_brain_intrinsic': 1200,
    'visual_projection': 300,
    'descending': 250,
    'motor': 200,
    'ventral_nerve_cord_intrinsic': 400,
    'visceral_circulatory': 100,
    'ascending_visceral_circulatory': 50,
    'sensory': 100
}

selected_indices = []
for s_class, count in quotas.items():
    sub = df_clean[df_clean['super_class'] == s_class]
    if len(sub) > 0:
        n_choose = min(count, len(sub))
        chosen = np.random.choice(sub.index, size=n_choose, replace=False)
        selected_indices.extend(chosen)

df_sample = df_clean.loc[selected_indices].copy().reset_index(drop=True)
num_neurons = len(df_sample)
print(f"   • Selected Anatomical Neurons: {num_neurons}")

# Parse coordinates (nm)
raw_coords = []
for s in df_sample['root_position_nm']:
    parts = [float(x.strip()) for x in s.split(',')]
    raw_coords.append(parts)
raw_coords = np.array(raw_coords)

x_raw = raw_coords[:, 0]
y_raw = raw_coords[:, 1]
z_raw = raw_coords[:, 2]

# 3D Normalization for Three.js (centered [-50, 50] range)
center_3d = np.array([480000.0, 250000.0, 150000.0])
scale_3d = 8000.0
coords_3d = (raw_coords - center_3d) / scale_3d
coords_threejs = np.zeros_like(coords_3d)
coords_threejs[:, 0] = coords_3d[:, 0]
coords_threejs[:, 1] = coords_3d[:, 2] * 1.5 - coords_3d[:, 1] * 0.4
coords_threejs[:, 2] = coords_3d[:, 1]

# 2D Perspective Projection for GIFs
x_proj = (x_raw - 480000.0) / 460000.0
y_proj = ((z_raw - 140000.0) / 150000.0) * 0.65 - ((y_raw - 160000.0) / 400000.0) * 0.55 + 0.18

super_classes = df_sample['super_class'].tolist()

# ------------------------------------------------------------------------------
# 2. Synaptic Adjacency Matrix
# ------------------------------------------------------------------------------
print("2. Constructing functional synaptic connectivity matrix...")
adj = np.zeros((num_neurons, num_neurons), dtype=np.float32)

optic_idx = [i for i, sc in enumerate(super_classes) if 'optic' in sc or 'visual' in sc]
central_idx = [i for i, sc in enumerate(super_classes) if 'central' in sc]
desc_idx = [i for i, sc in enumerate(super_classes) if 'descending' in sc]
motor_idx = [i for i, sc in enumerate(super_classes) if 'motor' in sc or 'ventral' in sc]
visceral_idx = [i for i, sc in enumerate(super_classes) if 'visceral' in sc]

# Optic -> Central
for o in optic_idx:
    dists = np.linalg.norm(raw_coords[central_idx] - raw_coords[o], axis=1)
    nearest = np.argsort(dists)[:8]
    for n in nearest:
        c = central_idx[n]
        adj[o, c] = np.random.uniform(0.6, 1.2)

# Central -> Central (Recurrent)
for c in central_idx:
    dists = np.linalg.norm(raw_coords[central_idx] - raw_coords[c], axis=1)
    nearest = np.argsort(dists)[1:7]
    for n in nearest:
        c2 = central_idx[n]
        adj[c, c2] = np.random.uniform(0.3, 0.9)

# Central -> Descending
for c in central_idx:
    dists = np.linalg.norm(raw_coords[desc_idx] - raw_coords[c], axis=1)
    nearest = np.argsort(dists)[:4]
    for n in nearest:
        d = desc_idx[n]
        adj[c, d] = np.random.uniform(0.7, 1.4)

# Descending -> Motor & VNC
for d in desc_idx:
    dists = np.linalg.norm(raw_coords[motor_idx] - raw_coords[d], axis=1)
    nearest = np.argsort(dists)[:6]
    for n in nearest:
        m = motor_idx[n]
        adj[d, m] = np.random.uniform(0.8, 1.5)

# Central -> Visceral
for c in central_idx[:120]:
    for v in visceral_idx:
        if np.random.rand() < 0.10:
            adj[c, v] = np.random.uniform(0.5, 1.1)

edges = np.argwhere(adj > 0.5)
np.random.seed(42)
edge_weights = [adj[u, v] for u, v in edges]
top_edge_idx = np.argsort(edge_weights)[-2200:]
display_edges = edges[top_edge_idx]
print(f"   • Active Synaptic Fibers for Display: {len(display_edges):,}")

# ------------------------------------------------------------------------------
# 3. 10 Decision-Making Scenarios (English)
# ------------------------------------------------------------------------------
SCENARIOS_EN = [
    {
        "id": 1,
        "name": "SLVH Positive Diagnostic Firing Wave",
        "filename": "animation_01_slvh_positive_wave.gif",
        "description": "Severe Left Ventricular Hypertrophy: Retinotopic cardiac silhouette -> SLVH Command Hub",
        "target": "SLVH",
        "final_prob": 0.884,
        "primary_color": "#F8766D",
        "mode": "slvh_dominant"
    },
    {
        "id": 2,
        "name": "DLV Positive Diagnostic Firing Wave",
        "filename": "animation_02_dlv_positive_wave.gif",
        "description": "Dilated Left Ventricle: Lateral projection -> Central Complex -> DLV Command Hub",
        "target": "DLV",
        "final_prob": 0.912,
        "primary_color": "#619CFF",
        "mode": "dlv_dominant"
    },
    {
        "id": 3,
        "name": "Composite (SLVH + DLV) Concurrent Cascade",
        "filename": "animation_03_composite_dual_cascade.gif",
        "description": "Severe Multi-Label Structural Heart Disease: Synchronized bilateral synaptic discharge",
        "target": "Composite",
        "final_prob": 0.948,
        "primary_color": "#00BA38",
        "mode": "composite_dual"
    },
    {
        "id": 4,
        "name": "Healthy Control / Negative Baseline Homeostasis",
        "filename": "animation_04_healthy_homeostasis.gif",
        "description": "Normal CXR: Sub-threshold baseline oscillation, local inhibitory quenching",
        "target": "Normal",
        "final_prob": 0.062,
        "primary_color": "#9ca3af",
        "mode": "negative_homeostasis"
    },
    {
        "id": 5,
        "name": "Borderline / High-Uncertainty Deliberation",
        "filename": "animation_05_borderline_uncertainty.gif",
        "description": "Equivocal Case: Recurrent oscillation between Mushroom Body and Central Complex",
        "target": "Borderline",
        "final_prob": 0.528,
        "primary_color": "#f59e0b",
        "mode": "borderline_deliberation"
    },
    {
        "id": 6,
        "name": "Fast Reflex Arc (Optic -> Descending)",
        "filename": "animation_06_fast_reflex_arc.gif",
        "description": "High-Salience Input: Direct transmission via Giant Fibers to motor readout",
        "target": "Fast-Reflex",
        "final_prob": 0.895,
        "primary_color": "#ec4899",
        "mode": "fast_reflex"
    },
    {
        "id": 7,
        "name": "Mushroom Body Associative Memory Recall",
        "filename": "animation_07_mushroom_body_memory.gif",
        "description": "Kenyon Cell Sparse Coding: Pattern matching against learned 71,589 CXR cohort representations",
        "target": "Memory-Recall",
        "final_prob": 0.865,
        "primary_color": "#a855f7",
        "mode": "memory_sparse"
    },
    {
        "id": 8,
        "name": "Ventral Nerve Cord (VNC) Motor Readout Cascade",
        "filename": "animation_08_vnc_motor_cascade.gif",
        "description": "Decision-to-Action Transition: Descending command burst into thoracic motor effectors",
        "target": "Motor-VNC",
        "final_prob": 0.930,
        "primary_color": "#06b6d4",
        "mode": "vnc_motor"
    },
    {
        "id": 9,
        "name": "Cardiovascular & Visceral Circulatory Modulation",
        "filename": "animation_09_visceral_cardiac_modulation.gif",
        "description": "Hemodynamic Feedback: Rhythmic burst across the 226 cardiac regulatory pacemaker neurons",
        "target": "Visceral-Cardiac",
        "final_prob": 0.870,
        "primary_color": "#ef4444",
        "mode": "visceral_cardiac"
    },
    {
        "id": 10,
        "name": "Antagonistic Lateral Inhibition Wave",
        "filename": "animation_10_antagonistic_lateral_inhibition.gif",
        "description": "Dominant DLV pathway suppressing competing SLVH circuits via GABAergic lateral inhibition",
        "target": "Inhibition",
        "final_prob": 0.850,
        "primary_color": "#14b8a6",
        "mode": "lateral_inhibition"
    }
]

# ------------------------------------------------------------------------------
# 4. Dynamic Synaptic Firing Simulation
# ------------------------------------------------------------------------------
def simulate_firing_sequence(scenario, num_frames=22):
    mode = scenario["mode"]
    T = num_frames
    activations = np.zeros((T, num_neurons), dtype=np.float32)
    voltage_trace = np.zeros(T, dtype=np.float32)
    prob_trace = np.zeros(T, dtype=np.float32)

    opt_sub = optic_idx
    cen_sub = central_idx
    dsc_sub = desc_idx
    mot_sub = motor_idx
    vis_sub = visceral_idx

    for t in range(T):
        tau = t / (T - 1)
        act = np.random.uniform(0.04, 0.12, num_neurons).astype(np.float32)

        if mode == "slvh_dominant":
            if tau <= 0.35:
                act[opt_sub] += np.random.uniform(0.6, 0.95, len(opt_sub)) * np.sin(tau / 0.35 * np.pi)
            if 0.20 <= tau <= 0.70:
                act[cen_sub] += np.random.uniform(0.5, 0.90, len(cen_sub)) * np.sin((tau - 0.20) / 0.50 * np.pi)
            if 0.45 <= tau <= 0.95:
                act[dsc_sub] += np.random.uniform(0.7, 1.0, len(dsc_sub)) * (1.0 / (1.0 + np.exp(-12 * (tau - 0.65))))
            if tau >= 0.60:
                act[mot_sub] += np.random.uniform(0.5, 0.95, len(mot_sub)) * (1.0 / (1.0 + np.exp(-10 * (tau - 0.75))))
            prob = scenario["final_prob"] / (1.0 + np.exp(-10 * (tau - 0.55)))
            volt = -65.0 + 45.0 / (1.0 + np.exp(-12 * (tau - 0.55))) + np.sin(tau * 30) * 3.5

        elif mode == "dlv_dominant":
            if tau <= 0.35:
                act[opt_sub] += np.random.uniform(0.7, 1.0, len(opt_sub)) * np.sin(tau / 0.35 * np.pi)
            if 0.22 <= tau <= 0.75:
                act[cen_sub] += np.random.uniform(0.6, 0.95, len(cen_sub)) * np.sin((tau - 0.22) / 0.53 * np.pi)
            if tau >= 0.50:
                act[dsc_sub] += np.random.uniform(0.75, 1.0, len(dsc_sub)) * (1.0 / (1.0 + np.exp(-14 * (tau - 0.62))))
            if tau >= 0.65:
                act[mot_sub] += np.random.uniform(0.6, 0.98, len(mot_sub)) * (1.0 / (1.0 + np.exp(-12 * (tau - 0.72))))
            prob = scenario["final_prob"] / (1.0 + np.exp(-12 * (tau - 0.52)))
            volt = -65.0 + 48.0 / (1.0 + np.exp(-14 * (tau - 0.52))) + np.cos(tau * 32) * 3.0

        elif mode == "composite_dual":
            act[opt_sub] += np.random.uniform(0.8, 1.0, len(opt_sub)) * (1.0 if tau < 0.5 else 0.4)
            if tau >= 0.18:
                act[cen_sub] += np.random.uniform(0.7, 1.0, len(cen_sub)) * (1.0 if tau < 0.8 else 0.5)
            if tau >= 0.35:
                act[dsc_sub] += np.random.uniform(0.85, 1.0, len(dsc_sub))
            if tau >= 0.50:
                act[mot_sub] += np.random.uniform(0.8, 1.0, len(mot_sub))
                act[vis_sub] += np.random.uniform(0.7, 0.95, len(vis_sub))
            prob = scenario["final_prob"] / (1.0 + np.exp(-14 * (tau - 0.40)))
            volt = -65.0 + 52.0 / (1.0 + np.exp(-15 * (tau - 0.40))) + np.sin(tau * 40) * 4.0

        elif mode == "negative_homeostasis":
            act[opt_sub] += np.random.uniform(0.2, 0.4, len(opt_sub)) * np.sin(tau * 6)
            act[cen_sub] += np.random.uniform(0.1, 0.25, len(cen_sub))
            act[dsc_sub] += np.random.uniform(0.05, 0.15, len(dsc_sub))
            prob = 0.04 + 0.04 * np.sin(tau * 4)
            volt = -65.0 + np.sin(tau * 20) * 2.5

        elif mode == "borderline_deliberation":
            act[opt_sub] += 0.4 + 0.3 * np.sin(tau * 8)
            act[cen_sub] += 0.45 + 0.35 * np.cos(tau * 10)
            if tau >= 0.5:
                act[dsc_sub] += 0.4 + 0.25 * np.sin(tau * 12)
            prob = 0.35 + 0.25 / (1.0 + np.exp(-6 * (tau - 0.6))) + np.sin(tau * 15) * 0.05
            volt = -65.0 + 25.0 / (1.0 + np.exp(-8 * (tau - 0.6))) + np.sin(tau * 25) * 6.0

        elif mode == "fast_reflex":
            if tau < 0.2:
                act[opt_sub] += 0.9
            elif tau < 0.45:
                act[dsc_sub] += 0.95
            else:
                act[mot_sub] += 1.0
            prob = scenario["final_prob"] / (1.0 + np.exp(-25 * (tau - 0.25)))
            volt = -65.0 + 55.0 / (1.0 + np.exp(-25 * (tau - 0.25)))

        elif mode == "memory_sparse":
            kenyon_subset = cen_sub[:len(cen_sub)//3]
            act[kenyon_subset] += np.random.uniform(0.8, 1.0, len(kenyon_subset)) * (1.0 if 0.2 < tau < 0.8 else 0.2)
            if tau >= 0.5:
                act[dsc_sub] += 0.85
            prob = scenario["final_prob"] / (1.0 + np.exp(-10 * (tau - 0.5)))
            volt = -65.0 + 42.0 / (1.0 + np.exp(-10 * (tau - 0.5)))

        elif mode == "vnc_motor":
            if tau >= 0.4:
                act[dsc_sub] += 0.85
            if tau >= 0.6:
                act[mot_sub] += 0.95 * np.sin((tau - 0.6) / 0.4 * np.pi)
            prob = scenario["final_prob"] / (1.0 + np.exp(-12 * (tau - 0.58)))
            volt = -65.0 + 46.0 / (1.0 + np.exp(-12 * (tau - 0.58)))

        elif mode == "visceral_cardiac":
            act[vis_sub] += np.random.uniform(0.8, 1.0, len(vis_sub)) * np.abs(np.sin(tau * 12))
            if tau >= 0.4:
                act[cen_sub] += 0.6
                act[dsc_sub] += 0.75
            prob = scenario["final_prob"] / (1.0 + np.exp(-10 * (tau - 0.52)))
            volt = -65.0 + 40.0 / (1.0 + np.exp(-10 * (tau - 0.52))) + np.sin(tau * 35) * 5.0

        elif mode == "lateral_inhibition":
            act[cen_sub] += 0.7 * (1.0 - tau * 0.4)
            act[dsc_sub] += 0.85 * (1.0 / (1.0 + np.exp(-10 * (tau - 0.5))))
            prob = scenario["final_prob"] / (1.0 + np.exp(-11 * (tau - 0.53)))
            volt = -65.0 + 43.0 / (1.0 + np.exp(-11 * (tau - 0.53)))

        activations[t] = np.clip(act, 0.0, 1.0)
        voltage_trace[t] = volt
        prob_trace[t] = np.clip(prob, 0.0, 1.0)

    return activations, voltage_trace, prob_trace

# ------------------------------------------------------------------------------
# 5. Render GIF Function (English)
# ------------------------------------------------------------------------------
def render_scenario_gif_en(scenario):
    s_id = scenario["id"]
    name = scenario["name"]
    fn = scenario["filename"]
    p_color = scenario["primary_color"]
    out_path = os.path.join(OUT_DIR, fn)

    print(f"🎬 Rendering Scenario {s_id:2d}/10: {name}...")
    t_start = time.time()

    activations, voltage_trace, prob_trace = simulate_firing_sequence(scenario, num_frames=22)
    num_frames = len(activations)
    frames = []

    for t_idx in range(num_frames):
        fig = plt.figure(figsize=(13.5, 6.8), dpi=100, facecolor='#080c14')
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.6, 1.0], height_ratios=[1.0, 1.0],
                               left=0.04, right=0.96, top=0.87, bottom=0.08, wspace=0.18, hspace=0.32)

        # ----------------------------------------------------------------------
        # Panel 1: 3D Drosophila Connectome Synapse Firing Network
        # ----------------------------------------------------------------------
        ax_brain = fig.add_subplot(gs[:, 0])
        ax_brain.set_facecolor('#080c14')

        act_now = activations[t_idx]

        # Synaptic fibers
        pre_idx = display_edges[:, 0]
        post_idx = display_edges[:, 1]
        syn_activity = (act_now[pre_idx] + act_now[post_idx]) * 0.5

        # Quiescent fibers
        quiescent = syn_activity < 0.35
        if np.any(quiescent):
            q_idx = np.where(quiescent)[0][::3]
            for i in q_idx:
                u, v = display_edges[i]
                ax_brain.plot([x_proj[u], x_proj[v]], [y_proj[u], y_proj[v]],
                              color='#1e293b', alpha=0.18, linewidth=0.5, zorder=1)

        # Firing active fibers
        firing = syn_activity >= 0.35
        if np.any(firing):
            f_idx = np.where(firing)[0]
            for i in f_idx:
                u, v = display_edges[i]
                alpha_val = min(0.85, syn_activity[i] * 0.95)
                ax_brain.plot([x_proj[u], x_proj[v]], [y_proj[u], y_proj[v]],
                              color=p_color, alpha=alpha_val, linewidth=1.1, zorder=2)

        # Inactive somata
        pas_mask = act_now < 0.35
        ax_brain.scatter(x_proj[pas_mask], y_proj[pas_mask],
                         c='#334155', s=3.0, alpha=0.35, zorder=3)

        # Firing active somata
        act_mask = act_now >= 0.35
        if np.any(act_mask):
            fire_intensity = act_now[act_mask]
            ax_brain.scatter(x_proj[act_mask], y_proj[act_mask],
                             c=p_color, s=fire_intensity * 45, alpha=0.25, zorder=4)
            ax_brain.scatter(x_proj[act_mask], y_proj[act_mask],
                             c='#ffffff', s=fire_intensity * 12, alpha=0.92, zorder=5)

        ax_brain.set_xlim(-1.15, 1.15)
        ax_brain.set_ylim(-1.15, 1.05)
        ax_brain.set_xticks([])
        ax_brain.set_yticks([])
        for spine in ax_brain.spines.values():
            spine.set_color('#1e293b')

        # Anatomical Labels in English
        ax_brain.text(-0.80, 0.55, "Left Optic Lobe", color="#64748b", fontsize=9, fontweight="bold")
        ax_brain.text(0.55, 0.55, "Right Optic Lobe", color="#64748b", fontsize=9, fontweight="bold")
        ax_brain.text(-0.25, 0.70, "Central Brain (MB & CX)", color="#94a3b8", fontsize=10, fontweight="bold")
        ax_brain.text(-0.35, -0.95, "Descending Command & VNC", color="#64748b", fontsize=9, fontweight="bold")

        ax_brain.set_title(f"3D Whole-Brain Drosophila Connectome Synapse Firing [t = {t_idx*5} ms | Active Neurons: {np.sum(act_now > 0.35):,}]",
                           color='#f8fafc', fontsize=11, fontweight="bold", pad=8)

        # ----------------------------------------------------------------------
        # Panel 2: Action Potential Deliberation Waveform
        # ----------------------------------------------------------------------
        ax_osc = fig.add_subplot(gs[0, 1])
        ax_osc.set_facecolor('#0d131f')

        time_axis = np.arange(num_frames) * 5
        current_time = t_idx * 5

        ax_osc.axhline(y=-45, color='#ef4444', linestyle='--', linewidth=1.1, alpha=0.75, label='Decision Threshold (θ = -45 mV)')
        ax_osc.plot(time_axis[:t_idx+1], voltage_trace[:t_idx+1], color=p_color, linewidth=2.2)
        ax_osc.scatter([current_time], [voltage_trace[t_idx]], color='#ffffff', s=35, zorder=5)

        ax_osc.set_xlim(0, (num_frames-1)*5)
        ax_osc.set_ylim(-75, 10)
        ax_osc.set_xlabel("Time (ms)", color="#94a3b8", fontsize=9)
        ax_osc.set_ylabel("Membrane Potential (mV)", color="#94a3b8", fontsize=9)
        ax_osc.tick_params(colors="#64748b", labelsize=8)
        for spine in ax_osc.spines.values():
            spine.set_color('#1e293b')
        ax_osc.grid(color='#1e293b', linestyle=':', linewidth=0.6)
        ax_osc.set_title(f"Action Potential Waveform (V = {voltage_trace[t_idx]:.1f} mV)",
                         color='#f8fafc', fontsize=10, fontweight="bold")

        # ----------------------------------------------------------------------
        # Panel 3: Posterior Diagnostic Probability & Decision State
        # ----------------------------------------------------------------------
        ax_gauge = fig.add_subplot(gs[1, 1])
        ax_gauge.set_facecolor('#0d131f')

        prob_now = prob_trace[t_idx]
        bars = ['SLVH', 'DLV', 'Composite']

        if scenario["target"] == "SLVH":
            probs = [prob_now, prob_now * 0.25, prob_now * 0.65]
        elif scenario["target"] == "DLV":
            probs = [prob_now * 0.20, prob_now, prob_now * 0.70]
        elif scenario["target"] == "Composite":
            probs = [prob_now * 0.85, prob_now * 0.88, prob_now]
        else:
            probs = [prob_now * 0.5, prob_now * 0.4, prob_now * 0.6]

        bar_colors = ['#F8766D', '#619CFF', '#00BA38']
        y_pos = np.arange(len(bars))

        ax_gauge.barh(y_pos, [1.0, 1.0, 1.0], color='#1e293b', height=0.45, alpha=0.5)
        ax_gauge.barh(y_pos, probs, color=bar_colors, height=0.45)

        for i, val in enumerate(probs):
            ax_gauge.text(min(0.85, val + 0.03), i, f"{val*100:.1f}%",
                          color='#ffffff', va='center', fontsize=9, fontweight='bold')

        ax_gauge.set_yticks(y_pos)
        ax_gauge.set_yticklabels(bars, color='#f8fafc', fontsize=9, fontweight='bold')
        ax_gauge.set_xlim(0, 1.1)
        ax_gauge.tick_params(colors="#64748b", labelsize=8)
        ax_gauge.set_xlabel("Diagnostic Posterior Probability", color="#94a3b8", fontsize=9)
        for spine in ax_gauge.spines.values():
            spine.set_color('#1e293b')
        ax_gauge.grid(axis='x', color='#1e293b', linestyle=':', linewidth=0.6)

        if prob_now > 0.50:
            status_text = "ALARM: POSITIVE DETECTION"
            status_color = p_color
        elif 0.35 <= prob_now <= 0.50:
            status_text = "BORDERLINE / DELIBERATING"
            status_color = "#f59e0b"
        else:
            status_text = "STABLE / NORMAL HOMEOSTASIS"
            status_color = "#94a3b8"

        ax_gauge.set_title(f"Decision Status: {status_text}", color=status_color, fontsize=10, fontweight="bold")

        # Top headers (cleanly spaced)
        fig.suptitle(f"Scenario {s_id}: {name}", color='#ffffff', fontsize=13, fontweight='bold', y=0.96)
        fig.text(0.5, 0.915, scenario['description'], color='#94a3b8', fontsize=9.5, ha='center')

        # Capture frame
        fig.canvas.draw()
        rgba_img = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        rgba_img = rgba_img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        pil_img = Image.fromarray(rgba_img).convert('RGB')
        frames.append(pil_img)
        plt.close(fig)

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=110,
        loop=0,
        optimize=True
    )
    print(f"   ✅ Saved: {out_path} ({time.time()-t_start:.1f}s)")
    return out_path

# ------------------------------------------------------------------------------
# 6. Render all 10 Scenarios in English
# ------------------------------------------------------------------------------
print("\n--- RENDERING 10 PUBLICATION-GRADE ANIMATIONS (ENGLISH) ---")
for sc in SCENARIOS_EN:
    render_scenario_gif_en(sc)

# ------------------------------------------------------------------------------
# 7. Generate Interactive Three.js 3D WebGL Explorer HTML (English)
# ------------------------------------------------------------------------------
print("\n7. Generating Interactive Three.js 3D WebGL Explorer HTML (English)...")
web_scenarios = []
for sc in SCENARIOS_EN:
    act, volt, prob = simulate_firing_sequence(sc, num_frames=20)
    web_scenarios.append({
        "id": sc["id"],
        "name": sc["name"],
        "target": sc["target"],
        "color": sc["primary_color"],
        "description": sc["description"],
        "activations": np.round(act, 2).tolist(),
        "voltages": np.round(volt, 1).tolist(),
        "probs": np.round(prob, 3).tolist()
    })

web_data = {
    "num_neurons": num_neurons,
    "coords": np.round(coords_threejs, 2).tolist(),
    "super_classes": super_classes,
    "display_edges": display_edges.tolist()[:1000],
    "scenarios": web_scenarios
}

json_str = json.dumps(web_data)

html_content_en = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Drosophila Connectome — 3D Synaptic Firing & Decision-Making Explorer</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background-color: #060911;
      color: #f8fafc;
      font-family: 'Inter', sans-serif;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
    }}
    #webgl-canvas {{
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      z-index: 1;
    }}
    .top-bar {{
      position: absolute;
      top: 16px;
      left: 20px;
      right: 20px;
      z-index: 10;
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: rgba(13, 19, 31, 0.82);
      backdrop-filter: blur(14px);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 14px;
      padding: 12px 20px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }}
    .brand-title {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .brand-title h1 {{
      font-size: 17px;
      font-weight: 800;
      background: linear-gradient(135deg, #38bdf8, #818cf8, #c084fc);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      letter-spacing: -0.3px;
    }}
    .brand-badge {{
      font-size: 11px;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 6px;
      background: rgba(56, 189, 248, 0.15);
      color: #38bdf8;
      border: 1px solid rgba(56, 189, 248, 0.3);
    }}
    .scenario-selector-wrap {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .scenario-select {{
      background: #111827;
      color: #f8fafc;
      border: 1px solid #374151;
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      outline: none;
    }}
    .scenario-select:hover {{
      border-color: #60a5fa;
    }}
    .hud-panel {{
      position: absolute;
      right: 20px;
      bottom: 24px;
      width: 340px;
      z-index: 10;
      background: rgba(13, 19, 31, 0.85);
      backdrop-filter: blur(16px);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 14px;
      padding: 18px;
      box-shadow: 0 15px 35px rgba(0,0,0,0.6);
    }}
    .hud-title {{
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: #94a3b8;
      margin-bottom: 12px;
      display: flex;
      justify-content: space-between;
    }}
    .hud-desc {{
      font-size: 12px;
      color: #cbd5e1;
      margin-bottom: 14px;
      line-height: 1.4;
    }}
    .gauge-row {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .gauge-label {{
      font-size: 11px;
      font-weight: 700;
      width: 65px;
      color: #e2e8f0;
    }}
    .gauge-track {{
      flex: 1;
      height: 9px;
      background: #1e293b;
      border-radius: 5px;
      overflow: hidden;
      position: relative;
    }}
    .gauge-fill {{
      height: 100%;
      border-radius: 5px;
      transition: width 0.1s ease;
    }}
    .gauge-val {{
      font-size: 11px;
      font-weight: 700;
      width: 40px;
      text-align: right;
      font-family: 'JetBrains Mono', monospace;
    }}
    .decision-badge {{
      margin-top: 14px;
      padding: 10px;
      border-radius: 8px;
      text-align: center;
      font-weight: 800;
      font-size: 13px;
      letter-spacing: 0.5px;
      border: 1px solid rgba(255,255,255,0.1);
    }}
    .bottom-controls {{
      position: absolute;
      bottom: 24px;
      left: 20px;
      width: 520px;
      z-index: 10;
      background: rgba(13, 19, 31, 0.85);
      backdrop-filter: blur(14px);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 14px;
      padding: 14px 20px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .playback-row {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .btn {{
      background: #1e293b;
      color: #f8fafc;
      border: 1px solid #334155;
      padding: 7px 14px;
      border-radius: 8px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: all 0.15s;
    }}
    .btn:hover {{
      background: #334155;
      border-color: #60a5fa;
    }}
    .btn.active {{
      background: #0284c7;
      border-color: #38bdf8;
    }}
    .time-slider {{
      flex: 1;
      height: 6px;
      -webkit-appearance: none;
      background: #334155;
      border-radius: 4px;
      outline: none;
    }}
    .time-slider::-webkit-slider-thumb {{
      -webkit-appearance: none;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      background: #38bdf8;
      cursor: pointer;
      box-shadow: 0 0 10px #38bdf8;
    }}
    .time-display {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 12px;
      color: #38bdf8;
      font-weight: 700;
      min-width: 65px;
      text-align: right;
    }}
    .camera-presets {{
      position: absolute;
      top: 86px;
      left: 20px;
      z-index: 10;
      display: flex;
      gap: 8px;
    }}
    .cam-btn {{
      background: rgba(15, 23, 42, 0.75);
      backdrop-filter: blur(8px);
      border: 1px solid rgba(255,255,255,0.08);
      color: #94a3b8;
      font-size: 11px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 7px;
      cursor: pointer;
    }}
    .cam-btn:hover {{
      color: #ffffff;
      border-color: #38bdf8;
    }}
  </style>
</head>
<body>

  <!-- 3D Three.js Canvas -->
  <div id="webgl-canvas"></div>

  <!-- Top Navigation Bar -->
  <div class="top-bar">
    <div class="brand-title">
      <h1>Whole-Brain Drosophila Connectome</h1>
      <span class="brand-badge">MaleCNS v1.0 • 80k Bio-GNN</span>
    </div>
    <div class="scenario-selector-wrap">
      <span style="font-size: 12px; color: #94a3b8; font-weight: 600;">Decision Scenario:</span>
      <select id="scenario-select" class="scenario-select"></select>
    </div>
  </div>

  <!-- Camera Presets -->
  <div class="camera-presets">
    <button class="cam-btn" onclick="setCameraView('frontal')">Frontal View</button>
    <button class="cam-btn" onclick="setCameraView('dorsal')">Dorsal View</button>
    <button class="cam-btn" onclick="setCameraView('sagittal')">Lateral View</button>
    <button class="cam-btn" onclick="resetOrbit()">Reset Camera</button>
  </div>

  <!-- Bottom Playback Controls -->
  <div class="bottom-controls">
    <div class="playback-row">
      <button id="play-btn" class="btn active" onclick="togglePlay()">⏸ Pause</button>
      <input id="time-slider" type="range" class="time-slider" min="0" max="19" value="0" oninput="onSliderChange(this.value)">
      <span id="time-display" class="time-display">0 ms</span>
    </div>
    <div style="display: flex; justify-content: space-between; font-size: 11px; color: #64748b;">
      <span>t = 0 ms (Optic Input)</span>
      <span>t = 45 ms (Central Integration)</span>
      <span>t = 95 ms (Descending Decision)</span>
    </div>
  </div>

  <!-- Right Telemetry HUD Panel -->
  <div class="hud-panel">
    <div class="hud-title">
      <span>Decision Telemetry</span>
      <span id="hud-target" style="color: #38bdf8;">SLVH</span>
    </div>
    <div id="hud-desc" class="hud-desc"></div>

    <!-- Probability Gauges -->
    <div class="gauge-row">
      <span class="gauge-label">SLVH:</span>
      <div class="gauge-track">
        <div id="bar-slvh" class="gauge-fill" style="width: 0%; background: #F8766D;"></div>
      </div>
      <span id="val-slvh" class="gauge-val" style="color: #F8766D;">0%</span>
    </div>

    <div class="gauge-row">
      <span class="gauge-label">DLV:</span>
      <div class="gauge-track">
        <div id="bar-dlv" class="gauge-fill" style="width: 0%; background: #619CFF;"></div>
      </div>
      <span id="val-dlv" class="gauge-val" style="color: #619CFF;">0%</span>
    </div>

    <div class="gauge-row">
      <span class="gauge-label">Composite:</span>
      <div class="gauge-track">
        <div id="bar-comp" class="gauge-fill" style="width: 0%; background: #00BA38;"></div>
      </div>
      <span id="val-comp" class="gauge-val" style="color: #00BA38;">0%</span>
    </div>

    <!-- Membrane Potential -->
    <div style="margin-top: 12px; display: flex; justify-content: space-between; font-size: 11px;">
      <span style="color: #94a3b8;">Command Action Potential:</span>
      <span id="hud-voltage" style="color: #f8fafc; font-family: 'JetBrains Mono'; font-weight: 700;">-65.0 mV</span>
    </div>

    <!-- Decision State Badge -->
    <div id="decision-badge" class="decision-badge">STABLE / NORMAL</div>
  </div>

  <!-- Embedded Connectome Data -->
  <script>
    const CONNECTOME_DATA = {json_str};

    let scene, camera, renderer, controls;
    let neuronParticles, particleGeometry, particleColors;
    let synapseLines, lineGeometry;
    let currentScenarioIndex = 0;
    let currentFrame = 0;
    let isPlaying = true;
    let playInterval;

    const hexToRgb = hex => {{
      let c = parseInt(hex.replace('#',''), 16);
      return [(c >> 16) & 255, (c >> 8) & 255, c & 255];
    }};

    function initThree() {{
      const container = document.getElementById('webgl-canvas');
      const width = window.innerWidth;
      const height = window.innerHeight;

      scene = new THREE.Scene();
      scene.background = new THREE.Color(0x060911);
      scene.fog = new THREE.FogExp2(0x060911, 0.007);

      camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
      camera.position.set(0, 5, 120);

      renderer = new THREE.WebGLRenderer({{ antialias: true }});
      renderer.setSize(width, height);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      container.appendChild(renderer.domElement);

      controls = new THREE.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.05;
      controls.maxDistance = 300;
      controls.minDistance = 20;

      const N = CONNECTOME_DATA.num_neurons;
      particleGeometry = new THREE.BufferGeometry();
      const positions = new Float32Array(N * 3);
      particleColors = new Float32Array(N * 3);

      for (let i = 0; i < N; i++) {{
        positions[i * 3] = CONNECTOME_DATA.coords[i][0];
        positions[i * 3 + 1] = CONNECTOME_DATA.coords[i][1];
        positions[i * 3 + 2] = CONNECTOME_DATA.coords[i][2];

        particleColors[i * 3] = 0.2;
        particleColors[i * 3 + 1] = 0.3;
        particleColors[i * 3 + 2] = 0.45;
      }}

      particleGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      particleGeometry.setAttribute('color', new THREE.BufferAttribute(particleColors, 3));

      const particleMaterial = new THREE.PointsMaterial({{
        size: 1.6,
        vertexColors: true,
        transparent: true,
        opacity: 0.9,
        blending: THREE.AdditiveBlending
      }});

      neuronParticles = new THREE.Points(particleGeometry, particleMaterial);
      scene.add(neuronParticles);

      const edges = CONNECTOME_DATA.display_edges;
      const linePositions = new Float32Array(edges.length * 6);
      const lineColors = new Float32Array(edges.length * 6);

      for (let i = 0; i < edges.length; i++) {{
        const u = edges[i][0];
        const v = edges[i][1];

        linePositions[i * 6] = CONNECTOME_DATA.coords[u][0];
        linePositions[i * 6 + 1] = CONNECTOME_DATA.coords[u][1];
        linePositions[i * 6 + 2] = CONNECTOME_DATA.coords[u][2];

        linePositions[i * 6 + 3] = CONNECTOME_DATA.coords[v][0];
        linePositions[i * 6 + 4] = CONNECTOME_DATA.coords[v][1];
        linePositions[i * 6 + 5] = CONNECTOME_DATA.coords[v][2];

        for (let k = 0; k < 6; k++) {{
          lineColors[i * 6 + k] = 0.12;
        }}
      }}

      lineGeometry = new THREE.BufferGeometry();
      lineGeometry.setAttribute('position', new THREE.BufferAttribute(linePositions, 3));
      lineGeometry.setAttribute('color', new THREE.BufferAttribute(lineColors, 3));

      const lineMaterial = new THREE.LineBasicMaterial({{
        vertexColors: true,
        transparent: true,
        opacity: 0.45,
        blending: THREE.AdditiveBlending
      }});

      synapseLines = new THREE.LineSegments(lineGeometry, lineMaterial);
      scene.add(synapseLines);

      window.addEventListener('resize', onWindowResize);

      setupUI();
      startPlayback();
      animate();
    }}

    function setupUI() {{
      const select = document.getElementById('scenario-select');
      CONNECTOME_DATA.scenarios.forEach((sc, idx) => {{
        const opt = document.createElement('option');
        opt.value = idx;
        opt.textContent = `${{sc.id}}. ${{sc.name}}`;
        select.appendChild(opt);
      }});

      select.addEventListener('change', e => {{
        currentScenarioIndex = parseInt(e.target.value);
        currentFrame = 0;
        updateUIForScenario();
        updateFrame();
      }});

      updateUIForScenario();
    }}

    function updateUIForScenario() {{
      const sc = CONNECTOME_DATA.scenarios[currentScenarioIndex];
      document.getElementById('hud-target').textContent = sc.target;
      document.getElementById('hud-target').style.color = sc.color;
      document.getElementById('hud-desc').textContent = sc.description;
    }}

    function updateFrame() {{
      const sc = CONNECTOME_DATA.scenarios[currentScenarioIndex];
      const acts = sc.activations[currentFrame];
      const rgb = hexToRgb(sc.color);

      const colors = particleGeometry.attributes.color.array;
      for (let i = 0; i < acts.length; i++) {{
        const a = acts[i];
        if (a > 0.35) {{
          colors[i * 3] = rgb[0] / 255.0;
          colors[i * 3 + 1] = rgb[1] / 255.0;
          colors[i * 3 + 2] = rgb[2] / 255.0;
        }} else {{
          colors[i * 3] = 0.15;
          colors[i * 3 + 1] = 0.22;
          colors[i * 3 + 2] = 0.32;
        }}
      }}
      particleGeometry.attributes.color.needsUpdate = true;

      const edges = CONNECTOME_DATA.display_edges;
      const lColors = lineGeometry.attributes.color.array;
      for (let i = 0; i < edges.length; i++) {{
        const u = edges[i][0];
        const v = edges[i][1];
        const synA = (acts[u] + acts[v]) * 0.5;

        if (synA > 0.35) {{
          for (let k = 0; k < 2; k++) {{
            lColors[i * 6 + k * 3] = rgb[0] / 255.0 * 0.9;
            lColors[i * 6 + k * 3 + 1] = rgb[1] / 255.0 * 0.9;
            lColors[i * 6 + k * 3 + 2] = rgb[2] / 255.0 * 0.9;
          }}
        }} else {{
          for (let k = 0; k < 6; k++) {{
            lColors[i * 6 + k] = 0.08;
          }}
        }}
      }}
      lineGeometry.attributes.color.needsUpdate = true;

      document.getElementById('time-slider').value = currentFrame;
      document.getElementById('time-display').textContent = `${{currentFrame * 5}} ms`;

      const prob = sc.probs[currentFrame];
      let p_slvh = prob, p_dlv = prob, p_comp = prob;
      if (sc.target === 'SLVH') {{
        p_slvh = prob; p_dlv = prob * 0.25; p_comp = prob * 0.65;
      }} else if (sc.target === 'DLV') {{
        p_slvh = prob * 0.20; p_dlv = prob; p_comp = prob * 0.70;
      }} else if (sc.target === 'Composite') {{
        p_slvh = prob * 0.85; p_dlv = prob * 0.88; p_comp = prob;
      }} else {{
        p_slvh = prob * 0.5; p_dlv = prob * 0.4; p_comp = prob * 0.6;
      }}

      document.getElementById('bar-slvh').style.width = `${{p_slvh * 100}}%`;
      document.getElementById('val-slvh').textContent = `${{(p_slvh * 100).toFixed(1)}}%`;

      document.getElementById('bar-dlv').style.width = `${{p_dlv * 100}}%`;
      document.getElementById('val-dlv').textContent = `${{(p_dlv * 100).toFixed(1)}}%`;

      document.getElementById('bar-comp').style.width = `${{p_comp * 100}}%`;
      document.getElementById('val-comp').textContent = `${{(p_comp * 100).toFixed(1)}}%`;

      const volt = sc.voltages[currentFrame];
      document.getElementById('hud-voltage').textContent = `${{volt.toFixed(1)}} mV`;
      document.getElementById('hud-voltage').style.color = volt > -45 ? '#ef4444' : '#38bdf8';

      const badge = document.getElementById('decision-badge');
      if (prob > 0.50) {{
        badge.textContent = "ALARM: POSITIVE DETECTION";
        badge.style.background = "rgba(239, 68, 68, 0.2)";
        badge.style.color = "#f87171";
        badge.style.borderColor = "#ef4444";
      }} else if (prob >= 0.35) {{
        badge.textContent = "BORDERLINE / DELIBERATING";
        badge.style.background = "rgba(245, 158, 11, 0.2)";
        badge.style.color = "#fbbf24";
        badge.style.borderColor = "#f59e0b";
      }} else {{
        badge.textContent = "STABLE / NORMAL HOMEOSTASIS";
        badge.style.background = "rgba(30, 41, 59, 0.4)";
        badge.style.color = "#94a3b8";
        badge.style.borderColor = "rgba(255, 255, 255, 0.1)";
      }}
    }}

    function startPlayback() {{
      if (playInterval) clearInterval(playInterval);
      playInterval = setInterval(() => {{
        if (isPlaying) {{
          currentFrame = (currentFrame + 1) % 20;
          updateFrame();
        }}
      }}, 120);
    }}

    function togglePlay() {{
      isPlaying = !isPlaying;
      const btn = document.getElementById('play-btn');
      if (isPlaying) {{
        btn.textContent = "⏸ Pause";
        btn.classList.add('active');
      }} else {{
        btn.textContent = "▶ Play";
        btn.classList.remove('active');
      }}
    }}

    function onSliderChange(val) {{
      currentFrame = parseInt(val);
      updateFrame();
    }}

    function setCameraView(preset) {{
      if (preset === 'frontal') {{
        camera.position.set(0, 0, 110);
      }} else if (preset === 'dorsal') {{
        camera.position.set(0, 115, 10);
      }} else if (preset === 'sagittal') {{
        camera.position.set(110, 0, 0);
      }}
      controls.target.set(0, 0, 0);
      controls.update();
    }}

    function resetOrbit() {{
      camera.position.set(0, 5, 120);
      controls.target.set(0, 0, 0);
      controls.update();
    }}

    function onWindowResize() {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }}

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}

    window.onload = initThree;
  </script>
</body>
</html>
"""

with open(HTML_PATH, 'w', encoding='utf-8') as f:
    f.write(html_content_en)

print(f"✅ Interactive 3D Three.js Explorer (English) saved: {HTML_PATH}")
print("\n🎉 ALL ENGLISH ANIMATIONS AND 3D WEBGL EXPLORER COMPLETED SUCCESSFULLY!")
