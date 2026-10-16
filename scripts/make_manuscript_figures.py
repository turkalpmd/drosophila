#!/usr/bin/env python3
"""
Figures 1 to 3 of the Nature Communications manuscript (Fig. 4 is scripts/make_decision_figure.py --bare). Every plotted value is read from
reports/analysis/*.json; nothing is typed.

    python3 scripts/make_manuscript_figures.py            # all three
    python3 scripts/make_manuscript_figures.py --only 2

  ms_fig1_design    what was built: the narrative against the computation, the graph, the null ladder
  ms_fig2_matched   matched, replicated training: arms and contrasts against the equivalence margin
  ms_fig3_wiring    does the wiring matter: adjacency swap, reservoir against 99 draws, learning curve
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
import figstyle as fs                                                       # noqa: E402
from figstyle import OKABE_ITO as OI                                        # noqa: E402

AN = ROOT / 'reports' / 'analysis'
ARCH = ROOT / 'archive' / 'v1_reports' / 'figures'
T = ['slvh', 'dlv', 'composite_slvh_dlv']
ARM = {'N': ('No graph', OI['sky'], 'o'), 'F': ('Fly connectome', OI['orange'], 's'),
       'C': ('Compartment-preserving', OI['green'], 'D'), 'D': ('Degree-preserving', OI['black'], '^')}
FAM = {'comp': ('Compartment-\npreserving', OI['green']), 'degpres': ('Degree-\npreserving', OI['black']), 'er': ('Erdős–\nRényi', OI['purple'])}
J = lambda name: json.load(open(AN / name))


def matched():
    return next(v for k, v in J('revision_stats.json').items() if k.startswith('MATCHED'))


# ------------------------------------------------------------------------------------------------ Fig. 1
def _box(ax, x, y, w, h, text, fc='white', ec='0.35', lw=0.7, fsz=5.6, bold=False, tc='0.1'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.8', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fsz, fontweight='bold' if bold else 'normal', color=tc, linespacing=1.15)


def _arrow(ax, x0, x1, y, color='0.35'):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>', mutation_scale=5, lw=0.7, color=color, shrinkA=0, shrinkB=0))


def figure1():
    gc = J('graph_composition.json'); st = matched(); mm = J('manuscript_metrics.json')
    fig = plt.figure(figsize=(fs.DOUBLE, 4.75))
    gs = gridspec.GridSpec(2, 3, height_ratios=[0.8, 1.25], width_ratios=[1.25, 0.9, 1.25], hspace=0.3, wspace=0.5,
                           left=0.03, right=0.985, top=0.955, bottom=0.15)

    # a, two lanes
    ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis('off')
    ax.text(0, 32.3, 'The narrative', fontsize=7, fontweight='bold', color=OI['vermillion'], va='center')
    top = ['Chest\nradiograph', 'Fly optic lobe', 'Central brain', 'Descending\nneurons', 'Diagnosis']
    w, h, gap = 13.5, 6.4, 8.1
    for i, t_ in enumerate(top):
        x = i * (w + gap)
        _box(ax, x, 22.6, w, h, t_, fc='#FDEBDD', ec=OI['vermillion'], fsz=6.2)
        if i < len(top) - 1: _arrow(ax, x + w + 0.6, x + w + gap - 0.6, 22.6 + h / 2, OI['vermillion'])
    ax.text(0, 18.4, 'The computation', fontsize=7, fontweight='bold', color=OI['blue'], va='center')
    n_in = gc['input_neurons']['n']; ro = gc['graph']['readout_neurons']
    optic = next(r for r in gc['super_classes'] if r['super_class'] == 'optic_lobe_intrinsic')
    comp = ['Radiograph\n224 × 224 px', 'DenseNet-121\n(ImageNet\ninitialised)', '7 × 7 feature\nmap: 49 vectors', 'Interpolated to\n32 × 32 =\n1,024 tokens',
            f"Written onto {n_in:,}\nof {optic['in_graph']:,} sampled\noptic-lobe neurons,\nin arbitrary order", 'Four rounds of\nmean aggregation\nover the graph\n(fly or rewired)',
            f'Mean state of\n{ro:,} readout\nneurons, with\nage and sex', 'IVSd, LVPWd,\nLVIDd →\nP(SLVH), P(DLV)']
    w2, h2 = 10.9, 10.2; gap2 = (100 - 8 * w2) / 7
    for i, t_ in enumerate(comp):
        x = i * (w2 + gap2); graph_part = i in (4, 5, 6)
        _box(ax, x, 5.6, w2, h2, t_, fc='#FFF4DC' if graph_part else '#E4F1FB', ec=OI['orange'] if graph_part else OI['blue'], fsz=5.3)
        if i < len(comp) - 1: _arrow(ax, x + w2 + 0.3, x + w2 + gap2 - 0.3, 5.6 + h2 / 2, '0.3')
    arm = {k: v['pooled'][2] for k, v in st['arms'].items()}
    x_cnn = 1 * (w2 + gap2); x_g = 4 * (w2 + gap2)
    ax.plot([x_cnn, x_cnn + 2 * w2 + gap2], [3.9, 3.9], color=OI['blue'], lw=0.8)
    ax.text(x_cnn + w2 + gap2 / 2, 2.0, f"without the graph: AUROC {arm['N']:.3f}", ha='center', fontsize=5.6, color=OI['blue'])
    ax.plot([x_g, x_g + 3 * w2 + 2 * gap2], [3.9, 3.9], color=OI['orange'], lw=0.8)
    ax.text(x_g + 1.5 * w2 + gap2, 2.0, f"fly {arm['F']:.3f}; compartment-preserving {arm['C']:.3f}; degree-preserving {arm['D']:.3f}",
            ha='center', fontsize=5.6, color='#B26F00')
    fs.panel(ax, 'a', dx=-0.012, dy=1.12)

    # b, what the graph holds
    ax = fig.add_subplot(gs[1, 0])
    name = {'optic_lobe_intrinsic': 'Optic lobe intrinsic', 'central_brain_intrinsic': 'Central brain intrinsic', 'sensory': 'Sensory',
            'ventral_nerve_cord_intrinsic': 'Nerve cord intrinsic', 'visual_projection': 'Visual projection', 'ascending': 'Ascending',
            'descending': 'Descending', 'motor': 'Motor', 'visceral_circulatory': 'Visceral'}
    rows = [r for r in gc['super_classes'] if r['super_class'] in name]
    yy = np.arange(len(rows))[::-1]
    ax.barh(yy, [r['in_release'] for r in rows], color='0.86', height=0.72, label='In the BANC release')
    ax.barh(yy, [r['in_graph'] for r in rows], color='0.45', height=0.72, label='In the graph')
    for y_, r in zip(yy, rows):
        lab = f"{r['in_graph']:,} of {r['in_release']:,} ({100 * r['fraction']:.0f}%)" if r['fraction'] < 0.99 else f"{r['in_graph']:,}"
        ax.text(max(r['in_release'], 1) + 1200, y_, lab, va='center', fontsize=5.4, color='0.2')
    ax.set_yticks(yy); ax.set_yticklabels([name[r['super_class']] for r in rows], fontsize=5.8)
    for lab_, r in zip(ax.get_yticklabels(), rows):
        if r['super_class'] == 'optic_lobe_intrinsic': lab_.set_color('#B26F00'); lab_.set_fontweight('bold')
        if r['super_class'] in ('descending', 'motor', 'visceral_circulatory'): lab_.set_color(OI['blue']); lab_.set_fontweight('bold')
    ax.set_xlim(0, 118000); ax.set_xticks([0, 25000, 50000, 75000]); ax.set_xticklabels(['0', '25,000', '50,000', '75,000'])
    ax.set_xlabel('Neurons'); ax.legend(loc='lower right', fontsize=5.4, handlelength=0.9, bbox_to_anchor=(1.0, 0.02))
    ax.text(0.99, 0.37, f'image tokens enter ({n_in:,} neurons)', transform=ax.transAxes, ha='right', fontsize=5.4, color='#B26F00', fontweight='bold')
    ax.text(0.99, 0.29, f'readout ({ro:,} neurons)', transform=ax.transAxes, ha='right', fontsize=5.4, color=OI['blue'], fontweight='bold')
    ax.set_title(f"The graph: {gc['graph']['nodes']:,} of {gc['release']['annotated_neurons']:,} neurons", fontsize=7)
    fs.panel(ax, 'b', dx=-0.52, dy=1.1)

    # c, hop profile
    ax = fig.add_subplot(gs[1, 1]); hp = gc['hop_profiles']
    mean_of = lambda pre: np.mean([v['readout_fraction_by_hop'] for k, v in hp.items() if re.fullmatch(pre + r'_\d', k)], 0)
    curves = [('Fly connectome', np.array(hp['banc80k']['readout_fraction_by_hop']), OI['orange'], '-', 's'),
              ('Compartment-preserving', mean_of('comp'), OI['green'], '--', 'D'),
              ('Degree-preserving', mean_of('degpres'), OI['black'], ':', '^'), ('Erdős–Rényi', mean_of('er'), OI['purple'], '-.', 'v')]
    for lab, v, col, ls, mk in curves:
        ax.plot(range(len(v)), 100 * v, ls, color=col, marker=mk, ms=2.8, lw=1.1, label=lab)
    ax.set_xlabel('Connections from the input neurons'); ax.set_ylabel('Readout neurons reached (%)'); ax.set_xticks(range(5)); ax.set_ylim(-3, 105)
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.27), ncol=2, fontsize=5.3, handlelength=1.8, labelspacing=0.3, columnspacing=0.9)
    ax.set_title('Distance from input to readout', fontsize=7); fs.panel(ax, 'c', dx=-0.3, dy=1.1)

    # d, what each graph preserves
    ax = fig.add_subplot(gs[1, 2]); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    cols = ['Connection count', 'Neuron degrees', 'Class-to-class plan', 'Distance to readout', 'Specific partners']
    rws = [('Erdős–Rényi', OI['purple'], [1, 0, 0, 0, 0]), ('Degree-preserving', OI['black'], [1, 1, 0, 0, 0]),
           ('Compartment-preserving', OI['green'], [1, 1, 1, 1, 0]), ('Fly connectome', OI['orange'], [1, 1, 1, 1, 1])]
    x0, dx, y0, dy = 3.75, 1.28, 5.35, 1.3
    for j, c_ in enumerate(cols):
        ax.text(x0 + j * dx + 0.2, 6.35, c_, ha='left', va='bottom', fontsize=5.4, rotation=52, rotation_mode='anchor')
    for i, (lab, col, keep) in enumerate(rws):
        y_ = y0 - i * dy
        ax.text(3.45, y_, lab, ha='right', va='center', fontsize=5.8, color=col if col != OI['black'] else '0.1', fontweight='bold')
        for j, k in enumerate(keep):
            ax.plot(x0 + j * dx + 0.3, y_, 'o', ms=5.2, mfc=col if k else 'white', mec=col, mew=0.8)
    ax.plot([0.1, 9.9], [y0 - 2.5 * dy] * 2, color='0.8', lw=0.5)
    ax.text(0.1, 0.2, 'filled, kept as in the connectome; open, randomised', fontsize=5.3, color='0.3')
    ax.set_title('What each graph keeps', fontsize=7, y=1.0); fs.panel(ax, 'd', dx=-0.04, dy=1.1)
    return fig


# ------------------------------------------------------------------------------------------------ Fig. 2
def figure2():
    st = matched(); ss = J('seed_sensitivity.json'); mm = J('manuscript_metrics.json'); margin = ss['margin']
    arms_all = [('N', 'No graph, planned budget', OI['sky'], 'o', True), ('Nb', 'No graph, budget of the graph arms', OI['sky'], 'o', False),
                ('F', 'Fly connectome', OI['orange'], 's', True), ('C', 'Compartment-preserving', OI['green'], 'D', True), ('D', 'Degree-preserving', OI['black'], '^', True)]
    arms_all = [a for a in arms_all if a[0] in mm['arms']]
    fig = plt.figure(figsize=(fs.DOUBLE, 5.35))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.12], wspace=0.34, hspace=0.62, left=0.07, right=0.985, top=0.945, bottom=0.115)

    # a, arms
    ax = fig.add_subplot(gs[0, 0]); n_a = len(arms_all)
    for j, (k, lab, col, mk, filled) in enumerate(arms_all):
        n = mm['arms'][k]['n_runs']
        for i, t in enumerate(T):
            x = i + (j - (n_a - 1) / 2) * 0.165; m = mm['arms'][k]['tasks'][t]
            ax.plot([x, x], [m['auroc_patient_lo'], m['auroc_patient_hi']], color=col, lw=1.0, zorder=2)
            ax.plot(x, m['auroc_patient'], mk, color=col, mfc=col if filled else 'white', mew=0.9, ms=3.6, zorder=3, label=f'{lab} (n = {n})' if i == 0 else None)
            single = ss['arms'][k]['single_run_auroc'][t]
            ax.plot(np.full(len(single), x + 0.058), single, '_', color=col, ms=4.0, mew=0.9, zorder=3)
    ax.plot([], [], '_', color='0.3', ms=4.2, mew=0.9, label='single runs')
    ax.set_xticks(range(3)); ax.set_xticklabels([fs.TASK_LABEL[t] for t in T]); ax.set_ylabel('Patient-level AUROC')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, handlelength=0.8, columnspacing=0.9, fontsize=5.5, labelspacing=0.3)
    ax.set_title('Arms of the matched comparison', fontsize=7.2); fs.panel(ax, 'a', dx=-0.16, dy=1.12)

    # b, positive control: the connectome with fewer and fewer routes from input to readout
    sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[3.2, 1.0], hspace=0.12)
    top, bot = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    levels = [('X0', '0'), ('T03', '3'), ('T10', '10'), ('T30', '30'), ('F', '100')]
    have = [(k, l) for k, l in levels if k in ss['arms']]
    if len(have) > 1:
        for ax in (top, bot):
            for x, (k, l) in enumerate(levels):
                if k not in ss['arms']: continue
                v = ss['arms'][k]['single_run_auroc'][T[2]]; col = OI['orange'] if k == 'F' else OI['vermillion']
                ax.plot(np.full(len(v), x) + np.linspace(-0.08, 0.08, len(v)) if len(v) > 1 else [x], v, 'o', color=col, ms=3.0, alpha=0.9, zorder=3)
                ax.plot([x - 0.24, x + 0.24], [np.mean(v)] * 2, color=col, lw=1.2, zorder=4)
            ref = ss['arms'].get('Nb', ss['arms']['N']); m_ref = float(np.mean(ref['single_run_auroc'][T[2]]))
            ax.axhline(m_ref, color=OI['sky'], lw=0.9, ls=(0, (3, 2)), zorder=1)
            fly_mean = float(np.mean(ss['arms']['F']['single_run_auroc'][T[2]])); ax.axhspan(fly_mean - margin, fly_mean + margin, color='0.92', lw=0, zorder=0)
            ax.set_xlim(-0.6, len(levels) - 0.4)
        # the axis is broken at the widest gap between observed values, if there is one; limits follow the data
        vals = sorted(x for k, _ in have for x in ss['arms'][k]['single_run_auroc'][T[2]]); gaps = np.diff(vals); g = int(np.argmax(gaps)) if len(gaps) else 0
        hi_lo = min(vals[g + 1] if len(gaps) and gaps[g] > 0.04 else vals[0], m_ref, fly_mean - margin); hi_hi = max(vals[-1], m_ref, fly_mean + margin)
        top.set_ylim(hi_lo - 0.006, hi_hi + 0.006); top.yaxis.set_major_locator(plt.MaxNLocator(5)); top.set_ylabel('Composite AUROC')
        top.text(-0.52, m_ref + 0.0012, 'no graph, same budget', fontsize=5.2, color='#2f7fb0', va='bottom')
        if len(gaps) and gaps[g] > 0.04:
            bot.set_ylim(vals[0] - 0.025, vals[g] + 0.025); bot.yaxis.set_major_locator(plt.MaxNLocator(2)); top.spines['bottom'].set_visible(False); top.tick_params(bottom=False, labelbottom=False)
            d = 0.012
            for ax, yy in ((top, 0), (bot, 1)):
                ax.plot((-d, +d), (yy - d * (3.2 if ax is bot else 1), yy + d * (3.2 if ax is bot else 1)), transform=ax.transAxes, color='0.2', lw=0.6, clip_on=False)
            top.yaxis.set_label_coords(-0.2, 0.32); xax = bot
        else:
            bot.axis('off'); xax = top
        xax.set_xticks(range(len(levels))); xax.set_xticklabels([l for _, l in levels]); xax.set_xlabel('Connections of the connectome kept (%)')
    else:
        bot.axis('off'); top.text(0.5, 0.5, 'positive controls\npending', ha='center', va='center', transform=top.transAxes, fontsize=7, color='0.4'); top.set_xticks([]); top.set_yticks([])
    top.set_title('Known handicap: routes removed', fontsize=7.2); fs.panel(top, 'b', dx=-0.3, dy=1.16)

    # c, contrasts
    ax = fig.add_subplot(gs[1, :])
    names = {'N': 'no graph (planned budget)', 'Nb': 'no graph (matched budget)', 'F': 'fly', 'C': 'compartment-preserving', 'D': 'degree-preserving'}
    cap = lambda s_: s_[0].upper() + s_[1:]
    rows = [(r['A'], r['B'], r) for r in st['primary']] + [(a_, 'Nb', None) for a_ in ('F', 'C', 'D') if any(c['A'] == a_ and c['B'] == 'Nb' for c in ss['contrasts'])]
    ax.axvspan(-margin, margin, color='0.92', lw=0, zorder=0); ax.axvline(0, color='0.35', lw=0.6, zorder=1)
    for i, (A, B, r) in enumerate(rows):
        y = len(rows) - 1 - i
        s_ = next(c for c in ss['contrasts'] if c['A'] == A and c['B'] == B and c['task'] == T[2]); si = s_['seed_inclusive']
        if r is not None:
            ax.plot([r['lo'], r['hi']], [y + 0.17] * 2, color='0.1', lw=1.4, zorder=3); ax.plot(r['delta'], y + 0.17, 'o', color='0.1', ms=3.6, zorder=4)
            ax.text(1.012, y + 0.17, {'inconclusive': 'undetermined'}.get(r['verdict'], r['verdict']), transform=ax.get_yaxis_transform(), fontsize=5.6, va='center', color='0.1')
        yb = y - 0.17 if r is not None else y
        ax.plot([si['lo'], si['hi']], [yb] * 2, color=OI['blue'], lw=1.0, zorder=3); ax.plot(s_['delta'], yb, 'D', color=OI['blue'], ms=3.0, zorder=4)
        ax.text(1.012, yb, si['verdict'], transform=ax.get_yaxis_transform(), fontsize=5.6, va='center', color=OI['blue'])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{cap(names[A])} − {names[B]}" for A, B, _ in rows][::-1], fontsize=6)
    lim = max(0.021, max(abs(x) for c in ss['contrasts'] if c['task'] == T[2] and (c['A'], c['B']) in [(A, B) for A, B, _ in rows] for x in (c['seed_inclusive']['lo'], c['seed_inclusive']['hi'])) + 0.002)
    ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xlim(-lim, lim); ax.set_xlabel('Difference in composite AUROC (patient level)')
    ax.plot([], [], 'o-', color='0.1', ms=3.6, lw=1.4, label='prespecified: replicate-averaged predictions, patients resampled')
    ax.plot([], [], 'D-', color=OI['blue'], ms=3.0, lw=1.0, label='run-inclusive: mean of single runs, patients and training runs')
    ax.legend(loc='upper center', bbox_to_anchor=(0.36, -0.2), ncol=2, fontsize=5.5, handlelength=1.6, columnspacing=1.2)
    ax.text(0, 1.012, f'margin ±{margin:.3f}', transform=ax.get_xaxis_transform(), ha='center', fontsize=5.6, color='0.35')
    ax.set_title('Contrasts on the primary endpoint', fontsize=7.2, pad=9); fs.panel(ax, 'c', dx=-0.36, dy=1.14)
    fig.subplots_adjust(left=0.07)
    bb = ax.get_position(); ax.set_position([0.33, bb.y0, 0.50, bb.height])
    return fig


# ------------------------------------------------------------------------------------------------ Fig. 3
def figure3():
    rv = J('reservoir_revision.json'); rr = rv['rows']; first = J('reservoir_retinotopic_input.json')
    lm_file = AN / 'lesion_matched.json'; lm = json.load(open(lm_file)) if lm_file.exists() else None
    lc_file = AN / 'reservoir_learning_curve.json'; lc = json.load(open(lc_file)) if lc_file.exists() else None
    lc = lc if isinstance(lc, dict) else None
    fig = plt.figure(figsize=(fs.DOUBLE, 2.95))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.3, 1.25, 1.1], wspace=0.46, left=0.065, right=0.99, top=0.88, bottom=0.32)

    # a, adjacency substitution in the matched connectome models
    ax = fig.add_subplot(gs[0, 0])
    conds = [('trained wiring', 'trained wiring'), ('uniform weights', 'weights equal'), ('shuffled weights', 'weights shuffled'), ('compartment-preserving', 'compartment-preserving'),
             ('degree-preserving', 'degree-preserving'), ('Erdos-Renyi', 'Erdős–Rényi'), ('no propagation', 'no propagation')]
    if lm:
        per = np.array([[np.mean(lm['runs'][r][k]) for k, _ in conds] for r in lm['runs']]); vals = per.mean(0)
        ax.bar(range(len(conds)), vals - 0.5, bottom=0.5, color=[OI['orange']] + ['0.66'] * (len(conds) - 1), width=0.68, zorder=2)
        for i in range(len(conds)):
            ax.plot(np.full(len(per), i) + np.linspace(-0.13, 0.13, len(per)), per[:, i], 'o', ms=2.2, mfc='white', mec='0.15', mew=0.6, zorder=3)
            ax.text(i, per[:, i].max() + 0.008, f'{vals[i]:.3f}', ha='center', fontsize=4.6)
        ax.set_title(f'Graph replaced at inference ({len(per)} models)', fontsize=7.0)
    ax.axhline(0.5, color='0.4', lw=0.6); ax.set_ylim(0.5, 0.88)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([l for _, l in conds], fontsize=5.3, rotation=40, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Mean AUROC (patient level)'); fs.panel(ax, 'a', dx=-0.3, dy=1.13)

    # b, reservoir at the fixed setting
    ax = fig.add_subplot(gs[0, 1]); rg = np.random.default_rng(3); get = lambda n: [r['comp'] for r in rr if r['graph'] == n][0]
    xs = [0, 1.6, 3.2]
    for x, (k, (lab, col)) in zip(xs, FAM.items()):
        v = np.array([r['comp'] for r in rr if re.fullmatch(k + r'_\d+', r['graph'])])
        ax.scatter(x + rg.uniform(-0.26, 0.26, len(v)), v, s=3.5, color='0.62', lw=0, zorder=2, rasterized=True)
        ax.plot([x - 0.36, x + 0.36], [v.mean()] * 2, color='0.1', lw=1.1, zorder=3)
    bio = get('bio'); ax.plot([-0.55, 3.75], [bio, bio], color=OI['orange'], lw=1.3, zorder=4)
    ax.text(3.73, bio - 0.0009, 'fly connectome', color='#B26F00', fontsize=5.6, va='top', ha='right')
    for name, lab_ in (('pixels_linear', 'pixels, linear'), ('random_tanh', 'random features')):
        v = next(r['comp'] for r in first if r['graph'] == name)
        ax.plot([-0.55, 3.75], [v, v], color='0.45', lw=0.7, ls=(0, (1, 2)), zorder=1); ax.text(-0.52, v + 0.0005, lab_, fontsize=4.8, color='0.3', va='bottom', bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.4), zorder=3)
    ax.axvline(3.95, color='0.75', lw=0.5)
    for x, n_ in ((4.45, 'control_local_rf'), (5.6, 'control_scattered_rf')):
        ax.plot(x, get(n_), 's', mfc='white', mec=OI['blue'], mew=1.0, ms=4.2, zorder=4)
    ax.set_xlim(-0.65, 6.25); ax.set_xticks(xs + [4.45, 5.6]); ax.set_xticklabels([FAM[k][0] for k in FAM] + ['local', 'scattered'], fontsize=4.8)
    ax.text(5.05, -0.2, 'synthetic\nreceptive fields', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=5.4, color=OI['blue'])
    ax.text(1.6, -0.2, '99 rewired graphs per family', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=5.4, color='0.35')
    ax.set_ylabel('Composite AUROC (patient level)'); ax.set_title('Reservoir: the wiring is the weights', fontsize=7.0); fs.panel(ax, 'b', dx=-0.24, dy=1.13)

    # c, the same reservoir with scarce labels
    ax = fig.add_subplot(gs[0, 2])
    if lc:
        S = [s for s in lc['summary'] if s['endpoint'] == 'comp']; fr = lc['fractions']; n_pat = [lc['train_patients'][str(f)] for f in fr]; rows_ = lc['rows']
        for k, (lab, col) in FAM.items():
            band = np.array([np.percentile([r['comp'] for r in rows_ if re.fullmatch(k + r'_\d+', r['graph']) and r['fraction'] == f], [2.5, 50, 97.5]) for f in fr])
            if k == 'comp': ax.fill_between(n_pat, band[:, 0], band[:, 2], color=col, alpha=0.22, lw=0, label='Compartment-preserving, central 95%')
            ax.plot(n_pat, band[:, 1], {'comp': '--', 'degpres': ':', 'er': '-.'}[k], color=col, lw=1.0, label=lab.replace('\n', '') + ', median')
        bio_ = [next(s['bio'] for s in S if s['fraction'] == f and s['family'] == 'comp') for f in fr]
        ax.plot(n_pat, bio_, '-s', color=OI['orange'], ms=3.0, lw=1.3, label='Fly connectome', zorder=5)
        ax.set_xscale('log'); ax.set_xticks(n_pat); ax.set_xticklabels([f'{n:,}' for n in n_pat], fontsize=5.4); ax.minorticks_off()
        ax.set_xlabel('Training patients for the readout'); ax.legend(loc='upper left', fontsize=4.7, handlelength=1.7, labelspacing=0.25, borderaxespad=0.1)
    else:
        ax.text(0.5, 0.5, 'learning curve\npending', ha='center', va='center', transform=ax.transAxes, fontsize=7, color='0.4')
    ax.set_ylabel('Composite AUROC (patient level)'); ax.set_title('Reservoir: scarce labels', fontsize=7.0); fs.panel(ax, 'c', dx=-0.25, dy=1.13)
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', type=int, default=None); a = ap.parse_args()
    fs.apply()
    for k, (fn, name) in {1: (figure1, 'ms_fig1_design'), 2: (figure2, 'ms_fig2_matched'), 3: (figure3, 'ms_fig3_wiring')}.items():
        if a.only in (None, k):
            fs.save(fn(), name)
    print(f'Written to {fs.PUBLICATION}')


if __name__ == '__main__':
    main()
