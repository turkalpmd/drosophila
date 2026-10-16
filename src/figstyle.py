"""
Shared publication style for every figure in this project.

Three things the previous R figure set got wrong and this fixes:

1. Colour. The old palette used ggplot's default red / blue / green for
   SLVH / DLV / composite. Under deuteranopia the red and the green collapse to a
   perceptual distance of 0.164 -- below the ~0.20 discriminability floor -- and
   those are precisely the two curves a reader needs to compare. The Okabe-Ito
   palette used here keeps every pair at >= 0.49.
2. Size. The old PNGs were 2550 x 2100 px, i.e. 8.5 x 7 inches at 300 dpi, far
   wider than a double column (7.2 in). Text set for that canvas is unreadable
   once the figure is scaled into a manuscript.
3. Uncertainty. The old curves carried no confidence bands, although the
   measured standard error on this test set is 0.015-0.018.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito, the palette that survives all three common colour-vision deficiencies
OKABE_ITO = {'orange': '#E69F00', 'sky': '#56B4E9', 'green': '#009E73',
             'yellow': '#F0E442', 'blue': '#0072B2', 'vermillion': '#D55E00',
             'purple': '#CC79A7', 'black': '#000000'}

TASK_COLOR = {'slvh': OKABE_ITO['vermillion'],
              'dlv': OKABE_ITO['blue'],
              'composite_slvh_dlv': OKABE_ITO['green']}
TASK_LABEL = {'slvh': 'SLVH', 'dlv': 'DLV', 'composite_slvh_dlv': 'Composite'}
# redundant encoding, so the figure survives greyscale printing too
TASK_LS = {'slvh': '-', 'dlv': '--', 'composite_slvh_dlv': '-.'}

MODEL_COLOR = {'v2_banc_full': OKABE_ITO['purple'],
               'v2_dn121_banc': OKABE_ITO['orange'],
               'v2_dn121_nograph': OKABE_ITO['sky'],
               'v2_dn121_random': OKABE_ITO['black'],
               'v2_abl_cnn4': '#999999',
               'old_80k': '#666666'}

# column widths in inches
SINGLE, ONE_HALF, DOUBLE = 3.5, 5.0, 7.2

ROOT = Path(__file__).resolve().parent.parent
# FIGSTYLE_OUT sends every figure and sidecar to another folder, and FIGSTYLE_PANELS=upper draws the panel letters
# in upper case (Cell Press); both are used only by manuscript/patterns/build_patterns.py
PUBLICATION = Path(os.environ['FIGSTYLE_OUT']) if os.environ.get('FIGSTYLE_OUT') else ROOT / 'reports' / 'figures' / 'publication'


def letter(x):
    return x.upper() if os.environ.get('FIGSTYLE_PANELS') == 'upper' else x


def apply(scale: float = 1.0) -> None:
    mpl.rcParams.update({
        'figure.dpi': 150, 'savefig.dpi': 400,
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 7 * scale, 'axes.labelsize': 7.5 * scale,
        'axes.titlesize': 8 * scale, 'xtick.labelsize': 6.5 * scale,
        'ytick.labelsize': 6.5 * scale, 'legend.fontsize': 6.5 * scale,
        'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'lines.linewidth': 1.2, 'legend.frameon': False,
        'axes.grid': False, 'grid.linewidth': 0.4, 'grid.alpha': 0.3,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'pdf.fonttype': 42, 'ps.fonttype': 42,      # embed as TrueType, editable
    })


def panel(ax, lab, dx=-0.22, dy=1.06):
    ax.text(dx, dy, letter(lab), transform=ax.transAxes, fontsize=9,
            fontweight='bold', va='top', ha='left')


def save(fig, name, out_dir=None, formats=('pdf', 'png')):
    out = PUBLICATION if out_dir is None else Path(out_dir)
    out = out if out.is_absolute() else ROOT / out      # never depend on the working directory
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in formats:
        p = out / f'{name}.{f}'
        fig.savefig(p, format=f, dpi=400 if f == 'png' else None)
        paths.append(p)
    w, h = fig.get_size_inches()
    print(f'  {name}: {w*25.4:.0f} x {h*25.4:.0f} mm -> ' + ', '.join(p.name for p in paths))
    return paths
