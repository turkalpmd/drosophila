"""
Positive-control graphs for the end-to-end assay: wirings with a KNOWN handicap, to show whether matched
training can detect a difference in wiring at all (requested in the peer review of 3 October 2026).

  ctrl_cut         the connectome with every outgoing connection of the 1,024 input neurons removed: the image
                   cannot reach the readout, so only age and sex can drive the prediction
  ctrl_thin<p>_k   the connectome with a random p% of its connections kept (draw k): the same neurons, input and
                   readout, progressively fewer routes from the image to the readout

Same dictionary format as the null graphs; written next to them so that `train_v2.py --graph ctrl_...` finds them.

    python3 scripts/make_control_graphs.py            # writes the graphs, prints input-to-readout reach
"""
import sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / 'src'))
from paths import CONNECTOME
from graph_utils import select_input_nodes, reachability_profile, prune_to_active_subgraph

THIN = [30, 10, 3]         # per cent of connections kept
DRAWS = 2


def main():
    fly = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
    src, dst = fly['edge_index'].numpy(); w = fly['edge_weight'].numpy(); E = len(src)
    inp = select_input_nodes(fly, 1024, 'idx_visual', verbose=False)
    out = CONNECTOME / 'nulls'; out.mkdir(exist_ok=True)

    def save(name, keep, kind):
        g = dict(fly)
        g['edge_index'] = torch.tensor(np.stack([src[keep], dst[keep]]), dtype=torch.long)
        g['edge_weight'] = torch.tensor(w[keep], dtype=torch.float)
        g['topology_type'] = kind
        torch.save(g, out / f'{name}.pt')
        reach = [r['readout_frac'] for r in reachability_profile(g, inp, 4)]
        pr, _ = prune_to_active_subgraph(g, inp, 4, resting_state=False, verbose=False)
        print(f"  {name:<14} {int(keep.sum()):>9,} connections | readout reached within 1-4: "
              + ' '.join(f'{100 * x:5.1f}%' for x in reach[1:]) + f" | trained on {pr['total_nodes']:,} neurons, {pr['edge_index'].size(1):,} connections")

    print(f"connectome: {E:,} connections")
    save('ctrl_cut', ~np.isin(src, inp), 'control: input neurons disconnected')
    for p in THIN:
        for k in range(DRAWS):
            rng = np.random.default_rng(7000 + 100 * p + k)
            save(f'ctrl_thin{p:02d}_{k}', rng.random(E) < p / 100, f'control: {p}% of connections kept')


if __name__ == '__main__':
    main()
