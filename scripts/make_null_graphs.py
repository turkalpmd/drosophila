"""
Null-model graphs for the replicated topology test. Three families, several
draws each, all with exactly the biological graph's node count, edge count,
node-role assignments (input / readout / visceral) and weight multiset:

  er        Erdos-Renyi: every edge endpoint uniform at random. Destroys degree
            sequence, compartment structure and specific wiring alike.
  degpres   degree-preserving: keeps every (source, weight) pair, permutes the
            targets. Out-degree and out-weight per node exact; in-degree multiset
            exact; specific wiring destroyed. (The repo's earlier control did this
            with one seed.)
  comp      compartment-preserving: permutes targets only inside each
            (source super-class, target super-class) block. Keeps the
            compartment-level wiring diagram and hop profile; destroys neuron-level
            specificity.

If the fly graph scores inside the `comp` distribution, only the coarse
compartment plan matters. Inside `degpres`: only the degree sequence. Inside
`er`: nothing about the wiring matters at all.
"""
import sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT/'src'))
from paths import CONNECTOME
from graph_utils import compartment_preserving_shuffle, super_class_per_node, reachability_profile, select_input_nodes

bio = torch.load(CONNECTOME/'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
N = bio['total_nodes']; src, dst = bio['edge_index'].numpy(); w = bio['edge_weight'].numpy(); E = len(src)
sc = super_class_per_node(bio)
inp = select_input_nodes(bio, 1024, 'idx_visual', verbose=False)
out_dir = CONNECTOME/'nulls'; out_dir.mkdir(exist_ok=True)

def dedupe(s, d, ww):
    keep = s != d
    s, d, ww = s[keep], d[keep], ww[keep]
    key = s.astype(np.int64)*N + d
    _, first = np.unique(key, return_index=True); first.sort()
    return s[first], d[first], ww[first]

def save(name, s, d, ww):
    c = dict(bio); c['edge_index'] = torch.tensor(np.stack([s, d]), dtype=torch.long)
    c['edge_weight'] = torch.tensor(ww, dtype=torch.float); c['topology_type'] = name
    torch.save(c, out_dir/f'{name}.pt')
    r = reachability_profile(c, inp, 4)
    print(f"  {name:12s} E={len(s):>9,}  readout reached @hop2 {r[2]['readout_frac']*100:5.1f}%  @hop4 {r[4]['readout_frac']*100:5.1f}%")

print(f"biological: E={E:,}")
r = reachability_profile(bio, inp, 4)
print(f"  {'bio':12s} E={E:>9,}  readout reached @hop2 {r[2]['readout_frac']*100:5.1f}%  @hop4 {r[4]['readout_frac']*100:5.1f}%")
for seed in range(3):
    rng = np.random.default_rng(100+seed)
    s, d, ww = dedupe(rng.integers(0, N, E), rng.integers(0, N, E), rng.permutation(w)); save(f'er_{seed}', s, d, ww)
    perm = rng.permutation(E); s, d, ww = dedupe(src.copy(), dst[perm], w.copy()); save(f'degpres_{seed}', s, d, ww)
    c = compartment_preserving_shuffle(bio, sc, seed=200+seed, verbose=False)
    ei = c['edge_index'].numpy(); save(f'comp_{seed}', ei[0], ei[1], c['edge_weight'].numpy())
print(f"\nsaved to {out_dir}")
