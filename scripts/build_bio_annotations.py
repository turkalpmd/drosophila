"""
Per-node and per-edge biological annotations for the 80k BANC graph, in the
builder's node order, cached to data/connectome/banc/bio_annotations.pt.

Edge sign follows the presynaptic neuron's predicted neurotransmitter. In
Drosophila acetylcholine is the main excitatory transmitter, while GABA,
glutamate (via GluCl) and histamine are inhibitory; dopamine, octopamine,
serotonin and tyramine are modulatory. Edge strength is `norm` = synapse count
divided by the postsynaptic neuron's total input count over the whole
connectome, i.e. the fraction of that neuron's drive carried by this edge.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import pyarrow.feather as feather
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / 'src'))
from paths import CONNECTOME

SIGN = {'acetylcholine': 0, 'gaba': 1, 'glutamate': 1, 'histamine': 1,
        'dopamine': 2, 'octopamine': 2, 'serotonin': 2, 'tyramine': 2}   # 3 = unknown
SIGN_NAMES = ['excitatory', 'inhibitory', 'modulatory', 'unknown']
BAND_EDGES = [0.01, 0.05]                      # norm < 1%, 1-5%, >= 5% of the target's input
BAND_NAMES = ['weak(<1%)', 'mid(1-5%)', 'strong(>=5%)']

c = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
N = c['total_nodes']; src, dst = c['edge_index'].numpy()
m = feather.read_feather(CONNECTOME / 'banc_888_meta.feather',
                         columns=['root_id', 'super_class', 'side', 'flow', 'region', 'neurotransmitter_predicted'])
dfn = m[~m.super_class.isin(['glia', 'trachea', 'not_a_neuron', None])].reset_index(drop=True)
mand = ['central_brain_intrinsic', 'ventral_nerve_cord_intrinsic', 'visceral_circulatory',
        'ascending_visceral_circulatory', 'descending', 'motor', 'sensory_ascending', 'ascending',
        'sensory_descending', 'visual_projection', 'visual_centrifugal']
ids = dfn[dfn.super_class.isin(mand)].root_id.tolist(); np.random.seed(42)
ids += list(np.random.choice(dfn[dfn.super_class == 'optic_lobe_intrinsic'].root_id.tolist(), 15000, replace=False))
ids += list(np.random.choice(dfn[dfn.super_class == 'sensory'].root_id.tolist(), 8000, replace=False))
order = list(dict.fromkeys(ids)); assert len(order) == N
d = dfn.set_index('root_id').loc[order].reset_index()

def codes(col):
    cats = sorted(d[col].dropna().unique().tolist())
    return np.array([cats.index(v) if isinstance(v, str) else len(cats) for v in d[col]]), cats + ['unknown']

node_attr, node_vocab = {}, {}
for col in ['super_class', 'side', 'flow', 'region']:
    node_attr[col], node_vocab[col] = codes(col)
node_attr['nt_sign'] = np.array([SIGN.get(v, 3) for v in d.neurotransmitter_predicted]); node_vocab['nt_sign'] = SIGN_NAMES

e = feather.read_feather(CONNECTOME / 'banc_888_edgelist_simple_v3.feather', columns=['pre', 'post', 'count', 'norm'])
sel = set(order); e = e[e.pre.isin(sel) & e.post.isin(sel) & (e['count'] >= 2)]
pos = {r: i for i, r in enumerate(order)}
key_edge = e.pre.map(pos).values.astype(np.int64) * N + e.post.map(pos).values
key_circ = src.astype(np.int64) * N + dst
lookup = pd.Series(e['norm'].values, index=key_edge)
norm = lookup.reindex(key_circ).values.astype(np.float32)
assert not np.isnan(norm).any(), 'edge alignment failed'
edge_attr = {'norm': norm, 'sign': node_attr['nt_sign'][src].astype(np.int64),
             'band': np.digitize(norm, BAND_EDGES).astype(np.int64)}

torch.save({'node_attr': {k: torch.tensor(v) for k, v in node_attr.items()},
            'node_vocab': node_vocab,
            'edge_attr': {k: torch.tensor(v) for k, v in edge_attr.items()},
            'sign_names': SIGN_NAMES, 'band_names': BAND_NAMES},
           CONNECTOME / 'bio_annotations.pt')
print('node vocab sizes:', {k: len(v) for k, v in node_vocab.items()})
print('edge sign x band counts (rows: sign, cols: band):')
tab = np.zeros((4, 3), int)
for s_, b_ in zip(edge_attr['sign'], edge_attr['band']): tab[s_, b_] += 1
for i, n in enumerate(SIGN_NAMES): print(f'  {n:12s}', ' '.join(f'{x:>9,}' for x in tab[i]))
print(f'saved {CONNECTOME / "bio_annotations.pt"}')
