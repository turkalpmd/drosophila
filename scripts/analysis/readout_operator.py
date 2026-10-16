"""
Why can the fly graph, a compartment-shuffled graph and no graph all score the
same? A mechanistic check that needs no training.

With mean aggregation and a mean-pooled readout, the k-hop linear operator from
the 1,024 input tokens to the readout vector is a single 1,024-vector of weights:

    w_k = (1/|R|) * 1_R^T  (D^-1 A)^k  P_in

i.e. how much each input token contributes to the pooled readout after k hops.
If w_k is nearly identical across graphs, or nearly uniform, the readout is a
global average of the tokens and the wiring cannot matter to it.
"""
import json, sys
from pathlib import Path
import numpy as np, scipy.sparse as sp, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT/'src'))
from paths import CONNECTOME
from graph_utils import select_input_nodes, readout_nodes

def load(name):
    p = CONNECTOME/'ultra_80k_connectome_cache.pt' if name == 'bio' else CONNECTOME/'nulls'/f'{name}.pt'
    return torch.load(p, map_location='cpu', weights_only=False)

def operator(c, hops=4, weighted=True):
    N = c['total_nodes']; src, dst = c['edge_index'].numpy()
    w = np.log1p(c['edge_weight'].numpy()) if weighted else np.ones(len(src))
    deg = np.bincount(dst, weights=w, minlength=N); vals = w / np.maximum(deg[dst], 1e-6)
    A = sp.csr_matrix((vals, (dst, src)), shape=(N, N))          # row-stochastic on the target
    ro = readout_nodes(c); inp = select_input_nodes(c, 1024, 'idx_visual', verbose=False)
    r = np.zeros(N); r[ro] = 1.0 / len(ro)                        # pooled-readout functional
    out = {}
    for k in range(1, hops + 1):
        r = A.T @ r                                               # pull back one hop
        out[k] = r[inp].copy()
    return out

names = ['bio', 'comp_0', 'comp_1', 'degpres_0', 'er_0']
ops = {n: operator(load(n)) for n in names}
res = {}
print(f"{'hop':<4}{'graph':<11}{'mass on tokens':>15}{'nonzero':>9}{'CV':>8}{'corr w/ bio':>13}{'corr w/ uniform':>17}")
for k in range(1, 5):
    b = ops['bio'][k]
    for n in names:
        v = ops[n][k]; nz = (v > 0).sum(); cv = v.std() / max(v.mean(), 1e-12)
        cb = np.corrcoef(v, b)[0, 1] if v.std() > 0 and b.std() > 0 else float('nan')
        cu = 1.0 if nz == len(v) and cv < 1e-9 else (1 - cv / np.sqrt(len(v) - 1))   # 1 = perfectly uniform
        res[f'{n}_hop{k}'] = dict(mass=float(v.sum()), nonzero=int(nz), cv=float(cv), corr_bio=float(cb))
        print(f"{k:<4}{n:<11}{v.sum():>15.5f}{nz:>9}{cv:>8.2f}{cb:>13.3f}{cu:>17.3f}")
    print()
# how similar are bio and comp as operators on the token space, hop by hop?
print("cosine similarity of the token-weight vectors (bio vs each), by hop:")
for n in names[1:]:
    print(f"  {n:<10}", ' '.join(f"hop{k}: {np.dot(ops['bio'][k], ops[n][k])/(np.linalg.norm(ops['bio'][k])*np.linalg.norm(ops[n][k])+1e-12):.3f}" for k in range(1,5)))
json.dump(res, open(ROOT/'reports/analysis/readout_operator.json', 'w'), indent=2)
