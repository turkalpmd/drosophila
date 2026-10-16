#!/usr/bin/env python3
"""
Connectome-as-reservoir: the architecture in which the wiring IS the weights.

In the GNN arms the connectome is a routing mask; shared, learned dense maps do
the computing, so rewiring changes nothing the optimiser cannot absorb. Here each
neuron is a scalar unit, the recurrent matrix is the synapse table itself
(sign from the presynaptic transmitter, magnitude = in-graph input fraction), the
dynamics are fixed, and only a linear ridge readout from the descending / motor /
visceral neurons is trained:

    x_{t+1} = (1 - a) x_t + a * tanh( g * W x_t + b * U u )

u is the 32x32 CLAHE radiograph, U places pixel (r, c) on the optic-lobe neuron
at the matching retinotopic position. Nothing can compensate for the wiring, so a
difference between the fly graph and its shuffles is a difference in what the
wiring computes. Every graph gets its own hyper-parameter selection on the
validation split, then one test evaluation; many null draws give a distribution.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT/'src'))
from paths import CONNECTOME, DATA, REPORTS
from graph_utils import (retinotopic_input_nodes, readout_nodes, super_class_per_node,
                         compartment_preserving_shuffle)
dev = torch.device('cuda'); T_STEPS, SNAP = 8, (4, 8)
GRID = [(1.0, g, b) for g in (3.0, 6.0, 12.0, 24.0) for b in (0.3, 1.0)]   # pilot: every graph chose a=1.0, g=3.0 (grid edge), so widen upward
LAMBDAS = [1e1, 1e2, 1e3, 1e4, 1e5]

def load_split(s):
    px = np.load(DATA/'pixels32'/f'{s}.npy').reshape(-1, 1024); z = np.load(DATA/'features_dn121_nograph'/f'{s}_labels.npz')
    return dict(px=px, clin=z['clin'], cont=z['cont'], y=z['ybin'], thr=z['thr'], pid=z['meta'][:, 0])

def build_W(src, dst, count, sign_node, N):
    key = src.astype(np.int64) * N + dst; _, first = np.unique(key, return_index=True)
    keep = first[src[first] != dst[first]]; src, dst, count = src[keep], dst[keep], count[keep].astype(np.float64)
    tot = np.bincount(dst, weights=count, minlength=N); val = sign_node[src] * count / np.maximum(tot[dst], 1e-9)
    W = torch.sparse_coo_tensor(torch.tensor(np.stack([dst, src])), torch.tensor(val, dtype=torch.float32), (N, N)).coalesce().to_sparse_csr()
    return W.to(dev)

@torch.no_grad()
def reservoir_features(W, inp, ro, px, a, g, b, N, bs=1024):
    out = []
    for i in range(0, len(px), bs):
        u = torch.from_numpy(px[i:i+bs]).to(dev); B = len(u)
        drive = torch.zeros(N, B, device=dev); drive[inp] = (b * u).T
        x = torch.zeros(N, B, device=dev); snaps = []
        for t in range(1, T_STEPS + 1):
            x = (1 - a) * x + a * torch.tanh(g * torch.sparse.mm(W, x) + drive)
            if t in SNAP: snaps.append(x[ro].T.clone())
        out.append(torch.cat(snaps, 1))
    return torch.cat(out)

def ridge_eval(Ftr, Fva, Fte, D):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    def prep(F, s): return torch.cat([(F - mu) / sd, torch.from_numpy(D[s]['clin']).to(dev), torch.ones(len(F), 1, device=dev)], 1)
    Xtr, Xva, Xte = prep(Ftr, 'train'), prep(Fva, 'val'), prep(Fte, 'test')
    Y = torch.from_numpy(D['train']['cont']).to(dev); G = Xtr.T @ Xtr; XtY = Xtr.T @ Y; I = torch.eye(G.shape[0], device=dev); I[-1, -1] = 0
    def scores(P, thr):
        d = P - torch.from_numpy(thr).to(dev); sl = torch.maximum(d[:, 0], d[:, 1]); dl = d[:, 2]
        return torch.stack([sl, dl, torch.maximum(sl, dl)], 1).cpu().numpy()
    def auc_img(S, y): return float(np.mean([roc_auc_score(y[:, i], S[:, i]) for i in range(3)]))
    best = (-1, None)
    for lam in LAMBDAS:
        Wr = torch.linalg.solve(G + lam * I, XtY); v = auc_img(scores(Xva @ Wr, D['val']['thr']), D['val']['y'])
        if v > best[0]: best = (v, Wr)
    S = scores(Xte @ best[1], D['test']['thr']); y, pid = D['test']['y'], D['test']['pid']; res = []
    for i in range(3):
        d = pd.DataFrame({'p': pid, 'y': y[:, i], 's': S[:, i]}).groupby('p').agg(y=('y', 'max'), s=('s', 'mean')); res.append(float(roc_auc_score(d.y, d.s)))
    return best[0], res

def run_graph(name, src, dst, count, sign_node, inp, ro, N, D):
    W = build_W(src, dst, count, sign_node, N); best = (-1, None, None); every = {}
    for (a, g, b) in GRID:
        F = {s: reservoir_features(W, inp, ro, D[s]['px'], a, g, b, N) for s in ('train', 'val', 'test')}
        v, test = ridge_eval(F['train'], F['val'], F['test'], D)
        every[f'g{g:g}_b{b:g}'] = dict(val=v, test_mean=float(np.mean(test)), slvh=test[0], dlv=test[1], comp=test[2])
        if v > best[0]: best = (v, test, (a, g, b))
    # `every` is what the comparison should use: per-graph selection on a 7k-image
    # validation split flips on differences of 0.004 and moves the test score by 0.012,
    # as much as the families differ, so graphs are compared at FIXED settings.
    return dict(graph=name, val=best[0], slvh=best[1][0], dlv=best[1][1], comp=best[1][2],
                mean=float(np.mean(best[1])), hp=best[2], every=every)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=8); ap.add_argument('--scramble-input', action='store_true'); a = ap.parse_args()
    D = {s: load_split(s) for s in ('train', 'val', 'test')}
    c = torch.load(CONNECTOME/'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False); N = c['total_nodes']
    src, dst = c['edge_index'].numpy(); count = c['edge_weight'].numpy()
    ann = torch.load(CONNECTOME/'bio_annotations.pt', map_location='cpu', weights_only=False)
    sgn = np.array([1.0, -1.0, 0.5, 0.5])[ann['node_attr']['nt_sign'].numpy()]
    inp = torch.tensor(retinotopic_input_nodes(c, scramble=a.scramble_input, verbose=False), device=dev); ro = torch.tensor(readout_nodes(c), device=dev)
    sc = super_class_per_node(c); rows = []; t0 = time.time()
    def go(name, s, d, w, sign=sgn):
        r = run_graph(name, s, d, w, sign, inp, ro, N, D); rows.append(r)
        print(f"  {name:<14} val {r['val']:.4f} | test patient SLVH {r['slvh']:.4f} DLV {r['dlv']:.4f} COMP {r['comp']:.4f} mean {r['mean']:.4f} | hp {r['hp']} | {time.time()-t0:.0f}s", flush=True)
    # non-reservoir references on the same pixels
    for nm, feat in [('pixels_linear', lambda px: torch.from_numpy(px).to(dev)),
                     ('random_tanh', None)]:
        if feat is None:
            R = torch.randn(1024, 2 * len(ro), device=dev, generator=torch.Generator(device=dev).manual_seed(0)) / 32
            feat = lambda px, R=R: torch.tanh(torch.from_numpy(px).to(dev) @ R * 4)
        F = {s: feat(D[s]['px']) for s in D}; v, t = ridge_eval(F['train'], F['val'], F['test'], D)
        rows.append(dict(graph=nm, val=v, slvh=t[0], dlv=t[1], comp=t[2], mean=float(np.mean(t)), hp=None))
        print(f"  {nm:<14} val {v:.4f} | test patient SLVH {t[0]:.4f} DLV {t[1]:.4f} COMP {t[2]:.4f} mean {np.mean(t):.4f}", flush=True)
    go('bio', src, dst, count)
    go('bio_unsigned', src, dst, count, np.ones(N))
    go('bio_signshuf', src, dst, count, sgn[np.random.default_rng(7).permutation(N)])
    for k in range(a.draws):
        rng = np.random.default_rng(500 + k)
        cs = compartment_preserving_shuffle(c, sc, seed=500 + k, verbose=False); e = cs['edge_index'].numpy()
        go(f'comp_{k}', e[0], e[1], cs['edge_weight'].numpy())
        go(f'degpres_{k}', src, dst[rng.permutation(len(dst))], count)
        go(f'er_{k}', rng.integers(0, N, len(src)), rng.integers(0, N, len(src)), rng.permutation(count))
    df = pd.DataFrame(rows); tag = 'scrambled_input' if a.scramble_input else 'retinotopic_input'
    df.to_json(REPORTS/'analysis'/f'reservoir_{tag}.json', orient='records', indent=2)
    print(f"\n=== summary ({tag}) — test patient-level mean AUROC ===")
    bio = df[df.graph == 'bio']['mean'].item()
    for fam in ('comp', 'degpres', 'er'):
        v = df[df.graph.str.startswith(fam + '_')]['mean'].values
        print(f"  {fam:<8} n={len(v)}  mean {v.mean():.4f}  sd {v.std(ddof=1):.4f}  range [{v.min():.4f}, {v.max():.4f}]   bio {bio:.4f}  z = {(bio - v.mean())/v.std(ddof=1):+.2f}   rank of bio: {(v < bio).sum() + 1}/{len(v) + 1}")
    for g in ('pixels_linear', 'random_tanh', 'bio_unsigned', 'bio_signshuf'): print(f"  {g:<14} {df[df.graph == g]['mean'].item():.4f}")
    print("\n=== fixed-setting comparison (no per-graph selection): test patient-level mean AUROC ===")
    res = [r for r in rows if r.get('every')]
    combos = list(res[0]['every'].keys()); get = lambda name, c: [r['every'][c]['test_mean'] for r in res if r['graph'] == name][0]
    print(f"{'setting':<12}{'bio':>8}{'unsigned':>10}{'signshuf':>10}" + ''.join(f"{f+' mean':>12}{'sd':>8}{'bio rank':>10}" for f in ('comp', 'degpres', 'er')))
    summary = []
    for c_ in combos:
        line = f"{c_:<12}{get('bio', c_):>8.4f}{get('bio_unsigned', c_):>10.4f}{get('bio_signshuf', c_):>10.4f}"
        for fam in ('comp', 'degpres', 'er'):
            v = np.array([r['every'][c_]['test_mean'] for r in res if r['graph'].startswith(fam + '_')])
            line += f"{v.mean():>12.4f}{v.std(ddof=1):>8.4f}{str((v < get('bio', c_)).sum() + 1) + '/' + str(len(v) + 1):>10}"
            summary.append(dict(setting=c_, family=fam, bio=get('bio', c_), null_mean=float(v.mean()), null_sd=float(v.std(ddof=1)), bio_rank=int((v < get('bio', c_)).sum() + 1), n=len(v) + 1))
        print(line)
    json.dump(summary, open(REPORTS/'analysis'/f'reservoir_{tag}_fixed.json', 'w'), indent=2)

if __name__ == '__main__': main()
