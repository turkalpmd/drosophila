"""
Adjacency substitution on the connectome models of the MATCHED comparison (no per-neuron embedding).

The first lesion test (lesion_test.py) used a first-round model that carried a 10-million-parameter embedding.
Here every trained v2r_fly_s* model is scored on the test set, without retraining, with its graph replaced by:

  uniform weights            the same connections, all weights equal
  shuffled weights           the same connections, synapse counts permuted between them
  compartment-preserving     targets permuted within (source class, target class) blocks
  degree-preserving          targets permuted over all connections
  Erdos-Renyi                random connections, same number
  no propagation             identity

All substitutions act on the pruned graph the model was trained on, so the neurons, the input and the readout
are unchanged. Also reports how much the weights the module actually uses vary: synapse counts are compressed
by log(1 + count) and normalised over each neuron's inputs before use.

Writes reports/analysis/lesion_matched.json.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from paths import CONNECTOME, RUNS                                                   # noqa: E402
from model_v2 import derive_probs, SharedSparseGNN                                   # noqa: E402
from graph_utils import super_class_per_node, compartment_preserving_shuffle         # noqa: E402
from dataset_v2 import get_dataloaders_v2                                            # noqa: E402
from firing_common import load_model                                                 # noqa: E402

dev = torch.device('cuda')


@torch.no_grad()
def score(model, loader):
    P, Y, PID = [], [], []
    for img, clin, cont, yb, thr, meta in loader:
        mu, sg = model(img.to(dev), clin.to(dev))
        P.append(derive_probs(mu, sg, thr.to(dev))[0].float().cpu().numpy()); Y.append(yb.numpy()); PID.append(meta[:, 0].numpy())
    P, Y, PID = np.vstack(P), np.vstack(Y), np.concatenate(PID); out = []
    for i in range(3):
        d = pd.DataFrame({'p': PID, 'y': Y[:, i], 's': P[:, i]}).groupby('p').agg(y=('y', 'max'), s=('s', 'mean'))
        out.append(float(roc_auc_score(d.y, d.s)))
    return out


def main():
    runs = sorted(d.name for d in RUNS.iterdir() if re.fullmatch(r'v2r_fly_s\d', d.name) and (d / 'best.pt').exists() and (d / 'results.json').exists())
    (_, _, test_loader), _, _ = get_dataloaders_v2(batch_size=32, num_workers=4, seed=0)
    full = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
    sc_full = super_class_per_node(full); out = {'runs': {}, 'weights': {}}
    for run in runs:
        model, circuit, cfg, _, remap = load_model(run, dev)
        n = circuit['total_nodes']; ei = circuit['edge_index']; ew = circuit['edge_weight']; E = ei.size(1)
        sc = np.empty(n, dtype=sc_full.dtype); sc[remap[remap >= 0]] = sc_full[remap >= 0]      # class of every pruned node

        def swap(edge_index, edge_weight):
            g = SharedSparseGNN(n, edge_index, edge_weight, cfg['hidden'], cfg['layers'], True)
            model.gnn.A_crow, model.gnn.A_col, model.gnn.A_val = g.A_crow.to(dev), g.A_col.to(dev), g.A_val.to(dev)

        rng = np.random.default_rng(0); src, dst = ei.numpy()
        comp = compartment_preserving_shuffle(circuit, sc, seed=0, verbose=False)
        eye = torch.arange(n)
        conds = [('trained wiring', ei, ew), ('uniform weights', ei, torch.ones(E)),
                 ('shuffled weights', ei, ew[torch.from_numpy(rng.permutation(E))]),
                 ('compartment-preserving', comp['edge_index'], comp['edge_weight']),
                 ('degree-preserving', torch.tensor(np.stack([src, dst[rng.permutation(E)]])), ew),
                 ('Erdos-Renyi', torch.tensor(np.stack([rng.integers(0, n, E), rng.integers(0, n, E)])), torch.ones(E)),
                 ('no propagation', torch.stack([eye, eye]), torch.ones(n))]
        res = {}
        print(f"\n{run}: {n:,} neurons, {E:,} connections\n{'adjacency at inference':<26}{'SLVH':>8}{'DLV':>8}{'COMP':>8}{'mean':>8}")
        for name, e_, w_ in conds:
            swap(e_, w_); s = score(model, test_loader); res[name] = s
            print(f"{name:<26}{s[0]:>8.4f}{s[1]:>8.4f}{s[2]:>8.4f}{np.mean(s):>8.4f}", flush=True)
        out['runs'][run] = res

        if not out['weights']:
            w = ew.numpy().astype(np.float64); lw = np.log1p(w)
            tot = np.bincount(dst, weights=lw, minlength=n); norm = lw / tot[dst]
            d = pd.DataFrame({'t': dst, 'v': norm}).groupby('t').v.agg(['mean', 'std', 'size']); d = d[d['size'] >= 2]
            out['weights'] = {'synapses_per_connection_median': float(np.median(w)), 'synapses_per_connection_p90': float(np.percentile(w, 90)),
                              'cv_synapse_count': float(w.std() / w.mean()), 'cv_log_count': float(lw.std() / lw.mean()),
                              'cv_normalised_within_target_median': float((d['std'] / d['mean']).median()), 'targets_with_two_or_more_inputs': int(len(d))}
        del model; torch.cuda.empty_cache()
    json.dump(out, open(ROOT / 'reports' / 'analysis' / 'lesion_matched.json', 'w'), indent=1)
    print('\nweights as used by the module:', out['weights'])


if __name__ == '__main__':
    main()
