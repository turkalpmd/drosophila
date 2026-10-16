#!/usr/bin/env python3
"""
Replicated topology test on frozen features.

The end-to-end runs cost ~4 GPU-hours each, which forces n = 1 per arm and
puts every difference of interest inside the +/-0.015 noise floor. This probe
freezes the no-graph DenseNet-121, reads its cached 7x7x1024 feature maps, and
trains only the graph and the heads. A run is minutes, not hours, so every arm
can be replicated: the biological graph over several training seeds, each null
family over several independent draws.

    python3 experiments/train_graph_probe.py --graph bio        --seed 0
    python3 experiments/train_graph_probe.py --graph comp_1     --seed 0
    python3 experiments/train_graph_probe.py --graph er_2       --seed 0

Interior nodes start from zero (`--no-resting` is the default here): with a
learned per-node embedding any graph can score by memorising node biases, which
is exactly the confound this test exists to remove. `--resting` restores it for
a reference run.
"""
from __future__ import annotations

import argparse, json, random, sys, time
from pathlib import Path

import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / 'src'))
from paths import CONNECTOME, DATA, RUNS                                # noqa: E402
from model_v2 import EchoRegressionModel, combined_loss, derive_probs   # noqa: E402
from graph_utils import prune_to_active_subgraph, select_input_nodes, retinotopic_input_nodes  # noqa: E402

FEAT = DATA / 'features_dn121_nograph'
BIN = ['slvh', 'dlv', 'composite_slvh_dlv']


class Cached(Dataset):
    def __init__(self, split):
        self.f = np.load(FEAT / f'{split}_feats.npy', mmap_mode='r')
        z = np.load(FEAT / f'{split}_labels.npz')
        self.clin, self.cont, self.y, self.thr, self.meta = (z['clin'], z['cont'], z['ybin'], z['thr'], z['meta'])

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        return (torch.from_numpy(np.asarray(self.f[i], dtype=np.float32)), torch.from_numpy(self.clin[i]),
                torch.from_numpy(self.cont[i]), torch.from_numpy(self.y[i]), torch.from_numpy(self.thr[i]),
                torch.from_numpy(self.meta[i]))


def load_graph(name):
    if name == 'bio':
        return torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
    return torch.load(CONNECTOME / 'nulls' / f'{name}.pt', map_location='cpu', weights_only=False)


def patient_auc(pid, y, p):
    d = pd.DataFrame({'pid': pid, 'y': y, 'p': p}).groupby('pid').agg(y=('y', 'max'), p=('p', 'mean'))
    return float(roc_auc_score(d.y, d.p))


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval(); P, Y, M = [], [], []
    for f, c, ct, y, t, m in dl:
        mu, sg = model(f.to(dev, non_blocking=True), c.to(dev)); P.append(derive_probs(mu, sg, t.to(dev))[0].cpu().numpy())
        Y.append(y.numpy()); M.append(m.numpy())
    P, Y, M = np.vstack(P), np.vstack(Y), np.vstack(M)
    met = {b: {'auroc_image': float(roc_auc_score(Y[:, i], P[:, i])),
               'auroc_patient': patient_auc(M[:, 0], Y[:, i], P[:, i]),
               'auprc_image': float(average_precision_score(Y[:, i], P[:, i]))} for i, b in enumerate(BIN)}
    met['mean_auroc_image'] = float(np.mean([met[b]['auroc_image'] for b in BIN]))
    met['mean_auroc_patient'] = float(np.mean([met[b]['auroc_patient'] for b in BIN]))
    return met, P, Y, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graph', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hidden', type=int, default=128); ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=32); ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--inject', default='idx_visual')
    ap.add_argument('--resting', action='store_true'); ap.add_argument('--no-prune', action='store_true')
    ap.add_argument('--readout', default='mean'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--run-name', default=None)
    ap.add_argument('--model', default='sage', choices=['sage', 'nt'],
                    help="'nt': sign- and strength-stratified relational GNN with biological "
                         "node categories, i.e. the model that actually reads the synapse annotations")
    ap.add_argument('--shuffle-nt', action='store_true',
                    help='control: permute transmitter class across neurons (keeps counts, kills sign info)')
    ap.add_argument('--shuffle-strength', action='store_true',
                    help='control: permute input fractions across edges (kills strength info)')
    ap.add_argument('--graph-checkpoint', action='store_true', help='trade 2x graph compute for memory')
    ap.add_argument('--shuffle-nodecats', action='store_true',
                    help='control: permute node categories across neurons')
    a = ap.parse_args()
    name = a.run_name or f"probe_{a.graph}_s{a.seed}" + ('_rest' if a.resting else '')
    out = RUNS / name; out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device('cuda')

    node_vocab = None
    if a.graph == 'none':
        circuit, inp = None, None
        print(f"[{name}] no graph: global-average-pool reference on the same frozen features", flush=True)
    else:
        circuit = load_graph(a.graph)
        if a.model == 'nt':
            assert a.graph == 'bio', 'the annotated model needs the biological edge list'
            ann = torch.load(CONNECTOME / 'bio_annotations.pt', map_location='cpu', weights_only=False)
            rng = np.random.default_rng(1000 + a.seed)
            na, ea = dict(ann['node_attr']), dict(ann['edge_attr'])
            if a.shuffle_nt:                       # permute transmitter class over neurons, then re-derive edge sign
                perm = torch.from_numpy(rng.permutation(len(na['nt_sign'])))
                na['nt_sign'] = na['nt_sign'][perm]
                ea['sign'] = na['nt_sign'][circuit['edge_index'][0]]
            if a.shuffle_strength:                 # permute input fractions over edges, re-bin
                perm = torch.from_numpy(rng.permutation(len(ea['norm'])))
                ea['norm'] = ea['norm'][perm]
                ea['band'] = torch.from_numpy(np.digitize(ea['norm'].numpy(), [0.01, 0.05]).astype(np.int64))
            if a.shuffle_nodecats:
                for k in ('super_class', 'side', 'flow', 'region'):
                    na[k] = na[k][torch.from_numpy(rng.permutation(len(na[k])))]
            circuit['node_attr'], circuit['edge_attr'], node_vocab = na, ea, ann['node_vocab']
        if a.inject in ('retinotopic', 'scrambled'):
            inp = retinotopic_input_nodes(circuit, grid=32, num_layers=a.layers,
                                          seed=a.seed, scramble=(a.inject == 'scrambled'))
        else:
            inp = select_input_nodes(circuit, 1024, a.inject, verbose=False)
        if not a.no_prune:
            circuit, remap = prune_to_active_subgraph(circuit, inp, a.layers, resting_state=a.resting, verbose=False)
            inp = remap[inp]
        print(f"[{name}] graph={a.graph} model={a.model} nodes={circuit['total_nodes']:,} "
              f"edges={circuit['edge_index'].size(1):,} resting={a.resting} "
              f"shuffles: nt={a.shuffle_nt} strength={a.shuffle_strength} nodecats={a.shuffle_nodecats}", flush=True)

    model = EchoRegressionModel(encoder='cached', pretrained=False, hidden=a.hidden, clin_dim=2, circuit=circuit,
                                layers=a.layers, input_nodes=inp, resting_state=a.resting,
                                readout=a.readout, sigma_floor=0.15,
                                gnn_type='relational' if a.model == 'nt' else 'sage',
                                graph_checkpoint=a.graph_checkpoint,
                                node_attr=circuit.get('node_attr') if (circuit and a.model == 'nt') else None,
                                node_vocab=node_vocab).to(dev)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)

    g = torch.Generator(); g.manual_seed(a.seed)
    kw = dict(num_workers=a.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    tr = DataLoader(Cached('train'), batch_size=a.batch_size, shuffle=True, drop_last=True, generator=g, **kw)
    va = DataLoader(Cached('val'), batch_size=64, shuffle=False, **kw)
    te = DataLoader(Cached('test'), batch_size=64, shuffle=False, **kw)
    stats = json.load(open(FEAT / 'meta.json'))['stats']
    pos_w = torch.tensor([stats['pos_weight'][b] for b in BIN], device=dev).sqrt()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tr), pct_start=0.15)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998))

    best, hist, t0 = -1, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); te0 = time.time(); run = 0.0; n = 0
        for f, c, ct, y, t, m in tr:
            f, c, ct, y, t = (x.to(dev, non_blocking=True) for x in (f, c, ct, y, t))
            opt.zero_grad(set_to_none=True)
            mu, sg = model(f, c); loss, _ = combined_loss(mu, sg, t, ct, y, 0.3, pos_w)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            if sched.last_epoch + 1 < sched.total_steps: sched.step()
            ema.update_parameters(model); run += loss.item() * len(f); n += len(f)
        vm, *_ = evaluate(ema.module, va, dev); sel = vm['composite_slvh_dlv']['auroc_patient']
        hist.append({'epoch': ep, 'train_loss': run / n, 'val': vm, 'sec': time.time() - te0})
        print(f"  ep{ep} {(time.time()-te0)/60:.1f}min loss {run/n:.4f} | val patient COMP {sel:.4f} "
              f"SLVH {vm['slvh']['auroc_patient']:.4f} DLV {vm['dlv']['auroc_patient']:.4f}", flush=True)
        if sel > best:
            best = sel; torch.save({'model': ema.module.state_dict(), 'epoch': ep}, out / 'best.pt')
    model.load_state_dict(torch.load(out / 'best.pt', map_location=dev, weights_only=False)['model'])
    tm, P, Y, M = evaluate(model, te, dev)
    np.savez(out / 'test_preds.npz', patient=M[:, 0], y=Y, p=P, meta=M)
    gates = model.gnn.gates() if (circuit is not None and a.model == 'nt') else None
    if gates:
        print(f"[{name}] learned sign gates per layer (exc, inh, mod, unk): "
              + ' | '.join(' '.join(f'{v:+.2f}' for v in row) for row in gates['sign']), flush=True)
        print(f"[{name}] |W_sign| per layer (exc, inh, mod, unk): "
              + ' | '.join(' '.join(f'{v:.2f}' for v in row) for row in gates['w_norm']), flush=True)
    json.dump({'run': name, 'config': vars(a), 'graph': a.graph, 'params': n_par, 'gates': gates,
               'nodes': int(circuit['total_nodes']) if circuit else 0,
               'edges': int(circuit['edge_index'].size(1)) if circuit else 0,
               'best_val_patient_composite_auroc': best, 'total_min': (time.time() - t0) / 60,
               'test': tm, 'history': hist}, open(out / 'results.json', 'w'), indent=2)
    print(f"[{name}] TEST mean image {tm['mean_auroc_image']:.4f} patient {tm['mean_auroc_patient']:.4f} "
          f"| SLVH {tm['slvh']['auroc_patient']:.4f} DLV {tm['dlv']['auroc_patient']:.4f} "
          f"COMP {tm['composite_slvh_dlv']['auroc_patient']:.4f} | {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == '__main__':
    main()
