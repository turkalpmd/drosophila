#!/usr/bin/env python3
"""
Learning curve of the connectome reservoir: does the fly wiring help when labels are scarce?

The argument for innate wiring as a prior is about sample efficiency, so the fair test is at small training
sizes. The reservoir is the one assay here in which no learned weight can absorb the wiring: only the ridge
readout is trained. Everything is as in connectome_reservoir_revision.py (gain 6, input scale 0.3, no leak,
8 steps, the same 99 draws per null family, seeds 9000+k), except that the readout is fitted on a fraction of
the training PATIENTS. The same patient subsets serve every graph; fractions below 1 are repeated on REPS
independent subsets and averaged. Post hoc: decided on 3 October 2026, after the matched comparison.

Writes reports/analysis/reservoir_learning_curve.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'experiments'))
from paths import CONNECTOME, REPORTS
from graph_utils import retinotopic_input_nodes, readout_nodes, super_class_per_node, compartment_preserving_shuffle
import connectome_reservoir as R
from connectome_reservoir_revision import A_, G_, B_, N_DRAWS

FRACTIONS = [0.01, 0.03, 0.1, 0.3, 1.0]; REPS = 3
dev = R.dev


def fit_eval(F, D, idx):
    """Ridge readout on the training rows `idx`; penalty chosen on validation; patient-level test AUROC."""
    Ftr = F['train'][idx]; mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    clin = {s: torch.from_numpy(D[s]['clin']).to(dev) for s in D}
    prep = lambda X, c: torch.cat([(X - mu) / sd, c, torch.ones(len(X), 1, device=dev)], 1)
    Xtr, Xva, Xte = prep(Ftr, clin['train'][idx]), prep(F['val'], clin['val']), prep(F['test'], clin['test'])
    Y = torch.from_numpy(D['train']['cont']).to(dev)[idx]; Gm = Xtr.T @ Xtr; XtY = Xtr.T @ Y
    I = torch.eye(Gm.shape[0], device=dev); I[-1, -1] = 0

    def scores(P, thr):
        d = P - torch.from_numpy(thr).to(dev); sl = torch.maximum(d[:, 0], d[:, 1]); dl = d[:, 2]
        return torch.stack([sl, dl, torch.maximum(sl, dl)], 1).cpu().numpy()
    best = (-1, None)
    for lam in R.LAMBDAS:
        Wr = torch.linalg.solve(Gm + lam * I, XtY)
        S = scores(Xva @ Wr, D['val']['thr']); v = float(np.mean([roc_auc_score(D['val']['y'][:, i], S[:, i]) for i in range(3)]))
        if v > best[0]: best = (v, Wr)
    S = scores(Xte @ best[1], D['test']['thr']); y, pid = D['test']['y'], D['test']['pid']; res = []
    for i in range(3):
        d = pd.DataFrame({'p': pid, 'y': y[:, i], 's': S[:, i]}).groupby('p').agg(y=('y', 'max'), s=('s', 'mean'))
        res.append(float(roc_auc_score(d.y, d.s)))
    return best[0], res


def main():
    D = {s: R.load_split(s) for s in ('train', 'val', 'test')}
    c = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False); N = c['total_nodes']
    src, dst = c['edge_index'].numpy(); count = c['edge_weight'].numpy()
    ann = torch.load(CONNECTOME / 'bio_annotations.pt', map_location='cpu', weights_only=False)
    sgn = np.array([1.0, -1.0, 0.5, 0.5])[ann['node_attr']['nt_sign'].numpy()]
    inp = torch.tensor(retinotopic_input_nodes(c, scramble=False, verbose=False), device=dev)
    ro = torch.tensor(readout_nodes(c), device=dev); sc = super_class_per_node(c)

    # patient subsets, identical for every graph
    pid = D['train']['pid']; patients = np.unique(pid); rng = np.random.default_rng(2026)
    subsets = {}
    for f in FRACTIONS:
        for r in range(1 if f == 1.0 else REPS):
            keep = patients if f == 1.0 else rng.choice(patients, max(int(round(f * len(patients))), 20), replace=False)
            subsets[(f, r)] = torch.tensor(np.flatnonzero(np.isin(pid, keep)), device=dev)
    sizes = {f: int(max(int(round(f * len(patients))), 20)) if f < 1.0 else int(len(patients)) for f in FRACTIONS}

    out = REPORTS / 'analysis' / 'reservoir_learning_curve.json'; rows = []; t0 = time.time()

    def go(name, s, d, w):
        W = R.build_W(s, d, w, sgn, N)
        F = {k: R.reservoir_features(W, inp, ro, D[k]['px'], A_, G_, B_, N) for k in ('train', 'val', 'test')}
        for f in FRACTIONS:
            reps = [fit_eval(F, D, subsets[(f, r)]) for r in range(1 if f == 1.0 else REPS)]
            t = np.mean([x[1] for x in reps], 0)
            rows.append(dict(graph=name, fraction=f, val=float(np.mean([x[0] for x in reps])), slvh=float(t[0]), dlv=float(t[1]),
                             comp=float(t[2]), mean=float(t.mean())))
        del W, F; torch.cuda.empty_cache()
        if name == 'bio' or name.endswith('_0') or len(rows) % 150 == 0:
            print(f"  [{len(rows) // len(FRACTIONS):3d}] {name:<12} " + '  '.join(f"{int(100 * r['fraction'])}%: {r['comp']:.4f}" for r in rows[-len(FRACTIONS):])
                  + f" | {time.time() - t0:.0f}s", flush=True)
        json.dump(rows, open(out, 'w'))

    go('bio', src, dst, count)
    prev = json.load(open(REPORTS / 'analysis' / 'reservoir_revision.json'))['summary']['comp|comp']['bio']
    now = [r for r in rows if r['fraction'] == 1.0][0]['comp']
    print(f"  check: full-data fly composite {now:.4f} vs {prev:.4f} in reservoir_revision.json", flush=True)
    assert abs(now - prev) < 2e-3, 'full-data fit does not reproduce the revision analysis'
    for k in range(N_DRAWS):
        g = np.random.default_rng(9000 + k)
        cs = compartment_preserving_shuffle(c, sc, seed=9000 + k, verbose=False); e = cs['edge_index'].numpy()
        go(f'comp_{k}', e[0], e[1], cs['edge_weight'].numpy())
        go(f'degpres_{k}', src, dst[g.permutation(len(dst))], count)
        go(f'er_{k}', g.integers(0, N, len(src)), g.integers(0, N, len(src)), g.permutation(count))

    df = pd.DataFrame(rows); summ = []
    print("\n=== composite, patient-level AUROC by training fraction; exact rank-based P (99 draws) ===")
    for f in FRACTIONS:
        bio = df[(df.graph == 'bio') & (df.fraction == f)].iloc[0]
        for fam in ('comp', 'degpres', 'er'):
            for end in ('comp', 'mean'):
                v = df[df.graph.str.match(fam + r'_\d+$') & (df.fraction == f)][end].values
                hi = ((v >= bio[end]).sum() + 1) / (len(v) + 1); lo = ((v <= bio[end]).sum() + 1) / (len(v) + 1)
                summ.append(dict(fraction=f, train_patients=sizes[f], family=fam, endpoint=end, n=int(len(v)), bio=float(bio[end]),
                                 null_mean=float(v.mean()), null_sd=float(v.std(ddof=1)), null_min=float(v.min()), null_max=float(v.max()),
                                 p_bio_better=float(hi), p_bio_worse=float(lo), p_two_sided=float(min(1.0, 2 * min(hi, lo)))))
                if end == 'comp':
                    print(f"  {int(100 * f):>3}% ({sizes[f]:>6,} patients) vs {fam:<8} null {v.mean():.4f} (sd {v.std(ddof=1):.4f})  fly {bio[end]:.4f}  "
                          f"P(fly better) {hi:.2f}  two-sided {min(1.0, 2 * min(hi, lo)):.2f}")
    json.dump(dict(setting=dict(leak=A_, gain=G_, input_scale=B_), fractions=FRACTIONS, repeats_below_full=REPS, train_patients=sizes,
                   post_hoc=True, summary=summ, rows=rows), open(out, 'w'), indent=1)
    print(f"saved {out} | {(time.time() - t0) / 60:.0f} min")


if __name__ == '__main__':
    main()
