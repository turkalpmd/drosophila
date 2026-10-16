#!/usr/bin/env python3
"""
The fixed-setting reservoir analysis on the temporal hold-out: readout trained on radiographs up to 2015,
penalty chosen on a quarter of the later patients, tested on the rest of 2016 to 2018. Same reservoir, same
setting (gain 6, input scale 0.3) and same 99 draws per null family (seeds 9000+k) as
connectome_reservoir_revision.py; only the partition differs. No model or setting was ever selected on this
partition.

The split is the one train_v2.py uses with --temporal-holdout. Pixels and labels for it are cached on first use
in data/pixels32_temporal/.

Writes reports/analysis/reservoir_temporal.json.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'experiments')); sys.path.insert(0, str(ROOT / 'scripts'))
from paths import CONNECTOME, DATA, REPORTS
from graph_utils import retinotopic_input_nodes, readout_nodes, super_class_per_node, compartment_preserving_shuffle
from dataset_v2 import get_dataloaders_v2, CheXchoNetV2
import connectome_reservoir as R
from connectome_reservoir_revision import A_, G_, B_, N_DRAWS, evaluate
from cache_pixels import load as load_pixels

CACHE = DATA / 'pixels32_temporal'


def cached_split():
    names = ['train', 'val', 'test']
    if not all((CACHE / f'{s}.npy').exists() and (CACHE / f'{s}_labels.npz').exists() for s in names):
        CACHE.mkdir(exist_ok=True)
        _, stats, dfs = get_dataloaders_v2(batch_size=8, num_workers=0, temporal_holdout=True)
        for s, df in zip(names, dfs):
            ds = CheXchoNetV2(df, stats, is_train=False)
            with Pool(12) as p: px = np.stack(p.map(load_pixels, ds.df.cxr_filename.tolist(), chunksize=256))
            np.save(CACHE / f'{s}.npy', px)
            np.savez(CACHE / f'{s}_labels.npz', clin=ds.clinical.numpy(), cont=ds.cont.numpy(), ybin=ds.binary.numpy(), thr=ds.thr_z.numpy(), meta=ds.meta.numpy())
            print(f'  cached {s}: {len(px):,} radiographs, {ds.df.patient_id.nunique():,} patients, years {int(ds.df.cxr_year.min())}-{int(ds.df.cxr_year.max())}', flush=True)
    D = {}
    for s in names:
        z = np.load(CACHE / f'{s}_labels.npz')
        D[s] = dict(px=np.load(CACHE / f'{s}.npy').reshape(-1, 1024), clin=z['clin'], cont=z['cont'], y=z['ybin'], thr=z['thr'], pid=z['meta'][:, 0], year=z['meta'][:, 4])
    return D


def main():
    D = cached_split()
    c = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False); N = c['total_nodes']
    src, dst = c['edge_index'].numpy(); count = c['edge_weight'].numpy()
    ann = torch.load(CONNECTOME / 'bio_annotations.pt', map_location='cpu', weights_only=False)
    sgn = np.array([1.0, -1.0, 0.5, 0.5])[ann['node_attr']['nt_sign'].numpy()]
    inp = torch.tensor(retinotopic_input_nodes(c, scramble=False, verbose=False), device=R.dev)
    ro = torch.tensor(readout_nodes(c), device=R.dev); sc = super_class_per_node(c)
    out = REPORTS / 'analysis' / 'reservoir_temporal.json'; rows = []; t0 = time.time()

    def go(name, s, d, w):
        r = evaluate(name, s, d, w, sgn, inp, ro, N, D); rows.append(r)
        if name == 'bio' or name.endswith('_0') or len(rows) % 60 == 1:
            print(f"  [{len(rows):3d}] {name:<12} comp {r['comp']:.4f} mean {r['mean']:.4f} | {time.time() - t0:.0f}s", flush=True)

    go('bio', src, dst, count)
    for k in range(N_DRAWS):
        g = np.random.default_rng(9000 + k)
        cs = compartment_preserving_shuffle(c, sc, seed=9000 + k, verbose=False); e = cs['edge_index'].numpy()
        go(f'comp_{k}', e[0], e[1], cs['edge_weight'].numpy())
        go(f'degpres_{k}', src, dst[g.permutation(len(dst))], count)
        go(f'er_{k}', g.integers(0, N, len(src)), g.integers(0, N, len(src)), g.permutation(count))

    df = pd.DataFrame(rows); bio = df[df.graph == 'bio'].iloc[0]; summ = {}
    for end in ('comp', 'mean'):
        for fam in ('comp', 'degpres', 'er'):
            v = df[df.graph.str.match(fam + r'_\d+$')][end].values
            hi = ((v >= bio[end]).sum() + 1) / (len(v) + 1); lo = ((v <= bio[end]).sum() + 1) / (len(v) + 1)
            summ[f'{end}|{fam}'] = dict(n=int(len(v)), bio=float(bio[end]), null_mean=float(v.mean()), null_sd=float(v.std(ddof=1)), null_min=float(v.min()), null_max=float(v.max()),
                                        p_bio_better=float(hi), p_bio_worse=float(lo), p_two_sided=float(min(1.0, 2 * min(hi, lo))))
            if end == 'comp':
                print(f"  vs {fam:<8} null {v.mean():.4f} (sd {v.std(ddof=1):.4f})  fly {bio[end]:.4f}  P(fly better) {hi:.2f}  two-sided {min(1.0, 2 * min(hi, lo)):.2f}")
    split = {s: {'radiographs': int(len(D[s]['y'])), 'patients': int(len(np.unique(D[s]['pid']))), 'year_min': int(D[s]['year'].min()), 'year_max': int(D[s]['year'].max()),
                 'prevalence_composite': float(D[s]['y'][:, 2].mean())} for s in D}
    json.dump(dict(setting=dict(leak=A_, gain=G_, input_scale=B_), split=split, summary=summ, rows=rows), open(out, 'w'), indent=1)
    print(f"saved {out} | {(time.time() - t0) / 60:.0f} min")


if __name__ == '__main__':
    main()
