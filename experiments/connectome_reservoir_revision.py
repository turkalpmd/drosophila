#!/usr/bin/env python3
"""
Reservoir analysis for the revision, exactly as fixed in
manuscript/analysis_plan/revision_analysis_plan_2026-09-19.md: ONE setting for every graph
(gain 6, input scale 0.3, no leak, 8 steps, snapshots at 4 and 8), 99 draws per
null family, exact rank-based P values, an assay-sensitivity control (local vs
scattered receptive fields) and two sign-convention sensitivity runs.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import pyarrow.feather as feather
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'experiments'))
from paths import CONNECTOME, REPORTS
from graph_utils import retinotopic_input_nodes, readout_nodes, super_class_per_node, compartment_preserving_shuffle
import connectome_reservoir as R

A_, G_, B_ = 1.0, 6.0, 0.3            # fixed in the analysis plan; never revisited
N_DRAWS = 99
dev = R.dev


def transmitter_per_node(N):
    dm = feather.read_feather(CONNECTOME / 'banc_888_meta.feather', columns=['root_id', 'super_class', 'neurotransmitter_predicted'])
    dfn = dm[~dm.super_class.isin(['glia', 'trachea', 'not_a_neuron', None])].reset_index(drop=True)
    mand = ['central_brain_intrinsic', 'ventral_nerve_cord_intrinsic', 'visceral_circulatory', 'ascending_visceral_circulatory',
            'descending', 'motor', 'sensory_ascending', 'ascending', 'sensory_descending', 'visual_projection', 'visual_centrifugal']
    ids = dfn[dfn.super_class.isin(mand)].root_id.tolist(); np.random.seed(42)
    ids += list(np.random.choice(dfn[dfn.super_class == 'optic_lobe_intrinsic'].root_id.tolist(), 15000, replace=False))
    ids += list(np.random.choice(dfn[dfn.super_class == 'sensory'].root_id.tolist(), 8000, replace=False))
    order = list(dict.fromkeys(ids)); assert len(order) == N
    return dfn.set_index('root_id').loc[order].neurotransmitter_predicted.values


def evaluate(name, src, dst, count, sign, inp, ro, N, D):
    W = R.build_W(src, dst, count, sign, N)
    F = {s: R.reservoir_features(W, inp, ro, D[s]['px'], A_, G_, B_, N) for s in ('train', 'val', 'test')}
    v, t = R.ridge_eval(F['train'], F['val'], F['test'], D)
    return dict(graph=name, val=v, slvh=t[0], dlv=t[1], comp=t[2], mean=float(np.mean(t)))


def main():
    D = {s: R.load_split(s) for s in ('train', 'val', 'test')}
    c = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False); N = c['total_nodes']
    src, dst = c['edge_index'].numpy(); count = c['edge_weight'].numpy()
    ann = torch.load(CONNECTOME / 'bio_annotations.pt', map_location='cpu', weights_only=False)
    cls = ann['node_attr']['nt_sign'].numpy(); sgn = np.array([1.0, -1.0, 0.5, 0.5])[cls]
    inp_np = retinotopic_input_nodes(c, scramble=False, verbose=False); inp = torch.tensor(inp_np, device=dev)
    ro_np = readout_nodes(c); ro = torch.tensor(ro_np, device=dev); sc = super_class_per_node(c)
    out = REPORTS / 'analysis' / 'reservoir_revision.json'; rows = []; t0 = time.time()

    def go(name, s, d, w, sign=sgn):
        r = evaluate(name, s, d, w, sign, inp, ro, N, D); rows.append(r)
        if len(rows) % 10 == 1 or not name.split('_')[-1].isdigit():
            print(f"  [{len(rows):3d}] {name:<22} comp {r['comp']:.4f} mean {r['mean']:.4f} | {time.time()-t0:.0f}s", flush=True)
        json.dump(rows, open(out, 'w'))

    go('bio', src, dst, count)
    # sign-convention sensitivity
    nt = transmitter_per_node(N); glu = (nt == 'glutamate')
    s2 = sgn.copy(); s2[glu] = 1.0; go('bio_glutamate_excitatory', src, dst, count, s2)
    go('bio_modulatory_zero', src, dst, count, np.array([1.0, -1.0, 0.0, 0.0])[cls])
    go('bio_unsigned', src, dst, count, np.ones(N))
    go('bio_signshuf', src, dst, count, sgn[np.random.default_rng(7).permutation(N)])
    # assay-sensitivity control: local vs scattered receptive fields, same roles, same edge count, same signs
    rng = np.random.default_rng(11); sign_pc = np.ones(N); sign_pc[inp_np] = rng.choice([-1.0, 1.0], size=len(inp_np))
    rr = rng.integers(2, 30, len(ro_np)); cc = rng.integers(2, 30, len(ro_np))
    loc_s, loc_d, sca_s, sca_d = [], [], [], []
    for k, r_node in enumerate(ro_np):
        patch = [(rr[k] + i) * 32 + (cc[k] + j) for i in range(-2, 3) for j in range(-2, 3)]
        loc_s += list(inp_np[patch]); loc_d += [r_node] * 25
        sca_s += list(inp_np[rng.choice(1024, 25, replace=False)]); sca_d += [r_node] * 25
    go('control_local_rf', np.array(loc_s), np.array(loc_d), np.ones(len(loc_s)), sign_pc)
    go('control_scattered_rf', np.array(sca_s), np.array(sca_d), np.ones(len(sca_s)), sign_pc)
    # 99 draws per null family
    for k in range(N_DRAWS):
        g = np.random.default_rng(9000 + k)
        cs = compartment_preserving_shuffle(c, sc, seed=9000 + k, verbose=False); e = cs['edge_index'].numpy()
        go(f'comp_{k}', e[0], e[1], cs['edge_weight'].numpy())
        go(f'degpres_{k}', src, dst[g.permutation(len(dst))], count)
        go(f'er_{k}', g.integers(0, N, len(src)), g.integers(0, N, len(src)), g.permutation(count))

    df = pd.DataFrame(rows); bio = df[df.graph == 'bio'].iloc[0]
    print("\n=== fixed setting g=6, b=0.3; patient-level AUROC; exact rank-based P (99 draws) ===")
    summ = {}
    for end in ('comp', 'mean'):
        for fam in ('comp', 'degpres', 'er'):
            v = df[df.graph.str.match(fam + r'_\d+$')][end].values
            hi = ((v >= bio[end]).sum() + 1) / (len(v) + 1); lo = ((v <= bio[end]).sum() + 1) / (len(v) + 1)
            summ[f'{end}|{fam}'] = dict(n=len(v), bio=float(bio[end]), null_mean=float(v.mean()), null_sd=float(v.std(ddof=1)),
                                        null_min=float(v.min()), null_max=float(v.max()), p_bio_better=float(hi), p_bio_worse=float(lo),
                                        p_two_sided=float(min(1.0, 2 * min(hi, lo))))
            print(f"  endpoint {end:<4} vs {fam:<8} n={len(v)}  null {v.mean():.4f} (sd {v.std(ddof=1):.4f}; {v.min():.4f}-{v.max():.4f})  "
                  f"fly {bio[end]:.4f}  P(fly better) {hi:.2f}  P(fly worse) {lo:.2f}  two-sided {min(1.0, 2*min(hi, lo)):.2f}")
    for g_ in ('bio_glutamate_excitatory', 'bio_modulatory_zero', 'bio_unsigned', 'bio_signshuf', 'control_local_rf', 'control_scattered_rf'):
        r = df[df.graph == g_].iloc[0]; print(f"  {g_:<26} comp {r['comp']:.4f} mean {r['mean']:.4f}")
    json.dump(dict(setting=dict(leak=A_, gain=G_, input_scale=B_), summary=summ, rows=rows), open(out, 'w'), indent=1)
    print(f"saved {out} | {(time.time()-t0)/60:.0f} min")


if __name__ == '__main__':
    main()
