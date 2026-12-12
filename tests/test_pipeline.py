"""Correctness tests for the v2 pipeline. Run: python3 tests/test_pipeline.py"""
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
from paths import CONNECTOME, METADATA                                  # noqa: E402
from graph_utils import prune_to_active_subgraph                        # noqa: E402
from model_v2 import EchoRegressionModel, derive_probs, SharedSparseGNN  # noqa: E402
import dataset_v2 as d2                                                 # noqa: E402
import pandas as pd                                                     # noqa: E402

FAILED = []


def check(name, cond, detail=''):
    print(('  PASS  ' if cond else '  FAIL  ') + name + (f'   {detail}' if detail else ''))
    if not cond:
        FAILED.append(name)


def test_no_patient_leakage():
    df = pd.read_csv(METADATA)
    tr, va, te = d2.patient_split(df)
    check('no patient leakage between splits',
          not (tr & va) and not (tr & te) and not (va & te),
          f'{len(tr)}/{len(va)}/{len(te)} patients')


def test_thresholds_reproduce_labels():
    df = pd.read_csv(METADATA)
    m = (df.sex == 'M').values
    t_iv = np.where(m, d2.THRESHOLDS['ivsd']['M'], d2.THRESHOLDS['ivsd']['F'])
    t_lp = np.where(m, d2.THRESHOLDS['lvpwd']['M'], d2.THRESHOLDS['lvpwd']['F'])
    t_ld = np.where(m, d2.THRESHOLDS['lvidd']['M'], d2.THRESHOLDS['lvidd']['F'])
    slvh = ((df.ivsd.values > t_iv) | (df.lvpwd.values > t_lp)).astype(int)
    dlv = (df.lvidd.values > t_ld).astype(int)
    check('guideline thresholds reproduce slvh', (slvh == df.slvh.values).mean() > 0.999,
          f'{100*(slvh == df.slvh.values).mean():.3f}%')
    check('guideline thresholds reproduce dlv', (dlv == df.dlv.values).mean() == 1.0)
    check('composite == slvh OR dlv',
          ((df.slvh.values | df.dlv.values) == df.composite_slvh_dlv.values).all())


def test_derived_probability_consistency():
    torch.manual_seed(0)
    mu, sigma, thr = torch.randn(512, 3), torch.rand(512, 3) + 0.2, torch.randn(512, 3)
    p, _ = derive_probs(mu, sigma, thr)
    check('P(composite) >= P(SLVH) and >= P(DLV) by construction',
          bool((p[:, 2] >= p[:, 0] - 1e-6).all() and (p[:, 2] >= p[:, 1] - 1e-6).all()))
    check('all derived probabilities in [0, 1]', bool((p >= 0).all() and (p <= 1).all()))
    hi = derive_probs(mu + 3.0, sigma, thr)[0]
    check('larger predicted measurement -> larger probability', bool((hi >= p - 1e-6).all()))


def test_shared_sparse_matches_sageconv():
    from torch_geometric.nn import SAGEConv
    torch.manual_seed(0)
    n, E, H = 400, 4000, 16
    ei = torch.randint(0, n, (2, E))
    ew = torch.rand(E) * 5
    gnn = SharedSparseGNN(n, ei, ew, H, 2, use_edge_weight=False).eval()
    conv = [SAGEConv(H, H) for _ in range(2)]
    for i in range(2):
        conv[i].lin_l.weight.data = gnn.lin_l[i].weight.data.clone()
        conv[i].lin_l.bias.data = gnn.lin_l[i].bias.data.clone()
        conv[i].lin_r.weight.data = gnn.lin_r[i].weight.data.clone()
    x = torch.randn(3, n, H)
    with torch.no_grad():
        ours = gnn(x)
        ref = x.reshape(-1, H)
        shift = torch.arange(3).repeat_interleave(E) * n
        big = torch.stack([ei[0].repeat(3) + shift, ei[1].repeat(3) + shift])
        import torch.nn.functional as FF
        for i in range(2):
            ref = gnn.norms[i](FF.silu(conv[i](ref, big)) + ref)
        ref = ref.view(3, n, H)
    diff = (ours - ref).abs().max().item()
    check('shared-sparse GNN == per-batch-replicated SAGEConv', diff < 1e-4, f'max|diff| = {diff:.2e}')


def test_pruning_preserves_output():
    c = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
    iv = sorted(set(c['idx_visual']))
    pruned, remap = prune_to_active_subgraph(c, iv, 3, resting_state=True, verbose=False)
    check('pruning keeps every input node', len(pruned['idx_visual']) == len(iv))
    check('pruning keeps every readout node',
          len(set(pruned['idx_descending']) | set(pruned['idx_motor']) | set(pruned['idx_visceral']))
          == len(set(c['idx_descending']) | set(c['idx_motor']) | set(c['idx_visceral'])))

    torch.manual_seed(0)
    full = EchoRegressionModel(encoder='cnn4', pretrained=False, hidden=16, circuit=c,
                               layers=3, inject='idx_visual').eval()
    torch.manual_seed(0)
    pru = EchoRegressionModel(encoder='cnn4', pretrained=False, hidden=16, circuit=pruned,
                              layers=3, inject='idx_visual').eval()
    # transplant the shared weights; the resting state must follow the node remap
    sd = {k: v.clone() for k, v in full.state_dict().items() if k != 'resting'}
    keep = np.where(remap >= 0)[0]
    rest = full.resting.data[torch.tensor(keep)][torch.argsort(torch.tensor(remap[keep]))]
    pru.load_state_dict({**sd, 'resting': rest}, strict=False)
    img, clin = torch.randn(2, 1, 224, 224), torch.randn(2, 2)
    with torch.no_grad():
        a, _ = full(img, clin)
        b, _ = pru(img, clin)
    diff = (a - b).abs().max().item()
    check('pruned graph gives the same output as the full graph', diff < 2e-3,
          f'max|diff| = {diff:.2e}')


def test_pruning_without_resting_state():
    """The matched comparison ran with zero-initialised neurons and four layers. There the forward
    condition of the pruning is only approximate (mean aggregation renormalises over fewer partners);
    this test measures how far the pruned model is from the full one."""
    from graph_utils import select_input_nodes
    c = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
    inp = select_input_nodes(c, 1024, 'idx_visual', verbose=False)
    pruned, remap = prune_to_active_subgraph(c, inp, 4, resting_state=False, verbose=False)
    kw = dict(encoder='cnn4', pretrained=False, hidden=16, layers=4, inject='idx_visual', resting_state=False)
    torch.manual_seed(0); full = EchoRegressionModel(circuit=c, input_nodes=inp, **kw).eval()
    torch.manual_seed(0); pru = EchoRegressionModel(circuit=pruned, input_nodes=remap[inp], **kw).eval()
    pru.load_state_dict(full.state_dict(), strict=False)
    img, clin = torch.randn(2, 1, 224, 224), torch.randn(2, 2)
    with torch.no_grad():
        a, _ = full(img, clin); b, _ = pru(img, clin)
    diff = (a - b).abs().max().item()
    check('pruning without a resting state stays close to the full graph (approximate, not exact)', diff < 0.25,
          f'max|diff| = {diff:.2e} in standardised units; {pruned["total_nodes"]:,} of {c["total_nodes"]:,} neurons kept')


def test_null_graphs():
    from graph_utils import select_input_nodes, readout_nodes, super_class_per_node
    fly = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
    n = fly['total_nodes']; fs_, fd_ = fly['edge_index'].numpy(); sc = super_class_per_node(fly)
    _, cid = np.unique(sc, return_inverse=True); nb = cid.max() + 1
    block = lambda s, d: np.bincount(cid[s] * nb + cid[d], minlength=nb * nb)
    for name in ('comp_0', 'degpres_0', 'er_0'):
        g = torch.load(CONNECTOME / 'nulls' / f'{name}.pt', map_location='cpu', weights_only=False)
        s, d = g['edge_index'].numpy()
        same_io = (np.array_equal(select_input_nodes(g, 1024, 'idx_visual', verbose=False), select_input_nodes(fly, 1024, 'idx_visual', verbose=False))
                   and np.array_equal(readout_nodes(g), readout_nodes(fly)))
        check(f'{name}: same neurons, input and readout as the connectome', g['total_nodes'] == n and same_io)
        check(f'{name}: connection count within 1.5% of the connectome', abs(len(s) / len(fs_) - 1) < 0.015, f'{len(s):,} vs {len(fs_):,}')
        check(f'{name}: no self-connections or duplicates', bool((s != d).all()) and len(np.unique(s.astype(np.int64) * n + d)) == len(s))
        if name != 'er_0':
            out_ok = (np.bincount(s, minlength=n) <= np.bincount(fs_, minlength=n)).all()
            in_ok = (np.bincount(d, minlength=n) <= np.bincount(fd_, minlength=n)).all()
            check(f'{name}: no neuron gains connections (degrees kept up to removed duplicates)', bool(out_ok and in_ok))
        if name == 'comp_0':
            b0, b1 = block(fs_, fd_), block(s, d)
            check('comp_0: class-to-class connection counts kept up to removed duplicates', bool((b1 <= b0).all() and b1.sum() / b0.sum() > 0.98))
        if name == 'degpres_0':
            b0, b1 = block(fs_, fd_), block(s, d)
            check('degpres_0: class-to-class plan is NOT kept', float(np.abs(b1 - b0).sum() / b0.sum()) > 0.2,
                  f'{100 * np.abs(b1 - b0).sum() / b0.sum():.0f}% of connections change block')


def test_input_neurons_are_optic_lobe():
    """The first trained model wrote the image onto neurons outside the optic lobe, 468 of them readout neurons.
    The input of every model since then must be optic-lobe intrinsic neurons that are not readout neurons."""
    from graph_utils import select_input_nodes, readout_nodes, super_class_per_node
    fly = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
    sel = select_input_nodes(fly, 1024, 'idx_visual', verbose=False); sc = np.asarray(super_class_per_node(fly))
    check('1,024 distinct input neurons', len(np.unique(sel)) == 1024)
    check('every input neuron is an optic-lobe intrinsic neuron', bool((sc[sel] == 'optic_lobe_intrinsic').all()),
          f"{int((sc[sel] == 'optic_lobe_intrinsic').sum())} of {len(sel)}")
    check('no input neuron is a readout neuron', not set(sel.tolist()) & set(np.asarray(readout_nodes(fly)).tolist()))


def test_statistics():
    import json
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, str(ROOT / 'scripts' / 'analysis'))
    import seed_sensitivity as S
    rng = np.random.default_rng(0); y = (rng.random(500) < 0.2).astype(int); p = np.round(rng.random(500) + 0.3 * y, 2)   # with ties
    check('rank-based AUROC matches scikit-learn, ties included', abs(S.auc(y, p) - roc_auc_score(y, p)) < 1e-12)
    check('verdict rule: equivalent / different / undetermined',
          (S.verdict(-0.008, 0.004), S.verdict(0.001, 0.02), S.verdict(-0.013, 0.009)) == ('equivalent', 'different', 'undetermined'))

    def bh(pv):
        pv = np.asarray(pv, float); m = len(pv); o = np.argsort(pv); adj = np.empty(m)
        adj[o] = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        return adj
    f = ROOT / 'reports' / 'analysis' / 'revision_stats.json'
    if f.exists():
        st = next(v for k, v in json.load(open(f)).items() if k.startswith('MATCHED'))
        for fam in ('primary', 'secondary'):
            stored = [r['p_BH'] for r in st[fam]]; ref = bh([r['p'] for r in st[fam]])
            check(f'{fam} contrasts: stored corrected P values are Benjamini-Hochberg over {len(stored)}', bool(np.allclose(stored, ref, atol=1e-9)))


def test_no_horizontal_flip():
    t = d2.build_transform(is_train=True)
    names = [type(s).__name__ for s in t.transforms]
    check('training augmentation contains no horizontal flip',
          not any('Flip' in n for n in names), ', '.join(names))


if __name__ == '__main__':
    print('v2 pipeline tests')
    for fn in [test_no_patient_leakage, test_thresholds_reproduce_labels,
               test_derived_probability_consistency, test_shared_sparse_matches_sageconv,
               test_pruning_preserves_output, test_pruning_without_resting_state,
               test_null_graphs, test_input_neurons_are_optic_lobe, test_statistics, test_no_horizontal_flip]:
        print(f'\n{fn.__name__}:')
        fn()
    print('\n' + ('ALL TESTS PASSED' if not FAILED else f'FAILED: {FAILED}'))
    sys.exit(1 if FAILED else 0)
