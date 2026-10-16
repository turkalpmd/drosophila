"""
Connectome surgery: lossless pruning, null models and diagnostics.

`prune_to_active_subgraph` removes every node and edge that cannot influence the
output of an L-layer network.

The criterion depends on whether non-input nodes start from zero or from a
learned resting state:

  * `resting_state=True` (what this model does): every node carries a non-zero
    learned embedding, so ANY node that reaches a readout node within L-l hops
    feeds the output at layer l, whether or not the image ever reaches it. Only
    the backward condition applies: keep edge (u -> v) iff v reaches a readout
    node in <= L-1 hops.
  * `resting_state=False` (zero-initialised interior): the forward condition
    applies as well, keep (u -> v) at layer l iff u is <= l-1 hops from an input
    AND v is <= L-l hops from a readout.

Using the forward condition on a model that has a resting state silently changes
the output — tests/test_pipeline.py catches it (max|diff| 7.8e-02). The audit in
improvement_plan.md v2 made exactly that mistake, on top of seeding the search
from `idx_visual` when the trained checkpoint injects at rows 0..1023.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch


def _bfs_levels(adj, seeds, n, max_hops):
    lvl = np.full(n, 255, np.uint8)
    lvl[seeds] = 0
    seen = np.zeros(n, bool); seen[seeds] = True
    frontier = seen.copy()
    for h in range(1, max_hops + 1):
        nxt = ((adj @ frontier.astype(np.int8)) > 0) & ~seen
        if not nxt.any():
            break
        seen |= nxt; lvl[nxt] = h; frontier = nxt
    return lvl


def readout_nodes(circuit):
    return np.array(sorted(set(circuit['idx_descending']) | set(circuit['idx_motor'])
                           | set(circuit['idx_visceral'])), dtype=np.int64)


def prune_to_active_subgraph(circuit, input_nodes, num_layers, resting_state=True,
                             verbose=True):
    """Return a circuit dict restricted to the nodes/edges that can affect the
    output, plus the index map old->new. Output-equivalent, not approximate."""
    n = circuit['total_nodes']
    src, dst = circuit['edge_index'].numpy()
    w = circuit['edge_weight'].numpy()
    inputs = np.asarray(sorted(set(int(i) for i in input_nodes)), dtype=np.int64)
    outs = readout_nodes(circuit)

    A = sp.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n))
    bwd = _bfs_levels(A, outs, n, num_layers)          # hops to the readout

    if resting_state:
        # every node holds a learned embedding, so its source needs no reachability
        useful = bwd[dst] <= num_layers - 1
    else:
        fwd = _bfs_levels(A.T, inputs, n, num_layers)  # hops from the image
        useful = np.zeros(len(src), bool)
        for l in range(1, num_layers + 1):
            useful |= (fwd[src] <= l - 1) & (bwd[dst] <= num_layers - l)

    keep = np.unique(np.concatenate([src[useful], dst[useful], inputs, outs]))
    remap = -np.ones(n, np.int64); remap[keep] = np.arange(len(keep))

    out = dict(circuit)
    out['total_nodes'] = int(len(keep))
    out['edge_index'] = torch.tensor(np.stack([remap[src[useful]], remap[dst[useful]]]),
                                     dtype=torch.long)
    out['edge_weight'] = torch.tensor(w[useful], dtype=torch.float)
    for key in ('idx_visual', 'idx_central', 'idx_vnc', 'idx_visceral',
                'idx_descending', 'idx_motor', 'idx_sensory'):
        if key in circuit:
            old = np.asarray(sorted(set(int(i) for i in circuit[key])), dtype=np.int64)
            out[key] = remap[old[remap[old] >= 0]].tolist()
    um = torch.from_numpy(useful)
    if 'edge_attr' in circuit:            # per-edge annotations follow the edge mask
        out['edge_attr'] = {k: torch.as_tensor(v)[um] for k, v in circuit['edge_attr'].items()}
    if 'node_attr' in circuit:            # per-node annotations follow the kept nodes
        kt = torch.from_numpy(keep)
        out['node_attr'] = {k: torch.as_tensor(v)[kt] for k, v in circuit['node_attr'].items()}
    out['pruned'] = {'num_layers': num_layers, 'resting_state': bool(resting_state),
                     'nodes_before': n, 'edges_before': len(src),
                     'nodes_after': int(len(keep)), 'edges_after': int(useful.sum())}
    if verbose:
        print(f"Pruned to the {num_layers}-layer active subgraph: "
              f"{len(keep):,}/{n:,} nodes ({100*len(keep)/n:.1f}%), "
              f"{useful.sum():,}/{len(src):,} edges ({100*useful.mean():.1f}%)")
    return out, remap


def compartment_preserving_shuffle(circuit, super_class_of_node, seed=0, verbose=True):
    """Null model that keeps the compartment-level wiring diagram but destroys
    neuron-level specificity: edges are permuted only WITHIN their
    (source super-class, target super-class) block.

    The degree-preserving shuffle already in the repo does not do this — it
    produces a small-world graph that reaches 90% of the readout in 2 hops
    versus 21% for the real connectome, so "random >= biological" there could
    just mean "shorter paths win". This control holds the hop profile fixed."""
    rng = np.random.default_rng(seed)
    src, dst = (a.copy() for a in circuit['edge_index'].numpy())
    w = circuit['edge_weight'].numpy().copy()

    classes, class_id = np.unique(super_class_of_node, return_inverse=True)
    block = class_id[src].astype(np.int64) * len(classes) + class_id[dst]
    order = np.argsort(block, kind='stable')
    bounds = np.flatnonzero(np.r_[True, np.diff(block[order]) != 0, True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        perm = rng.permutation(len(idx))
        dst[idx] = dst[idx][perm]
        w[idx] = w[idx][perm]

    keep = src != dst
    src, dst, w = src[keep], dst[keep], w[keep]
    key = src.astype(np.int64) * circuit['total_nodes'] + dst
    _, first = np.unique(key, return_index=True)
    first.sort()

    out = dict(circuit)
    out['edge_index'] = torch.tensor(np.stack([src[first], dst[first]]), dtype=torch.long)
    out['edge_weight'] = torch.tensor(w[first], dtype=torch.float)
    out['topology_type'] = 'compartment_preserving_random'
    out['random_seed'] = seed
    if verbose:
        print(f"Compartment-preserving shuffle: {len(first):,} edges "
              f"(from {circuit['edge_index'].size(1):,}), {len(classes)} super-classes")
    return out


def reachability_profile(circuit, input_nodes, max_hops=6):
    """Hop-by-hop coverage of the graph and of the readout hub — the diagnostic
    that exposed both the input-wiring bug and the flawed random control."""
    n = circuit['total_nodes']
    src, dst = circuit['edge_index'].numpy()
    A = sp.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n))
    outs = readout_nodes(circuit)
    lvl = _bfs_levels(A.T, np.asarray(sorted(set(int(i) for i in input_nodes))), n, max_hops)
    return [{'hop': h, 'nodes': int((lvl <= h).sum()), 'nodes_frac': float((lvl <= h).mean()),
             'readout': int((lvl[outs] <= h).sum()), 'readout_frac': float((lvl[outs] <= h).mean())}
            for h in range(max_hops + 1)]


# ----------------------------------------------------------------------------- input selection
_OPTIC_CACHE = {}


def optic_pool_indices(circuit, meta_path=None):
    """Graph indices of every optic-lobe neuron, not just the 1,024 the builder
    happened to take first. Re-derives the builder's node ordering."""
    key = int(circuit['total_nodes'])
    if key in _OPTIC_CACHE:
        return _OPTIC_CACHE[key]
    import pyarrow.feather as feather
    from paths import CONNECTOME
    dm = feather.read_feather(meta_path or (CONNECTOME / 'banc_888_meta.feather'),
                              columns=['root_id', 'super_class'])
    dfn = dm[~dm.super_class.isin(['glia', 'trachea', 'not_a_neuron', None])].reset_index(drop=True)
    mand = ['central_brain_intrinsic', 'ventral_nerve_cord_intrinsic', 'visceral_circulatory',
            'ascending_visceral_circulatory', 'descending', 'motor', 'sensory_ascending',
            'ascending', 'sensory_descending', 'visual_projection', 'visual_centrifugal']
    ids = dfn[dfn.super_class.isin(mand)].root_id.tolist()
    np.random.seed(42)                                   # the builder's seed
    optic = list(np.random.choice(dfn[dfn.super_class == 'optic_lobe_intrinsic'].root_id.tolist(),
                                  15000, replace=False))
    sensory = list(np.random.choice(dfn[dfn.super_class == 'sensory'].root_id.tolist(),
                                    8000, replace=False))
    order = list(dict.fromkeys(ids + optic + sensory))
    pos = {v: i for i, v in enumerate(order)}
    out = np.array([pos[o] for o in optic if o in pos], dtype=np.int64)
    _OPTIC_CACHE[key] = out
    return out


def select_input_nodes(circuit, n_inputs=1024, strategy='idx_visual', verbose=True):
    """Choose which nodes receive the image tokens.

    'idx_visual'  the builder's arbitrary first 1,024 optic neurons. Measured on
                  the 80k graph: mean out-degree 6.5, 135 of them have NO outgoing
                  synapse at all (their image token is discarded), 138 can never
                  reach a readout node, and only 883/1,024 reach one within 4 hops.
    'rows'        nodes 0..n-1, i.e. what the shipped checkpoint silently did.
    'best_optic'  among all 15,000 optic-lobe neurons in the graph, the n with the
                  shortest path to the readout, ties broken by out-degree. Measured:
                  mean out-degree 22.6, no dead nodes, all 1,024 reach the readout
                  within 2 hops.
    """
    n = circuit['total_nodes']
    if strategy == 'rows':
        sel = np.arange(n_inputs, dtype=np.int64)
    elif strategy == 'idx_visual':
        sel = np.asarray(sorted(set(int(i) for i in circuit['idx_visual'])), dtype=np.int64)[:n_inputs]
    elif strategy == 'best_optic':
        pool = optic_pool_indices(circuit)
        src, dst = circuit['edge_index'].numpy()
        A = sp.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n))
        bwd = _bfs_levels(A, readout_nodes(circuit), n, 6)
        outdeg = np.bincount(src, minlength=n)
        sel = pool[np.lexsort((-outdeg[pool], bwd[pool]))[:n_inputs]]
        sel = np.sort(sel)
    else:
        raise ValueError(strategy)
    if verbose:
        src, _ = circuit['edge_index'].numpy()
        outdeg = np.bincount(src, minlength=n)
        print(f"Input nodes ({strategy}): {len(sel):,} | mean out-degree {outdeg[sel].mean():.1f} "
              f"| with no outgoing synapse: {int((outdeg[sel] == 0).sum())}")
    return sel


def super_class_per_node(circuit):
    """super_class label for every node in the builder's ordering (cached)."""
    key = ('sc', int(circuit['total_nodes']))
    if key in _OPTIC_CACHE:
        return _OPTIC_CACHE[key]
    import pyarrow.feather as feather
    from paths import CONNECTOME
    dm = feather.read_feather(CONNECTOME / 'banc_888_meta.feather', columns=['root_id', 'super_class'])
    dfn = dm[~dm.super_class.isin(['glia', 'trachea', 'not_a_neuron', None])].reset_index(drop=True)
    mand = ['central_brain_intrinsic', 'ventral_nerve_cord_intrinsic', 'visceral_circulatory',
            'ascending_visceral_circulatory', 'descending', 'motor', 'sensory_ascending',
            'ascending', 'sensory_descending', 'visual_projection', 'visual_centrifugal']
    ids = dfn[dfn.super_class.isin(mand)].root_id.tolist()
    np.random.seed(42)
    ids += list(np.random.choice(dfn[dfn.super_class == 'optic_lobe_intrinsic'].root_id.tolist(), 15000, replace=False))
    ids += list(np.random.choice(dfn[dfn.super_class == 'sensory'].root_id.tolist(), 8000, replace=False))
    order = list(dict.fromkeys(ids))
    sc = dict(zip(dfn.root_id, dfn.super_class))
    out = np.array([sc[i] for i in order])
    _OPTIC_CACHE[key] = out
    return out


def _optic_positions(circuit):
    """(pool indices, xyz nm, side) for optic-lobe neurons that have a soma position."""
    import pyarrow.feather as feather
    from paths import CONNECTOME
    pool = optic_pool_indices(circuit)
    dm = feather.read_feather(CONNECTOME / 'banc_888_meta.feather',
                              columns=['root_id', 'super_class', 'side', 'root_position_nm'])
    dfn = dm[~dm.super_class.isin(['glia', 'trachea', 'not_a_neuron', None])].reset_index(drop=True)
    mand = ['central_brain_intrinsic', 'ventral_nerve_cord_intrinsic', 'visceral_circulatory',
            'ascending_visceral_circulatory', 'descending', 'motor', 'sensory_ascending',
            'ascending', 'sensory_descending', 'visual_projection', 'visual_centrifugal']
    ids = dfn[dfn.super_class.isin(mand)].root_id.tolist()
    np.random.seed(42)
    ids += list(np.random.choice(dfn[dfn.super_class == 'optic_lobe_intrinsic'].root_id.tolist(), 15000, replace=False))
    ids += list(np.random.choice(dfn[dfn.super_class == 'sensory'].root_id.tolist(), 8000, replace=False))
    order = list(dict.fromkeys(ids))
    d = dfn.set_index('root_id').loc[order].reset_index().iloc[pool]
    ok = d.root_position_nm.notna().values & d.side.isin(['left', 'right']).values
    xyz = np.array([[float(x) for x in s_.split(',')] for s_ in d.root_position_nm[ok]])
    return pool[ok], xyz, d.side.values[ok]


def retinotopic_input_nodes(circuit, grid=32, num_layers=4, seed=0, scramble=False, verbose=True):
    """Assign the grid x grid image tokens to optic-lobe neurons by soma position.

    The builder's default hands token (r, c) to whichever optic neuron happens to
    sit at the c-th sorted index, so neighbouring pixels land on unrelated
    neurons: the retina is scrambled, and any retinotopic structure in the wiring
    is unusable by construction. Here the left half of the image goes to the left
    optic lobe and the right half to the right, and within each lobe a
    grid/2 x grid sheet of cells is matched greedily to the nearest neuron in the
    lobe's own 2-D principal plane (optic-lobe somata form a curved sheet whose
    first two principal axes track retinotopic position). Only neurons with an
    outgoing synapse that reach the readout within `num_layers` hops are eligible.

    Returns an int array of length grid*grid: entry i is the neuron for token i,
    token i being grid position (i // grid, i % grid). `scramble=True` returns the
    same neuron set in a seeded random order: the exact control.
    """
    n = circuit['total_nodes']; src, dst = circuit['edge_index'].numpy()
    A = sp.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n))
    bwd = _bfs_levels(A, readout_nodes(circuit), n, num_layers)
    outdeg = np.bincount(src, minlength=n)
    pool, xyz, side = _optic_positions(circuit)
    elig = (outdeg[pool] > 0) & (bwd[pool] <= num_layers)
    pool, xyz, side = pool[elig], xyz[elig], side[elig]
    half = grid // 2
    assign = np.full(grid * grid, -1, dtype=np.int64)
    for lobe, cols in (('left', range(0, half)), ('right', range(half, grid))):
        m = side == lobe
        P = xyz[m] - xyz[m].mean(0)
        U, S, Vt = np.linalg.svd(P, full_matrices=False)
        uv = U[:, :2] * S[:2]                                  # coordinates in the sheet's plane
        uv = (uv - uv.min(0)) / (uv.max(0) - uv.min(0) + 1e-9)   # -> [0, 1]^2
        cand = pool[m]; used = np.zeros(len(cand), bool)
        # target cell centres: rows over PC2, columns over PC1 within this half-image
        cells = [(r, c) for r in range(grid) for c in cols]
        centres = np.array([[(c - cols[0] + 0.5) / half, (r + 0.5) / grid] for r, c in cells])
        # greedy nearest-unused, processed in an order that spreads the load
        from scipy.spatial import cKDTree
        tree = cKDTree(uv)
        for (r, c), ctr in zip(cells, centres):
            k = 8
            while True:
                dists, idx = tree.query(ctr, k=min(k, len(cand)))
                idx = np.atleast_1d(idx); free = idx[~used[idx]]
                if len(free) or k >= len(cand):
                    break
                k *= 4
            j = free[0] if len(free) else int(np.argmin(np.where(used, np.inf, ((uv - ctr) ** 2).sum(1))))
            used[j] = True; assign[r * grid + c] = cand[j]
    assert (assign >= 0).all()
    if scramble:
        assign = assign[np.random.default_rng(seed).permutation(len(assign))]
    if verbose:
        # smoothness: 3-D distance between neurons of horizontally adjacent tokens vs random token pairs
        posmap = {int(p_): x for p_, x in zip(pool, xyz)}
        P = np.array([posmap[int(a)] for a in assign]).reshape(grid, grid, 3)
        adj = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=-1); adj = adj[:, :half - 1].mean()  # within a lobe
        rnd = np.linalg.norm(P.reshape(-1, 3)[np.random.default_rng(1).permutation(grid * grid)] - P.reshape(-1, 3), axis=-1).mean()
        print(f"retinotopic assignment ({'scrambled' if scramble else 'ordered'}): {len(np.unique(assign))} distinct "
              f"neurons, eligible pool {len(pool):,}; adjacent-token soma distance {adj/1000:.0f} um vs random "
              f"{rnd/1000:.0f} um; mean out-degree {outdeg[assign].mean():.1f}")
    return assign
