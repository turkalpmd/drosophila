"""
What the graph in the manuscript actually is, measured from the files rather than typed:

  * BANC neurons per super-class in the release metadata, and how many of each the 80,195-node graph holds
    (the builder kept every neuron of eleven super-classes and a random sample of two)
  * the 1,024 input neurons: out-degree, how many have no outgoing connection, how many reach the readout
  * hop profile from the input to the readout for the connectome and each null graph
  * the effective (pruned) graph each matched-comparison run trained on, recomputed with the trainer's own
    pruning routine and the run's own config

Writes reports/analysis/graph_composition.json.
"""
import json, re, sys
from pathlib import Path
import numpy as np, torch
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from paths import CONNECTOME, RUNS                                                            # noqa: E402
import graph_utils as G                                                                        # noqa: E402

NON_NEURON = ['glia', 'trachea', 'not_a_neuron', None]
FILES = {'banc80k': 'ultra_80k_connectome_cache.pt', 'random80k': 'random_80k_control_cache.pt'}
RUN_PATTERN = r'v2(r|rb|c|t|tb)_'          # matched comparison, matched-budget no graph, positive controls, temporal hold-out


def load(name):
    p = CONNECTOME / FILES[name] if name in FILES else CONNECTOME / 'nulls' / f'{name}.pt'
    return torch.load(p, map_location='cpu', weights_only=False)


def main():
    out = {}
    meta = feather.read_feather(CONNECTOME / 'banc_888_meta.feather', columns=['root_id', 'super_class'])
    neurons = meta[~meta.super_class.isin(NON_NEURON)]
    fly = load('banc80k'); sc = G.super_class_per_node(fly)
    in_release = neurons.super_class.value_counts().to_dict(); in_graph = dict(zip(*np.unique(sc, return_counts=True)))
    # the release metadata list some neurons more than once (same root_id); a neuron is counted once
    n_unique = int(neurons.root_id.nunique()); dup = neurons[neurons.root_id.duplicated(keep=False)]
    out['release'] = {'metadata_rows': int(len(meta)), 'annotated_neuron_rows': int(len(neurons)), 'annotated_neurons': n_unique,
                      'neurons_listed_more_than_once': int(dup.root_id.nunique()),
                      'neurons_listed_under_two_classes': int((dup.groupby('root_id').super_class.nunique() > 1).sum()),
                      'edge_table': 'banc_888_edgelist_simple_v3.feather', 'min_synapses_per_connection': 2}
    out['graph'] = {'nodes': int(fly['total_nodes']), 'edges': int(fly['edge_index'].size(1)),
                    'share_of_annotated_neurons': float(fly['total_nodes'] / n_unique),
                    'readout_neurons': int(len(G.readout_nodes(fly))),
                    'readout_descending_motor': int(len(set(fly['idx_descending']) | set(fly['idx_motor']))),
                    'readout_visceral': int(len(set(fly['idx_visceral'])))}
    out['super_classes'] = [{'super_class': k, 'in_release': int(v), 'in_graph': int(in_graph.get(k, 0)),
                             'fraction': float(in_graph.get(k, 0) / v)} for k, v in sorted(in_release.items(), key=lambda kv: -kv[1])]

    inputs = G.select_input_nodes(fly, 1024, 'idx_visual', verbose=False)
    src, dst = fly['edge_index'].numpy(); outdeg = np.bincount(src, minlength=fly['total_nodes'])
    prof = G.reachability_profile(fly, inputs, 6)
    import scipy.sparse as sp
    A = sp.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(fly['total_nodes'],) * 2)
    bwd = G._bfs_levels(A, G.readout_nodes(fly), fly['total_nodes'], 6)
    out['input_neurons'] = {'n': int(len(inputs)), 'super_classes': dict(zip(*[x.tolist() for x in np.unique(sc[inputs], return_counts=True)])),
                            'mean_out_degree': float(outdeg[inputs].mean()), 'no_outgoing_connection': int((outdeg[inputs] == 0).sum()),
                            'reach_readout_within_4_hops': int((bwd[inputs] <= 4).sum()), 'never_reach_readout_within_6_hops': int((bwd[inputs] > 6).sum())}

    # the first implementation wrote the tokens to node rows 0..1023 instead of the optic-lobe neurons
    rows = np.arange(1024); ro_set = set(G.readout_nodes(fly).tolist())
    out['first_implementation_input_rows'] = {'n': 1024, 'super_classes': dict(zip(*[x.tolist() for x in np.unique(sc[rows], return_counts=True)])),
                                              'optic_lobe': int((sc[rows] == 'optic_lobe_intrinsic').sum()), 'readout': int(sum(int(r) in ro_set for r in rows))}

    out['hop_profiles'] = {}
    for name in ['banc80k', 'comp_0', 'comp_1', 'comp_2', 'degpres_0', 'degpres_1', 'degpres_2', 'er_0', 'er_1', 'er_2', 'random80k',
                 'ctrl_thin30_0', 'ctrl_thin30_1', 'ctrl_thin10_0', 'ctrl_thin10_1', 'ctrl_thin03_0', 'ctrl_thin03_1', 'ctrl_cut']:
        if name not in FILES and not (CONNECTOME / 'nulls' / f'{name}.pt').exists(): continue
        c = load(name); inp = G.select_input_nodes(c, 1024, 'idx_visual', verbose=False)
        pr = G.reachability_profile(c, inp, 4)
        out['hop_profiles'][name] = {'edges': int(c['edge_index'].size(1)),
                                     'readout_fraction_by_hop': [r['readout_frac'] for r in pr],
                                     'node_fraction_by_hop': [r['nodes_frac'] for r in pr]}

    out['effective_graph_per_run'] = {}
    finished = sorted(d.name for d in RUNS.iterdir() if re.match(RUN_PATTERN, d.name) and (d / 'results.json').exists())
    for run in finished:
        cfg = json.load(open(RUNS / run / 'config.json'))
        if cfg['graph'] in (None, 'none'):
            out['effective_graph_per_run'][run] = {'graph': 'none', 'batch_size': cfg['batch_size'], 'max_epochs': cfg['epochs'], 'patience': cfg['patience'],
                                                   'temporal_holdout': bool(cfg.get('temporal_holdout')), 'parameters': json.load(open(RUNS / run / 'results.json'))['params']}
            continue
        c = load(cfg['graph'])
        inp = G.select_input_nodes(c, 1024, cfg['inject'], verbose=False)
        if cfg.get('prune'):
            pc, _ = G.prune_to_active_subgraph(c, inp, cfg['layers'], resting_state=not cfg['no_resting'], verbose=False)
            n, e = pc['total_nodes'], int(pc['edge_index'].size(1))
        else:
            n, e = c['total_nodes'], int(c['edge_index'].size(1))
        out['effective_graph_per_run'][run] = {'graph': cfg['graph'], 'inject': cfg['inject'], 'layers': cfg['layers'], 'pruned': bool(cfg.get('prune')),
                                               'per_neuron_embedding': not cfg['no_resting'], 'batch_size': cfg['batch_size'], 'max_epochs': cfg['epochs'],
                                               'patience': cfg['patience'], 'temporal_holdout': bool(cfg.get('temporal_holdout')), 'nodes_before': int(c['total_nodes']), 'edges_before': int(c['edge_index'].size(1)),
                                               'nodes': int(n), 'edges': e, 'parameters': json.load(open(RUNS / run / 'results.json'))['params']}
    json.dump(out, open(ROOT / 'reports/analysis/graph_composition.json', 'w'), indent=1)

    print(f"release: {out['release']['annotated_neurons']:,} annotated neurons | graph: {out['graph']['nodes']:,} nodes "
          f"({100 * out['graph']['share_of_annotated_neurons']:.1f}%), {out['graph']['edges']:,} edges")
    for r in out['super_classes']:
        print(f"  {r['super_class']:<32}{r['in_graph']:>7,} / {r['in_release']:>7,}  ({100 * r['fraction']:.1f}%)")
    print('input neurons:', out['input_neurons'])
    for k, v in out['hop_profiles'].items():
        print(f"  {k:<10} edges {v['edges']:>9,}  readout reached by hop 0-4: " + ' '.join(f"{100 * x:.1f}%" for x in v['readout_fraction_by_hop']))
    for k, v in out['effective_graph_per_run'].items():
        print(f"  {k:<16}", {a: b for a, b in v.items() if a in ('graph', 'nodes', 'edges', 'batch_size', 'max_epochs', 'patience', 'parameters')})


if __name__ == '__main__':
    main()
