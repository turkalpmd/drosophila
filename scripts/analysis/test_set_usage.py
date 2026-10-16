"""
How often the 10,200-image test set has been scored, counted from the files (no number typed).

Trained networks: every run folder that holds test predictions, grouped by kind, plus the first-implementation
models scored on the same images. Reservoir readouts: every (graph, setting[, training subset]) evaluation in
the reservoir result files.

Writes reports/analysis/test_set_usage.json.
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; RUNS = ROOT / 'runs'; AN = ROOT / 'reports' / 'analysis'
KINDS = [('matched comparison (end to end)', r'v2r_'), ('no graph at the matched budget (end to end)', r'v2rb_'), ('positive controls (end to end)', r'v2c_'),
         ('first round and ablations (end to end)', r'v2_'),
         ('frozen-feature graph probes', r'probe_'), ('frozen-feature graph-free heads', r'head_')]


def main():
    out = {'trained_networks': {}, 'reservoir_readouts': {}}
    runs = sorted(d.name for d in RUNS.iterdir() if (d / 'test_preds.npz').exists() and not re.match(r'v2t', d.name))     # the temporal hold-out is a different test set
    temporal = sorted(d.name for d in RUNS.iterdir() if (d / 'test_preds.npz').exists() and re.match(r'v2t', d.name))
    for label, prefix in KINDS:
        names = [r for r in runs if re.match(prefix, r)]
        out['trained_networks'][label] = {'n': len(names), 'runs': names}
    other = [r for r in runs if not any(re.match(p, r) for _, p in KINDS)]
    if other: out['trained_networks']['other'] = {'n': len(other), 'runs': other}
    v1 = list(json.load(open(AN / 'test_prediction_evaluation.json'))['models'])
    out['trained_networks']['first implementation, same test images'] = {'n': len(v1), 'runs': v1}
    out['trained_networks_total'] = sum(v['n'] for v in out['trained_networks'].values())
    out['end_to_end_total'] = sum(v['n'] for k, v in out['trained_networks'].items() if 'end to end' in k or 'first implementation' in k)

    first = json.load(open(AN / 'reservoir_retinotopic_input.json'))
    out['reservoir_readouts']['first analysis (per-graph settings)'] = sum(len(r['every']) if r.get('every') else 1 for r in first)
    out['reservoir_readouts']['revision, one fixed setting'] = len(json.load(open(AN / 'reservoir_revision.json'))['rows'])
    lc = AN / 'reservoir_learning_curve.json'
    if lc.exists():
        d = json.load(open(lc))
        if isinstance(d, dict):
            reps = d['repeats_below_full']
            out['reservoir_readouts']['learning curve (post hoc)'] = sum(1 if r['fraction'] == 1.0 else reps for r in d['rows'])
    out['reservoir_readouts_total'] = sum(out['reservoir_readouts'].values())
    rt = AN / 'reservoir_temporal.json'
    out['temporal_holdout'] = {'trained_networks': {'n': len(temporal), 'runs': temporal}, 'reservoir_readouts': len(json.load(open(rt))['rows']) if rt.exists() else 0}
    json.dump(out, open(AN / 'test_set_usage.json', 'w'), indent=1)
    for k, v in out['trained_networks'].items(): print(f"  {v['n']:>4}  {k}")
    print(f"  {out['trained_networks_total']:>4}  trained networks scored on the test set ({out['end_to_end_total']} end to end)")
    for k, v in out['reservoir_readouts'].items(): print(f"  {v:>4}  reservoir readouts: {k}")
    print(f"  {out['reservoir_readouts_total']:>4}  reservoir readouts in total")
    print('  temporal hold-out:', out['temporal_holdout']['trained_networks']['n'], 'networks,', out['temporal_holdout']['reservoir_readouts'], 'reservoir readouts')


if __name__ == '__main__':
    main()
