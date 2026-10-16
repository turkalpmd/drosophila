"""
Connectome diagnostics behind figure 3: how far the image signal actually travels,
how well the input nodes are wired, and how quickly each wiring reaches the readout.

Writes reports/analysis/graph_diagnostics.json.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from paths import CONNECTOME, RUNS                                    # noqa: E402
from graph_utils import select_input_nodes, readout_nodes             # noqa: E402
from model_v2 import EchoRegressionModel                              # noqa: E402
from dataset_v2 import get_dataloaders_v2                             # noqa: E402

out = {}
circuit = torch.load(CONNECTOME / 'ultra_80k_connectome_cache.pt', map_location='cpu',
                     weights_only=False)
N = circuit['total_nodes']
src, dst = circuit['edge_index'].numpy()
A = sp.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(N, N))
ro = readout_nodes(circuit)
outdeg = np.bincount(src, minlength=N)
out['n_nodes'], out['n_edges'], out['n_readout'] = int(N), int(len(src)), int(len(ro))

# ---- input-node wiring, per strategy ----
sel = {s: select_input_nodes(circuit, 1024, s, verbose=False)
       for s in ('idx_visual', 'best_optic', 'rows')}
out['input_nodes'] = {s: {'mean_outdeg': float(outdeg[v].mean()),
                          'dead': int((outdeg[v] == 0).sum())} for s, v in sel.items()}


def reached(seed, L=4):
    f = np.zeros(N, bool); f[seed] = True; seen = f.copy(); res = []
    for _ in range(L):
        nxt = ((A.T @ f.astype(np.int8)) > 0) & ~seen
        seen |= nxt; f = nxt
        res.append(int(seen[ro].sum()))
    return res


out['readout_reached'] = {s: reached(v) for s, v in sel.items()}

# ---- image-induced deviation through the trained graph model ----
run = RUNS / ('v2_banc_full' if (RUNS / 'v2_banc_full/best.pt').exists() else 'v2_dn121_banc')
cfg = json.load(open(run / 'config.json'))
dev_t = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
inp = select_input_nodes(circuit, 1024, cfg['inject'], verbose=False)
model = EchoRegressionModel(
    encoder=cfg['encoder'], pretrained=False, hidden=cfg['hidden'], clin_dim=2, circuit=circuit,
    layers=cfg['layers'], inject=cfg['inject'], sigma_floor=cfg['sigma_floor'],
    input_nodes=inp, readout=cfg.get('readout', 'mean'),
    encoder_skip=cfg.get('encoder_skip', False)).to(dev_t)
model.load_state_dict(torch.load(run / 'best.pt', map_location=dev_t,
                                 weights_only=False)['model'])
model.eval()
(_, _, tl), _, _ = get_dataloaders_v2(batch_size=1, num_workers=2, seed=0)


@torch.no_grad()
def states(img, clin, blank):
    f = model.encoder(torch.zeros_like(img) if blank else img)
    t = F.interpolate(model.token_proj(f), size=(model.token_grid, model.token_grid),
                      mode='bilinear', align_corners=False)
    t = t.flatten(2).permute(0, 2, 1)[:, :model.n_tokens, :]
    nodes = (model.resting.unsqueeze(0).clone() if model.resting_state
             else torch.zeros(1, model.n_nodes, model.hidden, device=t.device))
    nodes[:, model.input_nodes, :] = t
    g = model.gnn; B, n, H = nodes.shape
    h = nodes.permute(1, 0, 2).reshape(n, B * H)
    S = [h.clone()]
    for i in range(len(g.lin_l)):
        h = g._layer(h, i, B, H); S.append(h.clone())
    return torch.stack(S)


groups = {'optic': np.array(sorted(set(circuit['idx_visual']))),
          'central': np.array(sorted(set(circuit['idx_central']))),
          'vnc': np.array(sorted(set(circuit['idx_vnc']))),
          'visceral': np.array(sorted(set(circuit['idx_visceral']))),
          'readout': ro}
acc = {k: [] for k in groups}
n_cases = 16
for i in range(n_cases):                     # average over cases, not a single anecdote
    img, clin, *_ = tl.dataset[i * 137 % len(tl.dataset)]
    a = states(img[None].to(dev_t), clin[None].to(dev_t), False)
    b = states(img[None].to(dev_t), clin[None].to(dev_t), True)
    d = torch.norm(a - b, dim=-1).cpu().numpy()
    for k, v in groups.items():
        acc[k].append(d[:, v].mean(1))
out['deviation_by_compartment'] = {k: np.mean(v, 0).tolist() for k, v in acc.items()}
out['deviation_n_cases'] = n_cases
out['deviation_run'] = run.name

p = ROOT / 'reports/analysis/graph_diagnostics.json'
p.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(p, 'w'), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != 'deviation_by_compartment'}, indent=1))
print('deviation_by_compartment (layer 0..L):')
for k, v in out['deviation_by_compartment'].items():
    print(f'  {k:9s} ' + ' '.join(f'{x:8.4f}' for x in v))
print(f'\nSaved {p}')
