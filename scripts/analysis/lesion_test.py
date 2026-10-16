"""
Inference-time lesion: does the trained graph model's function depend on the
wiring it was trained with?

Take the trained v2_dn121_banc checkpoint and score the test set with the
adjacency swapped for (a) the degree-preserving random graph, (b) an
Erdos-Renyi graph with the same edge count, (c) no propagation at all (identity).
No retraining. If (a) barely hurts, the learned weights are not exploiting
anything specific about the fly wiring.
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT/'src'))
from paths import CONNECTOME, RUNS
from model_v2 import EchoRegressionModel, derive_probs, SharedSparseGNN
from graph_utils import select_input_nodes
from dataset_v2 import get_dataloaders_v2
import pandas as pd

dev = torch.device('cuda')
run = RUNS/'v2_dn121_banc'; cfg = json.load(open(run/'config.json'))
bio = torch.load(CONNECTOME/'ultra_80k_connectome_cache.pt', map_location='cpu', weights_only=False)
rnd = torch.load(CONNECTOME/'random_80k_control_cache.pt', map_location='cpu', weights_only=False)
N, E = bio['total_nodes'], bio['edge_index'].size(1)
inp = select_input_nodes(bio, 1024, cfg['inject'], verbose=False)

model = EchoRegressionModel(encoder=cfg['encoder'], pretrained=False, hidden=cfg['hidden'], clin_dim=2,
                            circuit=bio, layers=cfg['layers'], inject=cfg['inject'],
                            sigma_floor=cfg['sigma_floor'], input_nodes=inp).to(dev)
model.load_state_dict(torch.load(run/'best.pt', map_location=dev, weights_only=False)['model']); model.eval()
(_, _, tl), _, _ = get_dataloaders_v2(batch_size=32, num_workers=4, seed=0)

def swap_graph(edge_index, edge_weight):
    g = SharedSparseGNN(N, edge_index, edge_weight, cfg['hidden'], cfg['layers'], True)
    model.gnn.A_crow, model.gnn.A_col, model.gnn.A_val = (g.A_crow.to(dev), g.A_col.to(dev), g.A_val.to(dev))

@torch.no_grad()
def score():
    P, Y, PID = [], [], []
    for img, clin, cont, yb, thr, meta in tl:
        mu, sg = model(img.to(dev), clin.to(dev))
        P.append(derive_probs(mu, sg, thr.to(dev))[0].cpu().numpy()); Y.append(yb.numpy()); PID.append(meta[:, 0].numpy())
    P, Y, PID = np.vstack(P), np.vstack(Y), np.concatenate(PID)
    out = []
    for i in range(3):
        d = pd.DataFrame({'p': PID, 'y': Y[:, i], 's': P[:, i]}).groupby('p').agg(y=('y', 'max'), s=('s', 'mean'))
        out.append(roc_auc_score(d.y, d.s))
    return out

rng = np.random.default_rng(0)
er_src = torch.tensor(rng.integers(0, N, E)); er_dst = torch.tensor(rng.integers(0, N, E))
eye = torch.arange(N)
conds = [('trained wiring (BANC)', bio['edge_index'], bio['edge_weight']),
         ('BANC topology, uniform weights', bio['edge_index'], torch.ones(E)),
         ('degree-preserving random', rnd['edge_index'], rnd['edge_weight']),
         ('degree-preserving, uniform weights', rnd['edge_index'], torch.ones(E)),
         ('Erdos-Renyi, same edge count', torch.stack([er_src, er_dst]), torch.ones(E)),
         ('identity (no propagation)', torch.stack([eye, eye]), torch.ones(N))]
res = {}
print(f"{'adjacency at inference':<32}{'SLVH':>8}{'DLV':>8}{'COMP':>8}{'mean':>8}")
for name, ei, ew in conds:
    swap_graph(ei, ew); s = score(); res[name] = s
    print(f"{name:<32}{s[0]:>8.4f}{s[1]:>8.4f}{s[2]:>8.4f}{np.mean(s):>8.4f}")
json.dump(res, open(ROOT/'reports/analysis/lesion_test.json', 'w'), indent=2)
