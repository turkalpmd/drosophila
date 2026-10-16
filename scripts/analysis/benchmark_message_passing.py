"""
GPU micro-benchmark: current per-batch graph replication (PyG SAGEConv on a
B-times replicated edge_index) vs. a shared sparse-matrix formulation in which
the graph is stored once and the batch lives in the feature axis.

Also computes the "useful" 4-layer subgraph (edges on a visual->readout path)
and benchmarks message passing on it.

Measures forward+backward time per sample and peak GPU memory for the GNN part
only (the CNN encoder is identical in all variants and is excluded).

Output: reports/analysis/message_passing_benchmark.json
"""
import os, json, time, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, 'data/connectome/banc/ultra_80k_connectome_cache.pt')
OUT = os.path.join(ROOT, 'reports/analysis/message_passing_benchmark.json')
os.makedirs(os.path.dirname(OUT), exist_ok=True)

dev = torch.device('cuda')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

circuit = torch.load(CACHE, map_location='cpu', weights_only=False)
N = circuit['total_nodes']
ei = circuit['edge_index']
ew = circuit['edge_weight']
E = ei.size(1)
readout = sorted(set(circuit['idx_descending']) | set(circuit['idx_motor']) | set(circuit['idx_visceral']))
visual = list(circuit['idx_visual'])
print(f"Graph: N={N:,} E={E:,} visual={len(visual)} readout={len(readout)}")

# ------------------------------------------------------------------ pruning to the useful subgraph
def useful_edge_mask(src, dst, num_layers):
    A = sp.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(N, N))
    def bfs(seed, mat, L):
        lvl = np.full(N, 255, np.uint8); lvl[seed] = 0
        seen = np.zeros(N, bool); seen[seed] = True; f = seen.copy()
        for h in range(1, L + 1):
            nxt = ((mat @ f.astype(np.int8)) > 0) & ~seen
            seen |= nxt; lvl[nxt] = h; f = nxt
            if not nxt.any(): break
        return lvl
    fl = bfs(visual, A.T, num_layers)      # forward distance from visual (follow src->dst)
    bl = bfs(readout, A, num_layers)       # backward distance to readout
    useful = np.zeros(len(src), bool)
    for l in range(1, num_layers + 1):
        useful |= (fl[src] <= l - 1) & (bl[dst] <= num_layers - l)
    return useful, fl, bl

src_np, dst_np = ei.numpy()
prune = {}
for L in (4, 6):
    mask, fl, bl = useful_edge_mask(src_np, dst_np, L)
    keep_nodes = np.unique(np.concatenate([src_np[mask], dst_np[mask], np.array(visual), np.array(readout)]))
    prune[L] = {'useful_edges': int(mask.sum()), 'useful_nodes': int(len(keep_nodes)),
                'visual_tokens_reaching_readout': int((bl[visual] <= L).sum())}
    print(f"L={L}: useful edges {mask.sum():,}/{E:,} ({100*mask.mean():.1f}%), nodes {len(keep_nodes):,}")
mask4, _, _ = useful_edge_mask(src_np, dst_np, 4)

def make_subgraph(mask):
    keep = np.unique(np.concatenate([src_np[mask], dst_np[mask], np.array(visual), np.array(readout)]))
    remap = -np.ones(N, np.int64); remap[keep] = np.arange(len(keep))
    s, d = remap[src_np[mask]], remap[dst_np[mask]]
    return len(keep), torch.tensor(np.stack([s, d])), ew[torch.from_numpy(mask)]

# ------------------------------------------------------------------ models
class SageReplicated(nn.Module):
    """Exactly what ultra_2026_multimodal_model.py does: replicate edges B times."""
    def __init__(self, n, edge_index, H, L):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.n = n; self.register_buffer('ei', edge_index)
        self.convs = nn.ModuleList([SAGEConv(H, H) for _ in range(L)])
        self.norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(L)])
        self.cache = {}
    def forward(self, x):  # x: (B, n, H)
        B, n, H = x.shape
        if B not in self.cache:
            shift = torch.arange(B, device=x.device).repeat_interleave(self.ei.size(1)) * n
            self.cache[B] = torch.stack([self.ei[0].repeat(B) + shift, self.ei[1].repeat(B) + shift])
        e = self.cache[B]
        h = x.reshape(-1, H)
        for c, nrm in zip(self.convs, self.norms):
            h = nrm(F.silu(c(h, e)) + h)
        return h.view(B, n, H)

class SageShared(nn.Module):
    """Same math (mean aggregation + root weight) with ONE shared sparse matrix.
    Batch is carried in the feature axis: X (n, B*H)."""
    def __init__(self, n, edge_index, edge_weight, H, L, weighted=True, layout='csr'):
        super().__init__()
        src, dst = edge_index
        w = torch.log1p(edge_weight) if weighted else torch.ones_like(edge_weight)
        deg = torch.zeros(n).index_add_(0, dst, w)
        vals = w / deg[dst].clamp(min=1e-6)
        A = torch.sparse_coo_tensor(torch.stack([dst, src]), vals, (n, n)).coalesce()
        if layout == 'csr':
            A = A.to_sparse_csr()
        self.A = A  # moved manually (sparse buffers + .to() are fine but keep explicit)
        self.n = n
        self.lin_l = nn.ModuleList([nn.Linear(H, H) for _ in range(L)])
        self.lin_r = nn.ModuleList([nn.Linear(H, H, bias=False) for _ in range(L)])
        self.norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(L)])
    def to(self, *a, **k):
        self.A = self.A.to(*a, **k); return super().to(*a, **k)
    def forward(self, x):  # x: (B, n, H)
        B, n, H = x.shape
        h = x.permute(1, 0, 2).reshape(n, B * H)
        for ll, lr, nrm in zip(self.lin_l, self.lin_r, self.norms):
            agg = torch.sparse.mm(self.A, h)                       # (n, B*H)  one pass over E edges
            out = ll(agg.view(n, B, H)) + lr(h.view(n, B, H))      # SAGEConv: lin_l(mean_j x_j) + lin_r(x_i)
            h = nrm(F.silu(out) + h.view(n, B, H)).reshape(n, B * H)
        return h.view(n, B, H).permute(1, 0, 2)

# ------------------------------------------------------------------ timing
def bench(model, n, B, H, iters=5, warm=2, dtype=None):
    x = torch.randn(B, n, H, device=dev, requires_grad=True)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    def step():
        ctx = torch.autocast('cuda', dtype=dtype) if dtype else torch.no_grad.__class__  # placeholder
        if dtype:
            with torch.autocast('cuda', dtype=dtype):
                out = model(x)
        else:
            out = model(x)
        out.float().mean().backward()
    for _ in range(warm): step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters): step()
    torch.cuda.synchronize(); dt = (time.time() - t0) / iters
    return dt, torch.cuda.max_memory_allocated() / 2**30

results = {'graph': {'N': N, 'E': E}, 'pruning': prune, 'runs': []}
configs = [
    # name, impl, graph, H, L, B, dtype
    ('current: SAGEConv replicated, H256 L6 B2',      'rep',    'full',  256, 6, 2,  None),
    ('shared sparse (fp32/TF32), H256 L6 B2',         'shared', 'full',  256, 6, 2,  None),
    ('shared sparse (fp32/TF32), H256 L6 B8',         'shared', 'full',  256, 6, 8,  None),
    ('shared sparse (fp32/TF32), H256 L6 B16',        'shared', 'full',  256, 6, 16, None),
    ('shared sparse (fp32/TF32), H128 L4 B32',        'shared', 'full',  128, 4, 32, None),
    ('shared sparse + pruned L4 graph, H128 L4 B32',  'shared', 'p4',    128, 4, 32, None),
    ('shared sparse + pruned L4 graph, H256 L4 B32',  'shared', 'p4',    256, 4, 32, None),
    ('shared sparse + pruned L4 graph, H128 L4 B64',  'shared', 'p4',    128, 4, 64, None),
    ('shared sparse + pruned L4, bf16 autocast, H128 L4 B32', 'shared', 'p4', 128, 4, 32, torch.bfloat16),
]
n4, ei4, ew4 = make_subgraph(mask4)
for name, impl, g, H, L, B, dtype in configs:
    n, e, w = (N, ei, ew) if g == 'full' else (n4, ei4, ew4)
    try:
        torch.cuda.empty_cache()
        m = (SageReplicated(n, e, H, L) if impl == 'rep' else SageShared(n, e, w, H, L)).to(dev)
        dt, mem = bench(m, n, B, H, dtype=dtype)
        r = {'config': name, 'nodes': n, 'edges': int(e.size(1)), 'H': H, 'L': L, 'B': B,
             'sec_per_step': dt, 'ms_per_sample': 1000 * dt / B, 'peak_gpu_gb': mem,
             'edge_messages_per_sample': int(e.size(1)) * L * (B if impl == 'rep' else 1) / B}
        print(f"{name:58s} {1000*dt/B:8.1f} ms/sample  {mem:5.1f} GB")
    except Exception as ex:  # OOM etc.
        r = {'config': name, 'error': str(ex)[:200]}
        print(f"{name:58s} FAILED: {str(ex)[:120]}")
    results['runs'].append(r)
    del m; torch.cuda.empty_cache()

# numerical equivalence check (unweighted shared == replicated SAGEConv mean aggregation)
torch.manual_seed(0)
H, L = 32, 2
rep = SageReplicated(N, ei, H, L).to(dev).eval()
sh = SageShared(N, ei, ew, H, L, weighted=False).to(dev).eval()
for i in range(L):
    sh.lin_l[i].weight.data.copy_(rep.convs[i].lin_l.weight.data); sh.lin_l[i].bias.data.copy_(rep.convs[i].lin_l.bias.data)
    sh.lin_r[i].weight.data.copy_(rep.convs[i].lin_r.weight.data)
x = torch.randn(2, N, H, device=dev)
with torch.no_grad():
    d = (rep(x) - sh(x)).abs().max().item()
results['equivalence_max_abs_diff_unweighted'] = d
print(f"Equivalence check (shared sparse vs SAGEConv, unweighted): max|diff| = {d:.2e}")

json.dump(results, open(OUT, 'w'), indent=2)
print(f"Saved: {OUT}")
