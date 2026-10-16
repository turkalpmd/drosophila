#!/usr/bin/env python3
"""
Assay-sensitivity control for the topology test.

Every graph arm on the frozen features lands in 0.810-0.816. That is only an
informative null if the frozen features have headroom that a better spatial
readout CAN reach. This trains graph-free heads of increasing spatial capacity
on the same cached 7x7x1024 maps, same loss, same evaluation:

  meanpool   global average pool -> MLP              (what the no-graph arm does)
  attnpool   learned attention over the 49 positions
  conv       two 3x3 conv blocks over the 7x7 map, then pool
  tfm        2-layer transformer encoder over the 49 tokens

If conv / tfm beat meanpool clearly, spatial structure in the features is
exploitable and the graph arms simply failed to exploit it. If they all tie,
the features are saturated and no topology could have shown an effect here.
"""
import argparse, json, sys, time, random
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'experiments'))
from paths import RUNS
from model_v2 import combined_loss, derive_probs
from train_graph_probe import Cached, evaluate, FEAT, BIN
from torch.utils.data import DataLoader

class Head(nn.Module):
    def __init__(self, kind, H=128, sigma_floor=0.15):
        super().__init__(); self.kind, self.sigma_floor = kind, sigma_floor
        self.proj = nn.Conv2d(1024, H, 1)
        if kind == 'attnpool':
            self.score = nn.Sequential(nn.Linear(H, H//2), nn.Tanh(), nn.Linear(H//2, 1))
        elif kind == 'conv':
            self.conv = nn.Sequential(nn.Conv2d(H, H, 3, padding=1), nn.BatchNorm2d(H), nn.SiLU(),
                                      nn.Conv2d(H, H, 3, padding=1), nn.BatchNorm2d(H), nn.SiLU())
        elif kind == 'tfm':
            self.pos = nn.Parameter(torch.zeros(1, 49, H)); nn.init.normal_(self.pos, std=0.02)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, 4, 2*H, dropout=0.1, batch_first=True, norm_first=True), 2)
        self.post = nn.Sequential(nn.Linear(H, H), nn.LayerNorm(H), nn.SiLU())
        self.clin = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.trunk = nn.Sequential(nn.Linear(H+64, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.2))
        self.mu = nn.Linear(256, 3); self.ls = nn.Linear(256, 3); nn.init.constant_(self.ls.bias, np.log(0.8))
    def forward(self, f, c):
        x = self.proj(f)
        if self.kind == 'meanpool': v = x.mean((2, 3))
        elif self.kind == 'conv': v = self.conv(x).mean((2, 3))
        else:
            t = x.flatten(2).transpose(1, 2)
            if self.kind == 'tfm': t = self.enc(t + self.pos); v = t.mean(1)
            else: v = (torch.softmax(self.score(t), 1) * t).sum(1)
        z = self.trunk(torch.cat([self.post(v), self.clin(c)], 1))
        return self.mu(z), F.softplus(self.ls(z)) + self.sigma_floor

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--kind', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=5); ap.add_argument('--lr', type=float, default=1e-3); a = ap.parse_args()
    name = f'head_{a.kind}_s{a.seed}'; out = RUNS/name; out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda')
    m = Head(a.kind).to(dev); g = torch.Generator(); g.manual_seed(a.seed)
    kw = dict(num_workers=4, pin_memory=True, persistent_workers=True)
    tr = DataLoader(Cached('train'), batch_size=64, shuffle=True, drop_last=True, generator=g, **kw)
    va = DataLoader(Cached('val'), batch_size=128, **kw); te = DataLoader(Cached('test'), batch_size=128, **kw)
    st = json.load(open(FEAT/'meta.json'))['stats']; pw = torch.tensor([st['pos_weight'][b] for b in BIN], device=dev).sqrt()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs*len(tr), pct_start=0.15)
    ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998))
    best, t0 = -1, time.time()
    for ep in range(1, a.epochs+1):
        m.train()
        for f, c, ct, y, t, _ in tr:
            f, c, ct, y, t = (x.to(dev, non_blocking=True) for x in (f, c, ct, y, t))
            opt.zero_grad(set_to_none=True); mu, sg = m(f, c); loss, _ = combined_loss(mu, sg, t, ct, y, 0.3, pw)
            loss.backward(); opt.step()
            if sch.last_epoch + 1 < sch.total_steps: sch.step()
            ema.update_parameters(m)
        vm, *_ = evaluate(ema.module, va, dev); sel = vm['composite_slvh_dlv']['auroc_patient']
        if sel > best: best = sel; torch.save(ema.module.state_dict(), out/'best.pt')
    m.load_state_dict(torch.load(out/'best.pt', map_location=dev)); tm, P, Y, M = evaluate(m, te, dev)
    np.savez(out/'test_preds.npz', patient=M[:, 0], y=Y, p=P, meta=M)
    json.dump({'run': name, 'kind': a.kind, 'params': sum(p.numel() for p in m.parameters()), 'best_val': best,
               'test': tm, 'total_min': (time.time()-t0)/60}, open(out/'results.json', 'w'), indent=2)
    print(f"[{name}] params {sum(p.numel() for p in m.parameters()):,} | TEST patient mean {tm['mean_auroc_patient']:.4f} | "
          f"SLVH {tm['slvh']['auroc_patient']:.4f} DLV {tm['dlv']['auroc_patient']:.4f} COMP {tm['composite_slvh_dlv']['auroc_patient']:.4f} "
          f"| val {best:.4f} | {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == '__main__': main()
