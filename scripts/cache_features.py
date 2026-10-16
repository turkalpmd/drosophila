"""
Freeze the no-graph DenseNet-121 and cache its 7x7x1024 feature map for every
radiograph, so that graph-only training never touches the CNN or the JPEGs.

Why the no-graph encoder: it was never trained with any graph, so its features
are graph-agnostic. Whatever a graph then adds must come from the graph.
(Freezing the bio-graph model's own encoder would hand the biological arm
features co-adapted to its wiring.)

fp16, memory-mapped .npy per split. ~7 GB total.
"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT/'src'))
from paths import RUNS, DATA
from model_v2 import EchoRegressionModel
from dataset_v2 import get_dataloaders_v2

dev = torch.device('cuda'); out = DATA/'features_dn121_nograph'; out.mkdir(exist_ok=True)
cfg = json.load(open(RUNS/'v2_dn121_nograph/config.json'))
m = EchoRegressionModel(encoder=cfg['encoder'], pretrained=False, hidden=cfg['hidden'], clin_dim=2).to(dev)
m.load_state_dict(torch.load(RUNS/'v2_dn121_nograph/best.pt', map_location=dev, weights_only=False)['model']); m.eval()
loaders, stats, dfs = get_dataloaders_v2(batch_size=64, num_workers=8, seed=0)
# eval transforms for every split: the cache must be deterministic
from dataset_v2 import CheXchoNetV2
from torch.utils.data import DataLoader
for name, df in zip(['train', 'val', 'test'], dfs):
    ds = CheXchoNetV2(df, stats, is_train=False, clahe=True)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8, pin_memory=True)
    n = len(ds); feats = np.lib.format.open_memmap(out/f'{name}_feats.npy', mode='w+', dtype=np.float16, shape=(n, 1024, 7, 7))
    clin = np.zeros((n, 2), np.float32); cont = np.zeros((n, 3), np.float32); ybin = np.zeros((n, 3), np.float32)
    thr = np.zeros((n, 3), np.float32); meta = np.zeros((n, 7), np.int64); i = 0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for img, c, ct, yb, t, mt in dl:
            f = m.encoder(img.to(dev, non_blocking=True)).float().cpu().numpy().astype(np.float16)
            b = len(f); feats[i:i+b] = f; clin[i:i+b] = c; cont[i:i+b] = ct; ybin[i:i+b] = yb; thr[i:i+b] = t; meta[i:i+b] = mt; i += b
    feats.flush(); np.savez(out/f'{name}_labels.npz', clin=clin, cont=cont, ybin=ybin, thr=thr, meta=meta)
    print(f'  {name}: {n:,} x 1024x7x7 fp16 -> {out/f"{name}_feats.npy"} ({n*1024*49*2/2**30:.1f} GB)')
json.dump({'encoder_run': 'v2_dn121_nograph', 'stats': stats}, open(out/'meta.json', 'w'), indent=2, default=str)
print('done')
