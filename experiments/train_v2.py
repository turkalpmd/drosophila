#!/usr/bin/env python3
"""
Single entry point for every v2 experiment.

    python3 experiments/train_v2.py --run-name densenet_nograph --encoder densenet121
    python3 experiments/train_v2.py --run-name banc_graph --graph banc80k --encoder densenet121

Everything that made the old runs unreproducible is fixed here: seeds are set,
the config and git hash are written next to the weights, `last.pt` allows a
resume, early stopping watches the metric that is actually reported, and both
validation and test predictions are saved with patient ids so that any later
analysis needs no second forward pass.
"""
from __future__ import annotations

import argparse, json, os, random, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
from paths import RUNS, CONNECTOME                                    # noqa: E402
from dataset_v2 import get_dataloaders_v2, BIN_COLS                   # noqa: E402
from graph_utils import prune_to_active_subgraph, select_input_nodes, retinotopic_input_nodes  # noqa: E402
from model_v2 import EchoRegressionModel, combined_loss, derive_probs  # noqa: E402


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def load_circuit(name):
    if name in (None, 'none'):
        return None
    files = {'banc80k': 'ultra_80k_connectome_cache.pt',
             'random80k': 'random_80k_control_cache.pt'}
    path = CONNECTOME / files[name] if name in files else CONNECTOME / 'nulls' / f'{name}.pt'
    if not path.exists():                      # comp_k / degpres_k / er_k live under nulls/
        raise ValueError(f'unknown graph {name}')
    c = torch.load(path, map_location='cpu', weights_only=False)
    print(f"Graph {name}: {c['total_nodes']:,} nodes / {c['edge_index'].size(1):,} edges")
    return c


def patient_auc(pid, y, p, how='mean'):
    d = pd.DataFrame({'pid': pid, 'y': y, 'p': p}).groupby('pid').agg(y=('y', 'max'), p=('p', how))
    return float(roc_auc_score(d.y, d.p)) if 0 < d.y.sum() < len(d) else float('nan')


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    P, Y, M, MU, SG = [], [], [], [], []
    for img, clin, cont, ybin, thrz, meta in loader:
        img, clin, thrz = img.to(device, non_blocking=True), clin.to(device), thrz.to(device)
        mu, sigma = model(img, clin)
        probs, _ = derive_probs(mu, sigma, thrz)
        P.append(probs.float().cpu().numpy()); Y.append(ybin.numpy()); M.append(meta.numpy())
        MU.append(mu.float().cpu().numpy())
        # the binary-head ablation has no variance to report
        SG.append(sigma.float().cpu().numpy() if sigma is not None
                  else np.full_like(MU[-1], np.nan))
    return (np.vstack(P), np.vstack(Y), np.vstack(M), np.vstack(MU), np.vstack(SG))


def metrics(P, Y, M, tag=''):
    pid = M[:, 0]
    out = {}
    for i, c in enumerate(BIN_COLS):
        out[c] = {
            'auroc_image': float(roc_auc_score(Y[:, i], P[:, i])),
            'auprc_image': float(average_precision_score(Y[:, i], P[:, i])),
            'auroc_patient': patient_auc(pid, Y[:, i], P[:, i]),
            'brier': float(brier_score_loss(Y[:, i], np.clip(P[:, i], 0, 1))),
            'mean_pred': float(P[:, i].mean()), 'prevalence': float(Y[:, i].mean()),
        }
    out['mean_auroc_image'] = float(np.mean([out[c]['auroc_image'] for c in BIN_COLS]))
    out['mean_auroc_patient'] = float(np.mean([out[c]['auroc_patient'] for c in BIN_COLS]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--encoder', default='densenet121', choices=['densenet121', 'resnet18', 'cnn4'])
    ap.add_argument('--no-pretrained', action='store_true')
    ap.add_argument('--graph', default='none', help="none | banc80k | random80k | comp_k | degpres_k | er_k")
    ap.add_argument('--inject', default='idx_visual',
                    choices=['idx_visual', 'rows', 'best_optic', 'retinotopic', 'scrambled'],
                    help="'best_optic' picks the optic-lobe neurons that are actually "
                         "wired to the readout instead of the builder's arbitrary first 1,024")
    ap.add_argument('--readout', default='mean', choices=['mean', 'attention'])
    ap.add_argument('--encoder-skip', action='store_true')
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--no-edge-weight', action='store_true')
    ap.add_argument('--graph-checkpoint', action='store_true')
    ap.add_argument('--no-resting', action='store_true',
                    help='zero-initialise non-input nodes instead of a learned per-node '
                         'embedding (removes ~10M parameters; pruning is then approximate, see tests)')
    ap.add_argument('--prune', action='store_true',
                    help='drop nodes/edges that cannot reach the readout in --layers hops '
                         '(output-equivalent with a resting state, approximate without: tests/test_pipeline.py)')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-2)
    ap.add_argument('--head', default='regression', choices=['regression', 'binary'],
                    help="'binary' reproduces the old three-independent-logit head")
    ap.add_argument('--lambda-bce', type=float, default=0.3)
    ap.add_argument('--sigma-floor', type=float, default=0.15)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--no-clahe', action='store_true')
    ap.add_argument('--temporal-holdout', action='store_true')
    ap.add_argument('--num-samples', type=int, default=None)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = RUNS / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print('=' * 78)
    print(f"RUN {args.run_name} | encoder={args.encoder} graph={args.graph} seed={args.seed}")
    print('=' * 78)

    (train_loader, val_loader, test_loader), stats, _ = get_dataloaders_v2(
        batch_size=args.batch_size, num_workers=args.workers, clahe=not args.no_clahe,
        seed=args.seed, temporal_holdout=args.temporal_holdout, num_samples=args.num_samples)

    circuit = load_circuit(args.graph)
    input_nodes = None
    if circuit is not None:
        if args.inject in ('retinotopic', 'scrambled'):
            input_nodes = retinotopic_input_nodes(circuit, grid=32, num_layers=args.layers,
                                                  seed=args.seed, scramble=(args.inject == 'scrambled'))
        else:
            input_nodes = select_input_nodes(circuit, 1024, args.inject)
        if args.prune:
            circuit, remap = prune_to_active_subgraph(circuit, input_nodes, args.layers,
                                                      resting_state=not args.no_resting)
            input_nodes = remap[input_nodes]
    model = EchoRegressionModel(
        encoder=args.encoder, pretrained=not args.no_pretrained, hidden=args.hidden,
        clin_dim=2, circuit=circuit, layers=args.layers,
        use_edge_weight=not args.no_edge_weight, graph_checkpoint=args.graph_checkpoint,
        inject=args.inject, sigma_floor=args.sigma_floor, amp_dtype=torch.bfloat16,
        resting_state=not args.no_resting, head=args.head, input_nodes=input_nodes,
        readout=args.readout, encoder_skip=args.encoder_skip).to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_par:,}")

    pos_w = torch.tensor([stats['pos_weight'][c] for c in BIN_COLS], device=device)
    if args.head == 'regression':
        pos_w = pos_w.sqrt()      # the NLL already handles imbalance; a full weight over-shoots
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.epochs * steps,
                                                pct_start=0.1, div_factor=10, final_div_factor=100)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema))

    best, bad, start_epoch, history = -1.0, 0, 1, []
    if args.resume and (out_dir / 'last.pt').exists():
        ck = torch.load(out_dir / 'last.pt', map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched']); ema.load_state_dict(ck['ema'])
        best, start_epoch, history = ck['best'], ck['epoch'] + 1, ck['history']
        bad = ck.get('bad', 0)
        print(f"Resumed from epoch {ck['epoch']} (best {best:.4f}, "
              f"{bad} epoch(s) without improvement)")

    json.dump({**vars(args), 'git': git_hash(), 'params': n_par, 'train_stats': stats},
              open(out_dir / 'config.json', 'w'), indent=2, default=str)

    t_all = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        run_loss = torch.zeros((), device=device)
        n_seen = 0
        t0 = time.time()
        for step, (img, clin, cont, ybin, thrz, meta) in enumerate(train_loader):
            img = img.to(device, non_blocking=True); clin = clin.to(device, non_blocking=True)
            cont = cont.to(device, non_blocking=True); ybin = ybin.to(device, non_blocking=True)
            thrz = thrz.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            mu, sigma = model(img, clin)
            loss, _ = combined_loss(mu, sigma, thrz, cont, ybin, args.lambda_bce, pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            # OneCycleLR counts the step its constructor performs, so a resumed run
            # can overrun total_steps by one and raise; the LR at that point is
            # already at its floor, so clamping is exact rather than approximate.
            if sched.last_epoch + 1 < sched.total_steps:
                sched.step()
            ema.update_parameters(model)
            run_loss += loss.detach() * img.size(0); n_seen += img.size(0)
            if (step + 1) % 200 == 0:
                print(f"  ep{epoch:02d} [{step+1:>5}/{steps}] loss {loss.item():.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e}", flush=True)

        train_loss = (run_loss / max(1, n_seen)).item()
        P, Y, M, MU, SG = evaluate(ema.module, val_loader, device)
        vm = metrics(P, Y, M)
        sel = vm['composite_slvh_dlv']['auroc_patient']
        dt = time.time() - t0
        print(f"--- epoch {epoch:02d} ({dt/60:.1f} min) loss {train_loss:.4f} | "
              f"val patient AUROC  SLVH {vm['slvh']['auroc_patient']:.4f}  "
              f"DLV {vm['dlv']['auroc_patient']:.4f}  COMP {sel:.4f}  "
              f"| image-level mean {vm['mean_auroc_image']:.4f}", flush=True)
        history.append({'epoch': epoch, 'train_loss': train_loss, 'epoch_sec': dt, 'val': vm})

        stop = False
        if sel > best + 1e-4:
            best, bad = sel, 0
            torch.save({'epoch': epoch, 'model': ema.module.state_dict(),
                        'val_metrics': vm, 'config': vars(args)}, out_dir / 'best.pt')
            np.savez(out_dir / 'val_preds.npz', patient=M[:, 0], y=Y, p=P, mu=MU, sigma=SG)
            print(f"    new best (val patient composite AUROC {best:.4f})")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"    early stop: no improvement for {args.patience} epochs")
                stop = True
        # written after `best`/`bad` are updated, otherwise a resume restarts with a
        # stale best (and would overwrite best.pt with a worse model) and a reset
        # patience counter
        torch.save({'epoch': epoch, 'model': model.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'ema': ema.state_dict(),
                    'best': best, 'bad': bad, 'history': history}, out_dir / 'last.pt')
        json.dump(history, open(out_dir / 'history.json', 'w'), indent=2)
        if stop:
            break

    # ---- test with the best weights, plus isotonic calibration fitted on val ----
    ck = torch.load(out_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    vP, vY, vM, _, _ = evaluate(model, val_loader, device)
    tP, tY, tM, tMU, tSG = evaluate(model, test_loader, device)
    tm = metrics(tP, tY, tM)

    cal = np.zeros_like(tP)
    for i in range(3):
        iso = IsotonicRegression(out_of_bounds='clip').fit(vP[:, i], vY[:, i])
        cal[:, i] = iso.predict(tP[:, i])
    tm_cal = {c: {'brier': float(brier_score_loss(tY[:, i], np.clip(cal[:, i], 0, 1))),
                  'mean_pred': float(cal[:, i].mean())} for i, c in enumerate(BIN_COLS)}

    np.savez(out_dir / 'test_preds.npz', patient=tM[:, 0], y=tY, p=tP, p_cal=cal,
             mu=tMU, sigma=tSG, meta=tM)
    results = {'run': args.run_name, 'config': vars(args), 'git': git_hash(),
               'params': n_par, 'best_val_patient_composite_auroc': best,
               'total_min': (time.time() - t_all) / 60, 'test': tm,
               'test_calibrated': tm_cal, 'history': history}
    json.dump(results, open(out_dir / 'results.json', 'w'), indent=2, default=str)

    print('\n' + '=' * 78)
    print(f"TEST — {args.run_name}")
    for c in BIN_COLS:
        m = tm[c]
        print(f"  {c:20s} image {m['auroc_image']:.4f} | patient {m['auroc_patient']:.4f} "
              f"| AUPRC {m['auprc_image']:.4f} | Brier {m['brier']:.4f} -> {tm_cal[c]['brier']:.4f} cal")
    print(f"  MEAN image {tm['mean_auroc_image']:.4f} | MEAN patient {tm['mean_auroc_patient']:.4f}")
    print(f"  total {results['total_min']:.1f} min -> {out_dir}")
    print('=' * 78)


if __name__ == '__main__':
    main()
