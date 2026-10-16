"""
Authentic 2026 MaleCNS/BANC Multimodal Training Pipeline
Multi-Label Cardiovascular Phenotyping on 71,589 CXR Cohort
Integration:
- 20,000 Authentic 2026 Biological Neurons & 309,802 Synapses (BANC-888)
- Multimodal Patient Clinical Embeddings: Age, Biological Sex, CXR Time Offset
- 3 Clinical Cardiac Phenotypes:
  1. SLVH (Severe Left Ventricular Hypertrophy)
  2. DLV (Dilated Left Ventricle)
  3. Composite (SLVH or DLV)
"""

import os
import sys
import time
import json
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score
import numpy as np

sys.path.append(os.path.join(_ROOT, 'src'))
from dataset import get_dataloaders
from ultra_2026_banc_builder import build_ultra_2026_banc_connectome
from ultra_2026_multimodal_model import Ultra2026MultimodalBioGNN

def train_ultra_2026_multimodal():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("==================================================================")
    print("🧬 2026 MALECNS / BANC MULTIMODAL CONNECTOME EĞİTİMİ (FULL COHORT)")
    print("Girdiler: 224x224 CXR + Hasta Demografisi (Yaş, Cinsiyet, Zaman Ofseti)")
    print("Hedefler: [1] SLVH (Hipertrofi), [2] DLV (Dilatasyon), [3] Composite (Karma)")
    print(f"Hesaplama Donanımı: {device} ({torch.cuda.get_device_name(0)})")
    print("==================================================================")

    # 1. Gerçek 2026 BANC / MaleCNS Biyolojik Konnektomunu İnşa Et (20.000 Nöron, 309.802 Sinaps)
    circuit = build_ultra_2026_banc_connectome()

    # 2. Tüm Veri Kümesini Multimodal Olarak Yükle (71.589 Görüntü + Demografi)
    target_cols = ['slvh', 'dlv', 'composite_slvh_dlv']
    train_loader, val_loader, test_loader = get_dataloaders(
        target_cols=target_cols,
        num_samples=None,
        batch_size=2,
        num_workers=4,
        return_clinical=True
    )

    # 3. Multimodal Biyolojik Model
    model = Ultra2026MultimodalBioGNN(circuit, hidden_dim=256, clin_dim=3).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n✅ Model Başarıyla Kuruldu | Eğitilebilir Parametre Sayısı: {total_params:,}")

    epochs = 12
    lr = 1.5e-4
    # Pozitif dengesizlik ağırlıkları: SLVH ~ 10.5, DLV ~ 15.5, Composite ~ 6.2
    pos_weights = torch.tensor([10.5, 15.5, 6.2]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda')

    best_val_mean_auc = 0.0
    checkpoint_path = os.path.join(_ROOT, 'checkpoints/ultra_2026_banc_multimodal_best.pt')
    results_path = os.path.join(_ROOT, 'reports/ultra_2026_banc_multimodal_results.json')
    history = []

    print(f"\n🚀 71.589 Hasta Görüntüsü + Klinik Veri ile {epochs} Epoch Multimodal Eğitim Başlıyor...")
    total_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        start_epoch = time.time()

        for step, (imgs, clins, targets) in enumerate(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            clins = clins.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast('cuda'):
                logits = model(imgs, clins)
                loss = criterion(logits, targets) / 8.0

            scaler.scale(loss).backward()
            if (step + 1) % 8 == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_loss += loss.item() * 8.0 * imgs.size(0)

            if (step + 1) % 500 == 0 or (step + 1) == len(train_loader):
                print(f"Epoch [{epoch:02d}/{epochs:02d}] | Adım [{step+1:04d}/{len(train_loader)}] | Anlık Loss: {loss.item() * 8.0:.4f}")

        scheduler.step()
        train_loss /= len(train_loader.dataset)
        epoch_sec = time.time() - start_epoch

        # Validation
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for imgs, clins, targets in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                clins = clins.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast('cuda'):
                    logits = model(imgs, clins)
                    loss = criterion(logits, targets)

                val_loss += loss.item() * imgs.size(0)
                probs = torch.sigmoid(logits)
                val_preds.append(probs.cpu().numpy())
                val_targets.append(targets.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_preds = np.vstack(val_preds)
        val_targets = np.vstack(val_targets)

        # Calculate AUC for each task
        slvh_auc = roc_auc_score(val_targets[:, 0], val_preds[:, 0])
        dlv_auc = roc_auc_score(val_targets[:, 1], val_preds[:, 1])
        composite_auc = roc_auc_score(val_targets[:, 2], val_preds[:, 2])
        mean_auc = (slvh_auc + dlv_auc + composite_auc) / 3.0

        # Log learned feature importance weights
        feat_weights = torch.sigmoid(model.feature_importance).detach().cpu().numpy()
        print(f"\n--- Epoch {epoch:02d} Tamamlandı ({epoch_sec/60:.1f} dk) ---")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Val AUROC -> SLVH: {slvh_auc:.4f} | DLV: {dlv_auc:.4f} | Composite: {composite_auc:.4f} | ORTALAMA: {mean_auc:.4f}")
        print(f"🧬 Öğrenilen Klinik Ağırlıklar: Yaş={feat_weights[0]:.3f}, Cinsiyet={feat_weights[1]:.3f}, ZamanOfseti={feat_weights[2]:.3f}")

        history.append({
            'epoch': epoch,
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'mean_auc': float(mean_auc),
            'slvh_auc': float(slvh_auc),
            'dlv_auc': float(dlv_auc),
            'composite_auc': float(composite_auc),
            'feature_weights': {
                'age': float(feat_weights[0]),
                'sex': float(feat_weights[1]),
                'time_offset': float(feat_weights[2])
            },
            'epoch_time': float(epoch_sec)
        })

        if mean_auc > best_val_mean_auc:
            best_val_mean_auc = mean_auc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_mean_auc': mean_auc,
                'circuit_meta': {
                    'total_nodes': circuit['total_nodes'],
                    'edges': circuit['edge_index'].size(1)
                }
            }, checkpoint_path)
            print(f"🏆 Yeni En İyi Model Kaydedildi! (Ortalama AUC: {best_val_mean_auc:.4f})")

    total_min = (time.time() - total_start) / 60.0
    print(f"\n==================================================================")
    print(f"✅ Eğitim Bitti! Toplam Süre: {total_min:.1f} dakika.")
    print("==================================================================")

    # 4. Bağımsız Test Kümesi Değerlendirmesi (10.200 CXR)
    print("\n🔍 Bağımsız Test Kümesinde (10.200 CXR) Değerlendirme Yapılıyor...")
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    test_preds, test_targets = [], []
    with torch.no_grad():
        for imgs, clins, targets in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            clins = clins.to(device, non_blocking=True)
            with torch.amp.autocast('cuda'):
                logits = model(imgs, clins)
            probs = torch.sigmoid(logits)
            test_preds.append(probs.cpu().numpy())
            test_targets.append(targets.numpy())

    test_preds = np.vstack(test_preds)
    test_targets = np.vstack(test_targets)

    test_metrics = {}
    for i, name in enumerate(target_cols):
        auc = roc_auc_score(test_targets[:, i], test_preds[:, i])
        pr_auc = average_precision_score(test_targets[:, i], test_preds[:, i])
        test_metrics[name] = {
            'auc': float(auc),
            'pr_auc': float(pr_auc)
        }
        print(f"📊 Test Sonucu [{name.upper()}]: AUROC = {auc:.4f} | PR-AUC = {pr_auc:.4f}")

    results = {
        'model_name': 'Ultra2026-MaleCNS-BANC-Multimodal-80k',
        'total_nodes': circuit['total_nodes'],
        'total_synapses': circuit['edge_index'].size(1),
        'best_val_mean_auc': float(best_val_mean_auc),
        'test_metrics': test_metrics,
        'total_training_time_min': float(total_min),
        'history': history
    }

    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"💾 Tüm sonuçlar kaydedildi: {results_path}")

    # R Görselleştirmeleri için Test ROC Verilerini Dışa Aktar
    os.makedirs(os.path.join(_ROOT, 'reports/r_data'), exist_ok=True)
    df_test_roc = pd.DataFrame({
        'slvh_true': test_targets[:, 0],
        'slvh_prob': test_preds[:, 0],
        'dlv_true': test_targets[:, 1],
        'dlv_prob': test_preds[:, 1],
        'composite_true': test_targets[:, 2],
        'composite_prob': test_preds[:, 2]
    })
    roc_csv_path = os.path.join(_ROOT, 'reports/r_data/exp4_real2026_multimodal_test_roc.csv')
    df_test_roc.to_csv(roc_csv_path, index=False)
    print(f"📈 Test ROC verileri R için dışa aktarıldı: {roc_csv_path}")

if __name__ == '__main__':
    import pandas as pd
    train_ultra_2026_multimodal()
