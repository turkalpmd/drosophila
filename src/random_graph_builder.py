"""
Degree-Preserving Random Sparse Graph Builder (Control / Null Model)
Ablation Baseline for 2026 MaleCNS / BANC Multimodal Connectome Experiment

Scientific Rationale:
- Preserves the EXACT number of nodes (80,195) and edges (2,525,502).
- Preserves identical functional node assignments (1,024 retinotopic vision, 226 visceral cardiac, 2,121 motor/descending hubs).
- Uses edge-rewiring (null model) to destroy the authentic evolutionary biological circuit topology.
- Serves as the negative control to prove that Drosophila connectome topology provides real biological inductive bias.
"""

import os
import time
import torch
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root

CACHE_FILE_BIO = os.path.join(_ROOT, 'data/connectome/banc/ultra_80k_connectome_cache.pt')
CACHE_FILE_RANDOM = os.path.join(_ROOT, 'data/connectome/banc/random_80k_control_cache.pt')

def build_random_sparse_control_graph(seed=42, force_rebuild=False):
    if not force_rebuild and os.path.exists(CACHE_FILE_RANDOM):
        print("==================================================================")
        print(f"🎲 Önbellekten Rastgele Kontrol Grafı Yükleniyor: {CACHE_FILE_RANDOM}")
        t0 = time.time()
        circuit = torch.load(CACHE_FILE_RANDOM, map_location="cpu", weights_only=False)
        print(f"✅ Başarıyla Yüklendi ({time.time()-t0:.2f} saniye):")
        print(f"   • Düğüm Sayısı: {circuit['total_nodes']:,}")
        print(f"   • Rastgele Sinaps (Kenar) Sayısı: {circuit['edge_index'].size(1):,}")
        print(f"   • Topoloji Tipi: Degree-Preserving Shuffled Control Graph (Null Model)")
        print("==================================================================")
        return circuit

    print("==================================================================")
    print("🎲 RASTGELE GRAF KONTROLÜ (NULL MODEL) İNŞA EDİLİYOR...")
    print("==================================================================")
    
    # 1. Biyolojik graf önbelleğini yükle
    assert os.path.exists(CACHE_FILE_BIO), f"Biyolojik önbellek bulunamadı: {CACHE_FILE_BIO}"
    bio_circuit = torch.load(CACHE_FILE_BIO, map_location="cpu", weights_only=False)

    total_nodes = bio_circuit['total_nodes']
    edge_index = bio_circuit['edge_index'].clone()
    edge_weight = bio_circuit['edge_weight'].clone()
    num_edges = edge_index.size(1)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 2. Derece Korunumlu Kenar Karıştırma (Degree-Preserving Edge Rewiring / Permutation)
    # Kaynak düğüm derecelerini ve hedef düğüm derecelerini koruyarak bağlantı yollarını randomize eder
    perm = torch.randperm(num_edges)
    random_dst = edge_index[1][perm]
    random_src = edge_index[0].clone()

    # Olası self-loop durumlarını (src == dst) düzelt
    self_loops = (random_src == random_dst)
    if self_loops.any():
        random_nodes = torch.randint(0, total_nodes, (self_loops.sum(),))
        # Self-loop olmayan rastgele düğümlerle değiştir
        random_dst[self_loops] = (random_dst[self_loops] + random_nodes + 1) % total_nodes

    random_edge_index = torch.stack([random_src, random_dst], dim=0)

    # 3. Aynı yapılandırmada kontrol sözlüğü oluştur
    control_circuit = {
        'total_nodes': total_nodes,
        'edge_index': random_edge_index,
        'edge_weight': edge_weight[perm], # Ağırlık dağılımı korunur
        'idx_visual': bio_circuit['idx_visual'],
        'idx_central': bio_circuit['idx_central'],
        'idx_vnc': bio_circuit['idx_vnc'],
        'idx_visceral': bio_circuit['idx_visceral'],
        'idx_descending': bio_circuit['idx_descending'],
        'idx_motor': bio_circuit['idx_motor'],
        'topology_type': 'random_sparse_control_null_model',
        'random_seed': seed
    }

    # 4. Diske kaydet
    os.makedirs(os.path.dirname(CACHE_FILE_RANDOM), exist_ok=True)
    torch.save(control_circuit, CACHE_FILE_RANDOM)
    print(f"💾 Rastgele kontrol grafı kaydedildi: {CACHE_FILE_RANDOM}")
    print(f"   • Düğüm: {total_nodes:,} | Kenar: {num_edges:,}")
    print("==================================================================")
    return control_circuit

if __name__ == '__main__':
    build_random_sparse_control_graph()
