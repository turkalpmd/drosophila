"""
Ultra-Scale 2026 BANC / MaleCNS Connectome Builder (80k+ Biological Neurons)
Constructs an ultra-dense authentic biological Drosophila connectome:
- 100% of Central Brain Intrinsic Neurons (31,879)
- 100% of Ventral Nerve Cord (VNC) Neurons (12,866)
- 100% of Visceral & Circulatory Neurons (226 - Direct Cardiac / Circulatory Regulation)
- 100% of Descending Command Neurons (1,316)
- 100% of Motor Effector Neurons (805)
- 100% of Visual Projection & Centrifugal Pathways (7,788)
- 100% of Ascending Sensory Neuropils (2,379)
- 15,000 High-Density Optic Lobe Neurons (Retinotopic Vision Array)
- 8,000 Sensory Integration Neurons
Total: 80,195 Authentic Proofread Biological Neurons & 2,525,502 Real Synaptic Edges.
Includes automatic disk caching for rapid sub-second loading.
"""

import os
import time
import torch
import numpy as np
import pandas as pd
import pyarrow.feather as feather
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root

CACHE_FILE = os.path.join(_ROOT, 'data/connectome/banc/ultra_80k_connectome_cache.pt')

def build_ultra_2026_banc_connectome(
    min_synapse_weight=2,
    optic_nodes=15000,
    sensory_nodes=8000,
    visual_input_nodes=1024, # 32x32 retinotopic grid
    force_rebuild=False
):
    if not force_rebuild and os.path.exists(CACHE_FILE):
        print('==================================================================')
        print(f'🚀 Önbellekten Ultra 2026 BANC Konnektomu Yükleniyor: {CACHE_FILE}')
        t0 = time.time()
        circuit = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
        print(f'✅ Başarıyla Yüklendi ({time.time()-t0:.2f} saniye):')
        print(f"   • Düğüm (Nöron) Sayısı: {circuit['total_nodes']:,}")
        print(f"   • Sinaps (Kenar) Sayısı: {circuit['edge_index'].size(1):,}")
        print(f"   • Retinotopik Görsel Girdi Nöronları: {len(circuit['idx_visual']):,}")
        print(f"   • Merkez Beyin (Central Brain): {len(circuit['idx_central']):,}")
        print(f"   • Omurilik (VNC): {len(circuit['idx_vnc']):,}")
        print(f"   • Kardiyovasküler / Visceral Nöronlar: {len(circuit['idx_visceral']):,}")
        print(f"   • Motor ve İnen Komuta Hub'ları: {len(circuit['idx_descending']) + len(circuit['idx_motor']):,}")
        print('==================================================================')
        return circuit

    print('==================================================================')
    print('🧬 2026 MALECNS / BANC 80K+ OTANTİK BİYOLOJİK KONNEKTOM İNŞASI BAŞLIYOR...')
    print('==================================================================')
    t_start = time.time()

    banc_dir = os.path.join(_ROOT, 'data/connectome/banc')
    meta_path = os.path.join(banc_dir, 'banc_888_meta.feather')
    edge_path = os.path.join(banc_dir, 'banc_888_edgelist_simple_v3.feather')

    print('1. Biyolojik Nöron Metadata Feather Tablosu Okunuyor...')
    df_meta = feather.read_feather(meta_path)
    neuron_mask = ~df_meta['super_class'].isin(['glia', 'trachea', 'not_a_neuron', None])
    df_neurons = df_meta[neuron_mask].copy().reset_index(drop=True)
    print(f'   • Filtrelenmiş Gerçek Biyolojik Nöron Havuzu: {len(df_neurons):,} nöron')

    # 1. Mandatory Biological Systems (%100 Complete Inclusion)
    mand_classes = [
        'central_brain_intrinsic', 'ventral_nerve_cord_intrinsic',
        'visceral_circulatory', 'ascending_visceral_circulatory',
        'descending', 'motor', 'sensory_ascending', 'ascending',
        'sensory_descending', 'visual_projection', 'visual_centrifugal'
    ]
    df_mand = df_neurons[df_neurons['super_class'].isin(mand_classes)]
    mandatory_ids = df_mand['root_id'].tolist()
    print(f'   • Zorunlu Biyolojik Çekirdek Nöronlar: {len(mandatory_ids):,}')

    # 2. High-Density Optic Lobe & Sensory Arrays
    optic_all = df_neurons[df_neurons['super_class'] == 'optic_lobe_intrinsic']['root_id'].tolist()
    sensory_all = df_neurons[df_neurons['super_class'] == 'sensory']['root_id'].tolist()

    np.random.seed(42)
    selected_optic = list(np.random.choice(optic_all, size=min(optic_nodes, len(optic_all)), replace=False))
    selected_sensory = list(np.random.choice(sensory_all, size=min(sensory_nodes, len(sensory_all)), replace=False))

    # Designate the first visual_input_nodes of selected_optic as the retinotopic vision projection targets
    visual_input_ids = selected_optic[:visual_input_nodes]

    # Combine all unique neurons
    all_selected = list(dict.fromkeys(mandatory_ids + selected_optic + selected_sensory))
    total_nodes = len(all_selected)
    print(f'   • Toplam Seçilen Ultra Biyolojik Düğüm: {total_nodes:,}')

    node_to_idx = {nid: i for i, nid in enumerate(all_selected)}

    # Categorize indices
    central_ids = set(df_neurons[df_neurons['super_class'] == 'central_brain_intrinsic']['root_id'])
    vnc_ids = set(df_neurons[df_neurons['super_class'] == 'ventral_nerve_cord_intrinsic']['root_id'])
    visceral_ids = set(df_neurons[df_neurons['super_class'].isin(['visceral_circulatory', 'ascending_visceral_circulatory'])]['root_id'])
    desc_ids = set(df_neurons[df_neurons['super_class'] == 'descending']['root_id'])
    motor_ids = set(df_neurons[df_neurons['super_class'] == 'motor']['root_id'])

    idx_visual = [node_to_idx[nid] for nid in visual_input_ids if nid in node_to_idx]
    idx_central = [node_to_idx[nid] for nid in central_ids if nid in node_to_idx]
    idx_vnc = [node_to_idx[nid] for nid in vnc_ids if nid in node_to_idx]
    idx_visceral = [node_to_idx[nid] for nid in visceral_ids if nid in node_to_idx]
    idx_descending = [node_to_idx[nid] for nid in desc_ids if nid in node_to_idx]
    idx_motor = [node_to_idx[nid] for nid in motor_ids if nid in node_to_idx]

    # 3. Filter Authentic Synaptic Connections
    print('2. 13.6 Milyonluk Gerçek Biyolojik Sinaps Listesi Taranıyor...')
    df_edges = feather.read_feather(edge_path, columns=['pre', 'post', 'count'])
    
    selected_set = set(all_selected)
    edge_mask = df_edges['pre'].isin(selected_set) & df_edges['post'].isin(selected_set) & (df_edges['count'] >= min_synapse_weight)
    sub_edges = df_edges[edge_mask].copy()

    src_indices = [node_to_idx[p] for p in sub_edges['pre']]
    dst_indices = [node_to_idx[p] for p in sub_edges['post']]
    edge_weights = sub_edges['count'].values.astype(np.float32)

    edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
    edge_weight = torch.tensor(edge_weights, dtype=torch.float)

    circuit = {
        'total_nodes': total_nodes,
        'edge_index': edge_index,
        'edge_weight': edge_weight,
        'idx_visual': idx_visual,
        'idx_central': idx_central,
        'idx_vnc': idx_vnc,
        'idx_visceral': idx_visceral,
        'idx_descending': idx_descending,
        'idx_motor': idx_motor
    }

    print('3. Ultra Konnektom Diske Önbellekleniyor...')
    torch.save(circuit, CACHE_FILE)
    print(f'🎉 Ultra-Scale 2026 Konnektom Hazırlandı ve Önbelleklendi! ({time.time()-t_start:.2f} sn)')
    print(f'   • Düğüm: {total_nodes:,} | Sinaps: {edge_index.size(1):,}')
    print(f'   • Visceral / Kardiyovasküler Hub: {len(idx_visceral):,} nöron')
    print(f"   • Motor + Descending Hub: {len(idx_descending) + len(idx_motor):,} nöron")
    print('==================================================================')
    return circuit

if __name__ == '__main__':
    build_ultra_2026_banc_connectome()
