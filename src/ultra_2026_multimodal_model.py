"""
Ultra-Scale 2026 MaleCNS / BANC Multimodal Drosophila Graph Neural Network
Deep 6-Layer Architecture:
1. 80,195 Authentic 2026 Biological Neurons & 2,525,502 Real Synaptic Edges (BANC-888)
2. Retinotopic Vision Stem (224x224 CXR -> 32x32 = 1,024 Optic Lobe Retinotopic Neurons)
3. Specialized Biological Readout Hubs:
   - 2,121 Descending Command & VNC Motor Output Hubs
   - 226 Visceral & Circulatory Cardiovascular Hub Neurons
4. Multimodal Patient Demographic Gated Fusion (Age, Sex, Time Offset)
5. Multi-Label Classification Heads:
   - SLVH (Severe Left Ventricular Hypertrophy)
   - DLV (Dilated Left Ventricle)
   - Composite (SLVH or DLV)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class Ultra2026MultimodalBioGNN(nn.Module):
    def __init__(self, circuit_dict, hidden_dim=256, clin_dim=3):
        super(Ultra2026MultimodalBioGNN, self).__init__()
        self.total_nodes = circuit_dict['total_nodes']
        self.idx_visual = circuit_dict['idx_visual']
        self.idx_visceral = circuit_dict['idx_visceral']
        self.idx_descending = circuit_dict['idx_descending']
        self.idx_motor = circuit_dict['idx_motor']
        
        self.motor_nodes = list(set(self.idx_descending + self.idx_motor))
        self.visceral_nodes = list(set(self.idx_visceral))
        
        self.hidden_dim = hidden_dim
        self.clin_dim = clin_dim

        # Authentic 2026 Connectome Edges & Synaptic Counts
        self.register_buffer('edge_index', circuit_dict['edge_index'])
        self.register_buffer('edge_weight', circuit_dict['edge_weight'])

        # 1. Vision Encoder: CXR 224x224 -> 32x32 = 1,024 visual tokens with hidden_dim channels
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),   # 112x112
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 56x56
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((32, 32))                          # 32x32 = 1,024 tokens
        )

        # 2. Resting Activity for Internal Brain, VNC & Neuropils (79,171 nodes)
        num_internal = self.total_nodes - len(self.idx_visual)
        self.internal_state = nn.Parameter(torch.randn(num_internal, hidden_dim) * 0.02)

        # 3. 6-Layer Deep Bio-GNN Message Passing (SAGEConv + LayerNorm + SiLU + Residual)
        self.conv1 = SAGEConv(hidden_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.conv3 = SAGEConv(hidden_dim, hidden_dim)
        self.conv4 = SAGEConv(hidden_dim, hidden_dim)
        self.conv5 = SAGEConv(hidden_dim, hidden_dim)
        self.conv6 = SAGEConv(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.norm4 = nn.LayerNorm(hidden_dim)
        self.norm5 = nn.LayerNorm(hidden_dim)
        self.norm6 = nn.LayerNorm(hidden_dim)

        # 4. Biological Hub Integration (Motor + Visceral Cardiac Pooling)
        self.hub_projector = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )

        # 5. Multimodal Demographic Feature Encoder (Age, Sex, Time Offset)
        self.feature_importance = nn.Parameter(torch.ones(clin_dim))
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clin_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 128),
            nn.SiLU()
        )

        # 6. Multimodal Fusion & Multi-Label Readout Heads
        fused_dim = hidden_dim + 128 # 256 bio-brain + 128 clinical = 384
        
        # Head 1: SLVH (Severe Left Ventricular Hypertrophy)
        self.head_slvh = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1)
        )
        # Head 2: DLV (Dilated Left Ventricle)
        self.head_dlv = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1)
        )
        # Head 3: Composite (SLVH or DLV)
        self.head_composite = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1)
        )

    def forward(self, x_img, x_clin):
        B = x_img.size(0)

        # 1. Visual retinotopic tokens: (B, 256, 32, 32) -> (B, 1024, 256)
        feats = self.encoder(x_img)
        visual_tokens = feats.flatten(2).permute(0, 2, 1)

        # 2. Assemble 80,195 biological node states
        internal = self.internal_state.unsqueeze(0).expand(B, -1, -1)
        node_states = torch.cat([visual_tokens, internal], dim=1) # (B, 80195, hidden_dim)

        # 3. Dynamic batch message passing
        flat_nodes = node_states.view(-1, self.hidden_dim)

        if not hasattr(self, 'batched_edges') or getattr(self, 'cached_B', None) != B:
            edge_shifts = torch.arange(B, device=x_img.device).repeat_interleave(self.edge_index.size(1)) * self.total_nodes
            batched_src = self.edge_index[0].repeat(B) + edge_shifts
            batched_dst = self.edge_index[1].repeat(B) + edge_shifts
            self.batched_edges = torch.stack([batched_src, batched_dst], dim=0)
            self.cached_B = B

        # Layer 1
        h1 = self.conv1(flat_nodes, self.batched_edges)
        flat_nodes = self.norm1(F.silu(h1) + flat_nodes)

        # Layer 2
        h2 = self.conv2(flat_nodes, self.batched_edges)
        flat_nodes = self.norm2(F.silu(h2) + flat_nodes)

        # Layer 3
        h3 = self.conv3(flat_nodes, self.batched_edges)
        flat_nodes = self.norm3(F.silu(h3) + flat_nodes)

        # Layer 4
        h4 = self.conv4(flat_nodes, self.batched_edges)
        flat_nodes = self.norm4(F.silu(h4) + flat_nodes)

        # Layer 5
        h5 = self.conv5(flat_nodes, self.batched_edges)
        flat_nodes = self.norm5(F.silu(h5) + flat_nodes)

        # Layer 6
        h6 = self.conv6(flat_nodes, self.batched_edges)
        flat_nodes = self.norm6(F.silu(h6) + flat_nodes)

        # 4. Biological Hub Pooling (Motor + Visceral Circulatory Hubs)
        node_out = flat_nodes.view(B, self.total_nodes, self.hidden_dim)
        
        motor_pooled = node_out[:, self.motor_nodes, :].mean(dim=1)     # (B, hidden_dim)
        visceral_pooled = node_out[:, self.visceral_nodes, :].mean(dim=1) # (B, hidden_dim)
        
        bio_combined = torch.cat([motor_pooled, visceral_pooled], dim=-1) # (B, hidden_dim * 2)
        bio_rep = self.hub_projector(bio_combined)                        # (B, hidden_dim)

        # 5. Multimodal Demographic Integration
        weighted_clin = x_clin * torch.sigmoid(self.feature_importance)
        clin_embed = self.clinical_encoder(weighted_clin)                 # (B, 128)

        fused = torch.cat([bio_rep, clin_embed], dim=1)                   # (B, 384)

        # 6. Multi-Label Clinical Predictions
        logit_slvh = self.head_slvh(fused)
        logit_dlv = self.head_dlv(fused)
        logit_comp = self.head_composite(fused)

        logits = torch.cat([logit_slvh, logit_dlv, logit_comp], dim=1)
        return logits
