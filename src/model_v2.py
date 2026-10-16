"""
Bio-GNN v2 — architecture rebuilt around the formulation the source paper used.

The decisive change is the output head. `slvh` and `dlv` are not primitive
labels: they are `ivsd`/`lvpwd`/`lvidd` thresholded at sex-specific guideline
cut-offs. 43% of SLVH positives sit within 1 mm of the cut-off, so a binary
cross-entropy head is fitting a coin flip on nearly half its positives and
discards the continuous measurement entirely.

So the model predicts the three measurements with a per-sample variance
(heteroscedastic Gaussian) and derives every probability analytically:

    P(ivsd > t)   = Phi( (mu_ivsd - t_z) / sigma_ivsd )
    P(SLVH)       = 1 - (1 - P(ivsd > t))(1 - P(lvpwd > t))
    P(DLV)        = Phi( (mu_lvidd - t_z) / sigma_lvidd )
    P(composite)  = 1 - (1 - P(SLVH))(1 - P(DLV))

This (a) trains on all 54,145 samples' worth of continuous gradient instead of
~4.7k positives, (b) encodes the sex-specific thresholds exactly rather than
hoping a 1-bit sex input teaches them, (c) makes the composite consistent by
construction instead of a third head that can contradict the other two, and
(d) yields probabilities that are calibrated by the likelihood rather than
inflated by pos_weight.

Encoders: ImageNet-pretrained DenseNet-121 (the paper's backbone) or ResNet-18,
adapted to 1 channel by summing the pretrained RGB filters, or the original
4-layer scratch CNN for a like-for-like comparison with the old model.

Graph: optional. Uses the shared-sparse formulation (one copy of the connectome,
batch carried in the feature axis), which is mathematically identical to the old
per-batch edge replication (max abs diff 9.5e-07) and 16x faster.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

SQRT2 = math.sqrt(2.0)


def std_normal_cdf(x):
    return 0.5 * (1.0 + torch.erf(x / SQRT2))


# ----------------------------------------------------------------------------- encoders
class Conv4Encoder(nn.Module):
    """The original scratch encoder (461k params), kept for like-for-like runs."""
    out_channels = 256

    def __init__(self, width=256):
        super().__init__()
        self.out_channels = width
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.SiLU(),
            nn.Conv2d(128, width, 3, 1, 1), nn.BatchNorm2d(width), nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


def _gray_stem(conv: nn.Conv2d, pretrained: bool) -> nn.Conv2d:
    """Collapse a pretrained RGB stem to 1 channel by summing input filters —
    exactly equivalent to feeding a grey image replicated across RGB."""
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, bias=conv.bias is not None)
    if pretrained:
        new.weight.data = conv.weight.data.sum(dim=1, keepdim=True)
        if conv.bias is not None:
            new.bias.data = conv.bias.data
    return new


class TorchvisionEncoder(nn.Module):
    def __init__(self, arch='densenet121', pretrained=True):
        super().__init__()
        w = 'IMAGENET1K_V1' if pretrained else None
        if arch == 'densenet121':
            m = tvm.densenet121(weights=w)
            m.features.conv0 = _gray_stem(m.features.conv0, pretrained)
            self.body, self.out_channels = m.features, 1024
        elif arch == 'resnet18':
            m = tvm.resnet18(weights=w)
            m.conv1 = _gray_stem(m.conv1, pretrained)
            self.body = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool,
                                      m.layer1, m.layer2, m.layer3, m.layer4)
            self.out_channels = 512
        else:
            raise ValueError(arch)

    def forward(self, x):
        return F.relu(self.body(x))


class CachedFeatureEncoder(nn.Module):
    """Identity over pre-computed DenseNet-121 feature maps (B, 1024, 7, 7), so a
    graph can be trained without touching the CNN or the images."""
    out_channels = 1024

    def forward(self, x):
        return x


def build_encoder(name, pretrained=True):
    if name == 'cnn4':
        return Conv4Encoder()
    if name == 'cached':
        return CachedFeatureEncoder()
    return TorchvisionEncoder(name, pretrained)


# ----------------------------------------------------------------------------- graph
class SharedSparseGNN(nn.Module):
    """SAGEConv(mean) semantics with the graph stored once; the batch rides in
    the feature axis, so edge traffic is O(E) per step instead of O(E*B)."""

    def __init__(self, n_nodes, edge_index, edge_weight, hidden, layers,
                 use_edge_weight=True, checkpoint=False):
        super().__init__()
        src, dst = edge_index
        w = torch.log1p(edge_weight.float()) if use_edge_weight else torch.ones(edge_index.size(1))
        deg = torch.zeros(n_nodes).index_add_(0, dst, w)
        vals = w / deg[dst].clamp(min=1e-6)                      # row-stochastic on the target
        A = torch.sparse_coo_tensor(torch.stack([dst, src]), vals,
                                    (n_nodes, n_nodes)).coalesce().to_sparse_csr()
        # Store the CSR arrays rather than the sparse tensor itself: a
        # SparseCsrTensorImpl cannot be deep-copied, which breaks EMA
        # (torch.optim.swa_utils.AveragedModel copies the whole module).
        # persistent=False also keeps all of it out of the checkpoints.
        self.register_buffer('A_crow', A.crow_indices(), persistent=False)
        self.register_buffer('A_col', A.col_indices(), persistent=False)
        self.register_buffer('A_val', A.values(), persistent=False)
        self.n_nodes, self.use_ckpt = n_nodes, checkpoint
        self.lin_l = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.lin_r = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))

    @property
    def A(self):
        return torch.sparse_csr_tensor(self.A_crow, self.A_col, self.A_val,
                                       size=(self.n_nodes, self.n_nodes))

    def _layer(self, h, i, B, H):
        n = self.n_nodes
        agg = torch.sparse.mm(self.A, h)
        out = self.lin_l[i](agg.view(n, B, H)) + self.lin_r[i](h.view(n, B, H))
        return self.norms[i](F.silu(out) + h.view(n, B, H)).reshape(n, B * H)

    def forward(self, x):                                        # x: (B, n, H)
        B, n, H = x.shape
        h = x.permute(1, 0, 2).reshape(n, B * H)
        for i in range(len(self.lin_l)):
            h = (torch.utils.checkpoint.checkpoint(self._layer, h, i, B, H, use_reentrant=False)
                 if self.use_ckpt else self._layer(h, i, B, H))
        return h.view(n, B, H).permute(1, 0, 2)


class AttentionPool(nn.Module):
    """Learned weighted average over a node set.

    Mean pooling over the readout hub averages 2,347 nodes, and the measured
    image-induced deviation shows most of them carry almost none of the signal
    (readout mean deviation is 5% of the optic lobe's, visceral 0.05%). Averaging
    therefore buries the informative nodes. Attention lets the model concentrate
    on the ones the image actually reaches."""

    def __init__(self, hidden):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Tanh(),
                                   nn.Linear(hidden // 2, 1))

    def forward(self, h):                       # (B, n, H) -> (B, H)
        return (torch.softmax(self.score(h), dim=1) * h).sum(1)


class RelationalSparseGNN(nn.Module):
    """Sign- and strength-aware message passing over the connectome.

    Every edge carries a sign class from its presynaptic neuron's transmitter
    (excitatory / inhibitory / modulatory / unknown) and a value equal to the
    fraction of the target's total synaptic input it delivers. Per layer:

        agg_s  = A_s @ h                      one sparse product per sign class
        out    = W_self h + sum_s  sgn[l,s] * W_s(agg_s)
        h'     = LN( SiLU(out) + h )

    Strength enters through the values of A_s: a synapse carrying 20% of a
    neuron's input moves its state twenty times more than one carrying 1%.
    Sign enters through a separate transform W_s per class and a learned gate
    `sgn` initialised +1 / -1 / +0.5 / +0.5, so inhibition starts inhibitory;
    the gates are reported after training. Values are raw input fractions, not
    renormalised, so the relative excitatory / inhibitory share is preserved.

    The sparse values are constants (a differentiable value tensor sends the
    backward pass through a dense n x n intermediate). Edges are partitioned
    across the four matrices, so the edge work equals one full product.
    """

    def __init__(self, n_nodes, edge_index, edge_val, edge_sign, hidden, layers,
                 n_sign=4, sign_init=(1.0, -1.0, 0.5, 0.5), checkpoint=False):
        super().__init__()
        src, dst = edge_index
        self.n_nodes, self.n_sign, self.use_ckpt = n_nodes, n_sign, checkpoint
        self.present = []
        for s_ in range(n_sign):
            m = edge_sign == s_
            self.present.append(bool(m.sum() > 0))
            if not self.present[-1]:
                continue
            A = torch.sparse_coo_tensor(torch.stack([dst[m], src[m]]), edge_val[m].float(),
                                        (n_nodes, n_nodes)).coalesce().to_sparse_csr()
            self.register_buffer(f'crow_{s_}', A.crow_indices(), persistent=False)
            self.register_buffer(f'col_{s_}', A.col_indices(), persistent=False)
            self.register_buffer(f'val_{s_}', A.values(), persistent=False)
        self.lin_self = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.lin_sign = nn.ModuleList(nn.ModuleList(nn.Linear(hidden, hidden, bias=False)
                                                    for _ in range(n_sign)) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.gate_sign = nn.Parameter(torch.tensor(sign_init).float().repeat(layers, 1))

    def _A(self, s_):
        return torch.sparse_csr_tensor(getattr(self, f'crow_{s_}'), getattr(self, f'col_{s_}'),
                                       getattr(self, f'val_{s_}'), size=(self.n_nodes, self.n_nodes))

    def _layer(self, h, i, B, H):
        n = self.n_nodes
        out = self.lin_self[i](h.view(n, B, H))
        for s_ in range(self.n_sign):
            if self.present[s_]:
                agg = torch.sparse.mm(self._A(s_), h)
                out = out + self.gate_sign[i, s_] * self.lin_sign[i][s_](agg.view(n, B, H))
        return self.norms[i](F.silu(out) + h.view(n, B, H)).reshape(n, B * H)

    def forward(self, x):
        B, n, H = x.shape
        h = x.permute(1, 0, 2).reshape(n, B * H)
        for i in range(len(self.lin_self)):
            h = (torch.utils.checkpoint.checkpoint(self._layer, h, i, B, H, use_reentrant=False)
                 if self.use_ckpt else self._layer(h, i, B, H))
        return h.view(n, B, H).permute(1, 0, 2)

    def gates(self):
        """Learned per-layer sign gates (exc, inh, mod, unk) and the Frobenius
        norm of each sign class's transform, for reporting."""
        return {'sign': self.gate_sign.detach().cpu().tolist(),
                'w_norm': [[float(l.weight.norm()) for l in layer] for layer in self.lin_sign]}


# ----------------------------------------------------------------------------- full model
class EchoRegressionModel(nn.Module):
    def __init__(self, encoder='densenet121', pretrained=True, hidden=256, clin_dim=2,
                 circuit=None, layers=4, use_edge_weight=True, graph_checkpoint=False,
                 inject='idx_visual', sigma_floor=0.15, dropout=0.2, amp_dtype=None,
                 resting_state=True, head='regression', input_nodes=None,
                 readout='mean', encoder_skip=False, gnn_type='sage',
                 node_attr=None, node_vocab=None):
        super().__init__()
        self.encoder = build_encoder(encoder, pretrained)
        # torch.sparse.mm has no bf16/fp16 kernel on this cuSPARSE build, so mixed
        # precision is confined to the convolutional encoder and the graph runs fp32/TF32.
        self.amp_dtype = amp_dtype
        self.hidden = hidden
        self.use_graph = circuit is not None
        self.sigma_floor = sigma_floor

        if self.use_graph:
            self.n_nodes = circuit['total_nodes']
            # Where the image enters. The shipped 80k checkpoint silently used
            # rows 0..1023 (555 ascending / 448 descending / 16 motor), NOT the
            # optic lobe, and 468 of those rows are themselves readout nodes —
            # a direct CNN-to-readout shortcut. 'idx_visual' is the intended
            # wiring; 'rows' reproduces the old behaviour for a controlled test.
            if input_nodes is None:
                idx_visual = np.asarray(sorted(set(circuit['idx_visual'])))
                input_nodes = np.arange(len(idx_visual)) if inject == 'rows' else idx_visual
            input_nodes = np.asarray(input_nodes, dtype=np.int64)
            self.register_buffer('input_nodes', torch.tensor(input_nodes, dtype=torch.long),
                                 persistent=False)
            self.n_tokens = len(input_nodes)
            self.token_grid = int(round(math.sqrt(self.n_tokens)))
            # NB: do not name these `readout` -- that shadows the `readout` argument.
            readout_idx = sorted(set(circuit['idx_descending']) | set(circuit['idx_motor']))
            visceral_idx = sorted(set(circuit['idx_visceral']))
            self.register_buffer('readout_nodes', torch.tensor(readout_idx), persistent=False)
            self.register_buffer('visceral_nodes', torch.tensor(visceral_idx), persistent=False)
            self.token_proj = nn.Conv2d(self.encoder.out_channels, hidden, 1)
            # A learned embedding per node is 92.9% of the old model's 21.8M
            # parameters and is identical for every patient. Switching it off
            # zero-initialises the interior, which both removes that lookup table
            # and makes the graph prunable (with it on, every node feeds the
            # readout, so nothing can be dropped losslessly).
            self.resting_state = resting_state
            if resting_state:
                self.resting = nn.Parameter(torch.randn(self.n_nodes, hidden) * 0.02)
            self.gnn_type = gnn_type
            if gnn_type == 'relational':
                ea = circuit['edge_attr']
                self.gnn = RelationalSparseGNN(self.n_nodes, circuit['edge_index'], ea['norm'],
                                               ea['sign'], hidden, layers,
                                               checkpoint=graph_checkpoint)
            else:
                self.gnn = SharedSparseGNN(self.n_nodes, circuit['edge_index'],
                                           circuit['edge_weight'], hidden, layers,
                                           use_edge_weight, graph_checkpoint)
            # Biological node categories (super-class, side, flow, region, transmitter)
            # as summed embeddings: a few hundred parameters that cannot memorise
            # individual neurons, in place of a 10M-entry per-node table.
            self.node_attr_keys = []
            if node_attr is not None:
                self.node_embed = nn.ModuleDict()
                for k, v in node_attr.items():
                    self.register_buffer(f'nodeattr_{k}', torch.as_tensor(v, dtype=torch.long),
                                         persistent=False)
                    self.node_embed[k] = nn.Embedding(len(node_vocab[k]), hidden)
                    nn.init.normal_(self.node_embed[k].weight, std=0.02)
                    self.node_attr_keys.append(k)
            self.readout_mode = readout
            if readout == 'attention':
                self.pool_readout = AttentionPool(hidden)
                self.pool_visceral = AttentionPool(hidden)
            self.fuse_in = hidden * 2
            # A direct encoder path makes the no-graph model a strict special case
            # of this one, so whatever the graph contributes is additive and the
            # comparison between the two is nested rather than confounded.
            self.encoder_skip = encoder_skip
            if encoder_skip:
                self.skip_proj = nn.Sequential(
                    nn.Linear(self.encoder.out_channels, hidden), nn.LayerNorm(hidden), nn.SiLU())
                self.fuse_in += hidden
        else:
            self.vis_proj = nn.Sequential(nn.Linear(self.encoder.out_channels, hidden),
                                          nn.LayerNorm(hidden), nn.SiLU())
            self.fuse_in = hidden

        self.clin_enc = nn.Sequential(nn.Linear(clin_dim, 64), nn.SiLU(),
                                      nn.Linear(64, 64), nn.SiLU())
        self.trunk = nn.Sequential(
            nn.Linear(self.fuse_in + 64, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout))
        # 'regression': predict the three echo measurements with a per-sample
        #   variance and derive every label probability from the guideline
        #   thresholds (what the source paper does).
        # 'binary': three independent logits trained with weighted BCE — the old
        #   architecture, kept so the head can be ablated in isolation.
        self.head = head
        if head == 'regression':
            self.head_mu = nn.Linear(256, 3)     # ivsd, lvpwd, lvidd (standardised)
            self.head_logsigma = nn.Linear(256, 3)
            nn.init.zeros_(self.head_mu.bias)
            nn.init.constant_(self.head_logsigma.bias, math.log(0.8))
        elif head == 'binary':
            self.head_logits = nn.Linear(256, 3)
        else:
            raise ValueError(head)

    def forward(self, img, clin):
        if self.amp_dtype is not None and img.is_cuda:
            with torch.autocast('cuda', dtype=self.amp_dtype):
                feats = self.encoder(img)
            feats = feats.float()
        else:
            feats = self.encoder(img)                             # (B, C, h, w)
        if self.use_graph:
            B = img.size(0)
            tok = self.token_proj(feats)
            tok = F.interpolate(tok, size=(self.token_grid, self.token_grid),
                                mode='bilinear', align_corners=False)
            tok = tok.flatten(2).permute(0, 2, 1)[:, :self.n_tokens, :]   # (B, n_tok, H)
            if self.resting_state:
                base = self.resting
            elif self.node_attr_keys:
                base = sum(self.node_embed[k](getattr(self, f'nodeattr_{k}'))
                           for k in self.node_attr_keys)
            else:
                base = torch.zeros(self.n_nodes, self.hidden, device=tok.device, dtype=tok.dtype)
            nodes = base.unsqueeze(0).expand(B, -1, -1).clone()
            nodes[:, self.input_nodes, :] = tok
            out = self.gnn(nodes)
            if self.readout_mode == 'attention':
                vis = torch.cat([self.pool_readout(out[:, self.readout_nodes, :]),
                                 self.pool_visceral(out[:, self.visceral_nodes, :])], dim=-1)
            else:
                vis = torch.cat([out[:, self.readout_nodes, :].mean(1),
                                 out[:, self.visceral_nodes, :].mean(1)], dim=-1)
            if self.encoder_skip:
                vis = torch.cat([vis, self.skip_proj(
                    F.adaptive_avg_pool2d(feats, 1).flatten(1))], dim=-1)
        else:
            vis = self.vis_proj(F.adaptive_avg_pool2d(feats, 1).flatten(1))

        z = self.trunk(torch.cat([vis, self.clin_enc(clin)], dim=1))
        if self.head == 'binary':
            return self.head_logits(z), None
        mu = self.head_mu(z)
        sigma = F.softplus(self.head_logsigma(z)) + self.sigma_floor
        return mu, sigma


# ----------------------------------------------------------------------------- loss / probs
def derive_probs(mu, sigma, thr_z):
    """Analytic P(measurement exceeds its sex-specific guideline threshold),
    then the label probabilities implied by the guideline definitions.

    With `sigma is None` the first argument is a plain logit triple from the
    binary head and the probabilities are just its sigmoid."""
    if sigma is None:
        return torch.sigmoid(mu), None
    exceed = std_normal_cdf((mu - thr_z) / sigma)                 # (B, 3)
    p_ivsd, p_lvpwd, p_lvidd = exceed[:, 0], exceed[:, 1], exceed[:, 2]
    p_slvh = 1.0 - (1.0 - p_ivsd) * (1.0 - p_lvpwd)               # SLVH = ivsd>t OR lvpwd>t
    p_dlv = p_lvidd
    p_comp = 1.0 - (1.0 - p_slvh) * (1.0 - p_dlv)                 # composite = SLVH OR DLV
    return torch.stack([p_slvh, p_dlv, p_comp], dim=1), exceed


def gaussian_nll(mu, sigma, target):
    return (0.5 * ((target - mu) / sigma) ** 2 + torch.log(sigma)).mean()


def combined_loss(mu, sigma, thr_z, y_cont, y_bin, lambda_bce=0.3, pos_weight=None):
    """Heteroscedastic regression is the primary objective; an optional weighted
    BCE on the derived probabilities sharpens the decision boundary, which is
    where the clinically relevant cases sit."""
    if sigma is None:                                             # binary-head ablation
        w = pos_weight if pos_weight is not None else torch.ones(3, device=mu.device)
        return F.binary_cross_entropy_with_logits(mu, y_bin, pos_weight=w), torch.sigmoid(mu)
    loss = gaussian_nll(mu, sigma, y_cont)
    probs, _ = derive_probs(mu, sigma, thr_z)
    if lambda_bce > 0:
        p = probs.clamp(1e-6, 1 - 1e-6)
        w = pos_weight if pos_weight is not None else torch.ones(3, device=p.device)
        bce = -(w * y_bin * torch.log(p) + (1 - y_bin) * torch.log(1 - p)).mean()
        loss = loss + lambda_bce * bce
    return loss, probs
