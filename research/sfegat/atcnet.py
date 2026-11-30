"""ATCNet ported to PyTorch, and ``SFEGATAtcDual`` (an SFE-GAT+ graph branch + an ATCNet branch).

ATCNet: Altaheri, Muhammad & Alsulaiman, "Physics-informed attention temporal convolutional
network for EEG-based motor imagery classification", IEEE Trans. Ind. Informatics 19(2):
2249-2258, 2023, doi:10.1109/TII.2022.3197419.

Neither model is in the SFE-GAT paper. ``ATCNet`` is a BASELINE: it is not a graph model and
can never be the selected SFE-GAT+ candidate. ``SFEGATAtcDual`` is SFE-GAT+ (ours), built
like ``plus_nets.SFEGATDual`` with ATCNet in place of EEGNet.

Reference implementation: the authors' Keras code, https://github.com/Altaheri/EEG-ATCNet
(models.py: ATCNet_, Conv_block_, TCN_block_; attention_models.py: mha_block; read
2026-12-06). With the authors' own input (250 Hz, 1125 samples, temporal kernel 64, first
pool 8) this port has 113,732 trainable parameters, the number published in that
repository's README. tests/test_plus.py checks this.

Architecture with the authors' values (kept unless listed under "Adaptations"):
 1. Convolution block (EEGNet-like). Temporal conv, F1 = 16 kernels of 0.25 s, 'same', no
    bias -> BN -> depthwise spatial conv over the 22 channels, D = 2 (F2 = 32), no bias ->
    BN -> ELU -> avg-pool P1 -> dropout 0.3 -> temporal conv F2 -> F2, kernel 16, 'same', no
    bias -> BN -> ELU -> avg-pool P2 -> dropout 0.3. Output: Tc time steps x 32 features.
    The third conv is a FULL convolution in the authors' code (Conv2D, 16,384 weights), not
    EEGNet's separable one. The published parameter count confirms this, so we keep it.
 2. Sliding windows: n = 5. Window i covers steps [i, Tc - n + i + 1), so its length is
    Tc - n + 1.
 3. Every window has its OWN weights (the Keras code creates new layers inside its window
    loop). Per window:
    a. Attention: x + Dropout_0.3(MHA(LayerNorm_eps=1e-6(x))). MHA = Keras
       MultiHeadAttention(num_heads=2, key_dim=8, dropout=0.5): q, k and v project
       32 -> 2 x 8, softmax(q k^T / sqrt 8) with dropout 0.5 on the attention weights, then
       an output projection 16 -> 32. Every projection has a bias. There is no feed-forward
       sub-layer (mha_block has none).
    b. TCN with depth 2. Block j (dilation 2^j) = 2 x [causal Conv1d(32, kernel 4, bias) ->
       BN -> ELU -> dropout 0.3], plus the identity skip (32 in = 32 filters), then ELU.
       Receptive field: 1 + 2 (4 - 1)(1 + 2) = 19 steps.
    c. The TCN output at the window's LAST step -> Dense(32 -> 4).
 4. The 5 window outputs are averaged. The authors then apply softmax; we return logits.

Adaptations. Each one is forced by our pipeline or our shared trainer; none was tuned on
any data:
 * Input. Ours is 125 Hz (4-40 Hz band-pass, then decimation), Euclidean-aligned, and
   cropped to 4 s = 500 samples in training (test = mean of 3 crops). The authors feed the
   whole 1.5-6 s window (4.5 s, 1125 samples) at 250 Hz, with no band-pass and per-channel
   standardisation. Every model in configs/improve.yaml shares our pipeline.
 * Temporal kernel: 0.25 s = 32 samples (authors: 64 at 250 Hz).
 * Pooling: P1 = 4, P2 = 7 (authors: 8, 7). Halving the first pool for the halved sampling
   rate keeps every layer's span in seconds. One step = 4 x 7 / 125 = 0.224 s (authors:
   8 x 7 / 250 = 0.224 s). The kernel-16 conv spans 16 x 4 / 125 = 0.512 s (authors:
   16 x 8 / 250 = 0.512 s). So 500 samples -> 125 -> floor(125 / 7) = 17 steps (authors:
   1125 -> 140 -> 20). The 5 windows are therefore 13 steps (2.9 s) long instead of 16
   (3.6 s). The TCN's 19-step receptive field still covers a whole window.
 * Regularisation. KEPT: max-norm 0.6 on every conv kernel (Keras kernel_constraint). As in
   Keras, the weights are projected, here at the start of every forward pass. That is
   equivalent to Keras' projection after every optimiser step. Keras' axis=[0, 1, 2] on the
   (1, 22, F1, D) depthwise kernel gives one norm per depth multiplier (over all F1 x 22
   weights), and we reproduce that. NOT KEPT: the L2 penalties in the loss (conv 0.009,
   dense 0.5). Instead, every model in improve.yaml uses AdamW's decoupled weight decay.
 * Training uses the shared trainer (plus_train.py, configs/improve.yaml): AdamW lr 1e-3,
   wd 1e-2, cosine schedule, label smoothing 0.1, batch 32, a fixed 300 epochs, and the last
   epoch is kept. The authors (main_TrainValTest.py) use Adam 1e-3, batch 64 and 500 epochs,
   with ReduceLROnPlateau and the best-validation-loss checkpoint on a 20 % split of
   session T.
 * BatchNorm uses Keras' defaults: momentum 0.99 (= PyTorch momentum 0.01) and eps 1e-3.
   Initialisation also follows Keras: Glorot-uniform kernels with Keras' fan convention,
   zero biases, and He-uniform for the TCN convs, as the authors set.
 * ``features(x)`` is used by the dual model only. It returns the window average of the
   per-window TCN features, which are the inputs of the dense layers.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .plus_nets import N, SFEGATPlus


# ------------------------------------------------------------------ Keras equivalents
def _bn(cls, c):
    """Keras BatchNormalization defaults (momentum 0.99 -> PyTorch 0.01, eps 1e-3)."""
    return cls(c, eps=1e-3, momentum=0.01)


def _same(x, k):
    """Keras/TF padding='same' along time (last dim): (k-1)//2 left, k//2 right."""
    return F.pad(x, ((k - 1) // 2, k // 2))


def _keras_fans(shape):
    """(fan_in, fan_out) as Keras computes them from a kernel shape (..., in, out)."""
    if len(shape) == 2:
        return shape[0], shape[1]
    rf = math.prod(shape[:-2])
    return shape[-2] * rf, shape[-1] * rf


@torch.no_grad()
def _glorot_(w, keras_shape):
    fan_in, fan_out = _keras_fans(keras_shape)
    b = math.sqrt(6.0 / (fan_in + fan_out))
    w.uniform_(-b, b)


@torch.no_grad()
def _he_(w, keras_shape):
    b = math.sqrt(6.0 / _keras_fans(keras_shape)[0])
    w.uniform_(-b, b)


@torch.no_grad()
def _max_norm_(w, c, dims):
    """Keras MaxNorm(c): w * clip(||w||, 0, c) / (1e-7 + ||w||), norms taken over ``dims``."""
    n = w.pow(2).sum(dims, keepdim=True).sqrt()
    w.mul_(n.clamp(max=c) / (n + 1e-7))


# ------------------------------------------------------------------ ATCNet parts
class ConvBlock(nn.Module):
    """Conv_block_. x [B, 22, T] -> [B, Tc, F1*D] (time-major), Tc = T // P1 // P2."""

    def __init__(self, f1=16, d=2, kernel=32, kernel2=16, pool1=4, pool2=7, dropout=0.3):
        super().__init__()
        f2 = f1 * d
        self.k1, self.k2 = kernel, kernel2
        self.temporal = nn.Conv2d(1, f1, (1, kernel), bias=False)
        self.bn1 = _bn(nn.BatchNorm2d, f1)
        self.depthwise = nn.Conv2d(f1, f2, (N, 1), groups=f1, bias=False)   # spatial, D per F1
        self.bn2 = _bn(nn.BatchNorm2d, f2)
        self.pool1 = nn.AvgPool2d((1, pool1))
        self.conv = nn.Conv2d(f2, f2, (1, kernel2), bias=False)              # full conv (see top)
        self.bn3 = _bn(nn.BatchNorm2d, f2)
        self.pool2 = nn.AvgPool2d((1, pool2))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.bn1(self.temporal(_same(x.unsqueeze(1), self.k1)))         # [B,F1,22,T]
        h = self.drop(self.pool1(F.elu(self.bn2(self.depthwise(h)))))      # [B,F2,1,T/P1]
        h = self.drop(self.pool2(F.elu(self.bn3(self.conv(_same(h, self.k2))))))
        return h.squeeze(2).transpose(1, 2)                                # [B,Tc,F2]


class KerasMHA(nn.Module):
    """Self-attention as tf.keras.layers.MultiHeadAttention(num_heads, key_dim, dropout):
    value_dim = key_dim, biases on, output projected back to the input width."""

    def __init__(self, dim=32, heads=2, key_dim=8, dropout=0.5):
        super().__init__()
        self.heads, self.key_dim, self.p = heads, key_dim, dropout
        self.q = nn.Linear(dim, heads * key_dim)
        self.k = nn.Linear(dim, heads * key_dim)
        self.v = nn.Linear(dim, heads * key_dim)
        self.o = nn.Linear(heads * key_dim, dim)

    def forward(self, x):                                                  # x [B, S, dim]
        B, S, _ = x.shape
        q, k, v = (m(x).view(B, S, self.heads, self.key_dim).transpose(1, 2)
                   for m in (self.q, self.k, self.v))                     # [B, H, S, key_dim]
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.key_dim), -1)
        a = F.dropout(a, self.p, self.training)                           # on the weights
        return self.o((a @ v).transpose(1, 2).reshape(B, S, -1))


class MHABlock(nn.Module):
    """mha_block: x + Dropout_0.3(MHA(LayerNorm(x)))."""

    def __init__(self, dim=32, heads=2, key_dim=8, att_dropout=0.5, out_dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mha = KerasMHA(dim, heads, key_dim, att_dropout)
        self.drop = nn.Dropout(out_dropout)

    def forward(self, x):
        return x + self.drop(self.mha(self.norm(x)))


class TCNBlock(nn.Module):
    """One residual block of TCN_block_: 2 x [causal dilated Conv1d -> BN -> ELU -> dropout],
    + skip (a 1x1 conv only if the widths differ), -> ELU. x [B, C, S] -> [B, filters, S]."""

    def __init__(self, cin, filters=32, kernel=4, dilation=1, dropout=0.3):
        super().__init__()
        self.pad = (kernel - 1) * dilation                                 # causal: left only
        self.c1 = nn.Conv1d(cin, filters, kernel, dilation=dilation)
        self.b1 = _bn(nn.BatchNorm1d, filters)
        self.c2 = nn.Conv1d(filters, filters, kernel, dilation=dilation)
        self.b2 = _bn(nn.BatchNorm1d, filters)
        self.skip = nn.Conv1d(cin, filters, 1) if cin != filters else None
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(F.elu(self.b1(self.c1(F.pad(x, (self.pad, 0))))))
        h = self.drop(F.elu(self.b2(self.c2(F.pad(h, (self.pad, 0))))))
        return F.elu(h + (x if self.skip is None else self.skip(x)))


class ATCNet(nn.Module):
    """ATCNet for x [B, 22, T] -> logits [B, n_classes]. ``conn`` and ``w`` are ignored.
    With head=False there are no per-window dense layers (branch use: call ``features``)."""

    def __init__(self, n_classes=4, T=500, f1=16, d=2, kernel=32, kernel2=16, pool1=4,
                 pool2=7, dropout=0.3, n_windows=5, heads=2, key_dim=8, att_dropout=0.5,
                 att_out_dropout=0.3, tcn_depth=2, tcn_kernel=4, tcn_filters=32,
                 tcn_dropout=0.3, max_norm=0.6, head=True):
        super().__init__()
        f2 = f1 * d
        self.n_steps = T // pool1 // pool2                 # Tc: 500 -> 125 -> 17
        if self.n_steps < n_windows:
            raise ValueError(f"T={T} gives {self.n_steps} steps, fewer than {n_windows} windows")
        self.n_windows, self.max_norm, self.out_dim = n_windows, max_norm, tcn_filters
        self.conv = ConvBlock(f1, d, kernel, kernel2, pool1, pool2, dropout)
        self.att = nn.ModuleList(MHABlock(f2, heads, key_dim, att_dropout, att_out_dropout)
                                 for _ in range(n_windows))
        self.tcn = nn.ModuleList(
            nn.Sequential(*(TCNBlock(f2 if j == 0 else tcn_filters, tcn_filters, tcn_kernel,
                                     2 ** j, tcn_dropout) for j in range(tcn_depth)))
            for _ in range(n_windows))
        self.dense = (nn.ModuleList(nn.Linear(tcn_filters, n_classes) for _ in range(n_windows))
                      if head else None)
        self._keras_init(f1, d, kernel, kernel2, heads, key_dim)

    @torch.no_grad()
    def _keras_init(self, f1, d, k1, k2, heads, key_dim):
        """Keras initialisers. Each call names the Keras kernel shape that gives the fans."""
        f2, c = f1 * d, self.conv
        _glorot_(c.temporal.weight, (k1, 1, 1, f1))              # Conv2D (rows, cols, in, out)
        _glorot_(c.depthwise.weight, (1, N, f1, d))              # DepthwiseConv2D (1, 22, in, D)
        _glorot_(c.conv.weight, (k2, 1, f2, f2))
        for blk in self.att:
            m = blk.mha
            for lin in (m.q, m.k, m.v):
                _glorot_(lin.weight, (f2, heads, key_dim))       # EinsumDense kernels
                lin.bias.zero_()
            _glorot_(m.o.weight, (heads, key_dim, f2))
            m.o.bias.zero_()
        for t in self.tcn.modules():
            if isinstance(t, TCNBlock):
                for conv in (t.c1, t.c2):                        # kernel_initializer='he_uniform'
                    _he_(conv.weight, (conv.kernel_size[0], conv.in_channels, conv.out_channels))
                    conv.bias.zero_()
                if t.skip is not None:
                    _glorot_(t.skip.weight, (1, t.skip.in_channels, t.skip.out_channels))
                    t.skip.bias.zero_()
        for lin in (self.dense or ()):
            _glorot_(lin.weight, (lin.in_features, lin.out_features))
            lin.bias.zero_()

    @torch.no_grad()
    def _constrain(self):
        """Keras max_norm(0.6): one norm per output filter, except one norm per depth
        multiplier for the depthwise kernel (Keras axis=[0, 1, 2] on (1, 22, F1, D))."""
        if not self.max_norm:
            return
        c, m = self.conv, self.max_norm
        _max_norm_(c.temporal.weight, m, (1, 2, 3))
        g = c.depthwise.groups                                   # PyTorch out channel = f*D + d
        _max_norm_(c.depthwise.weight.view(g, c.depthwise.out_channels // g, -1), m, (0, 2))
        _max_norm_(c.conv.weight, m, (1, 2, 3))
        for conv in self.tcn.modules():
            if isinstance(conv, nn.Conv1d):
                _max_norm_(conv.weight, m, (1, 2))

    def windows(self, x):
        """Per-window TCN features at each window's last step: n_windows x [B, tcn_filters]."""
        self._constrain()
        z = self.conv(x)                                         # [B, Tc, F2]
        tw = z.shape[1] - self.n_windows + 1                     # window length (13 at T=500)
        return [self.tcn[i](self.att[i](z[:, i:i + tw]).transpose(1, 2))[:, :, -1]
                for i in range(self.n_windows)]

    def features(self, x):
        """[B, tcn_filters]: the window average of the inputs of the per-window dense layers."""
        return torch.stack(self.windows(x)).mean(0)

    def forward(self, x, conn=None, w=None, return_aux=False):
        if self.dense is None:
            raise RuntimeError("ATCNet(head=False) is a branch: use features(x)")
        out = torch.stack([fc(f) for fc, f in zip(self.dense, self.windows(x))]).mean(0)
        return (out, {"recon": None}) if return_aux else out


# ------------------------------------------------------------------ dual branch (ours)
class SFEGATAtcDual(nn.Module):
    """Dual-branch SFE-GAT+ (ours), as ``plus_nets.SFEGATDual`` with ATCNet in place of EEGNet.

    The SFE-GAT+ graph branch (learned graph-filtered band power -> PLV graph, 3 evolution
    blocks, readout; its own FC removed) and an ATCNet branch (no per-window dense layers;
    its window-averaged 32-d TCN features) are trained jointly. Their embeddings are
    concatenated before ONE linear head. Dropout (the body's rate) is applied to the graph
    embedding only, as in SFEGATDual. ``.body`` and ``node_features`` are kept, so the GAE
    reconstruction loss and keep_fractions() work unchanged.
    """

    def __init__(self, graph=None, atcnet=None, T=500, n_classes=4):
        super().__init__()
        self.graph = SFEGATPlus(**(graph or {}))
        self.atc = ATCNet(n_classes=n_classes, T=T, head=False, **(atcnet or {}))
        b = self.graph.body
        d = b.lin.in_features
        self.drop = b.dropout
        b.lin = nn.Identity()                        # unused; the fused head replaces it
        self.head = nn.Linear(d + self.atc.out_dim, n_classes)

    @property
    def body(self):                                  # keep_fractions() expects .body
        return self.graph.body

    def node_features(self, x, conn):
        return self.graph.node_features(x, conn)

    def forward(self, x, conn, w, return_aux=False):
        h = F.dropout(self.graph.node_features(x, conn), self.graph.feat_dropout, self.training)
        g, aux = self.graph.body.embed(h, conn, w, return_aux=return_aux)
        z = torch.cat([F.dropout(g, self.drop, self.training), self.atc.features(x)], 1)
        out = self.head(z)
        return (out, aux) if return_aux else out
