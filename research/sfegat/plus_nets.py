"""SFE-GAT+ (ours) and deep baselines that work on raw (filtered, aligned) EEG.

None of this is in the SFE-GAT paper. Everything here is an SFE-GAT+ deviation or a
baseline, and is reported next to the paper-literal P0 numbers, never instead of them.

Why a new front end (evidence in docs/replication.md and docs/improving-results.md):
the paper's node features are fixed per-channel band powers. On our pipeline they cap a
linear classifier at about 52 % (T->E), while covariance methods that mix channels
(CSP, Riemannian tangent space) reach about 62-67 % on the same trials. Per-channel
power throws away the cross-channel (spatial-filter) information that motor imagery
depends on, and no GNN downstream of it can recover that.

``SFEGATPlus`` keeps the WHOLE SFE-GAT body (PLV graph, stem GATv2, L = 3 evolution
blocks of GATv2 -> BN -> GAE (GCN encoder, inner-product decoder) -> Monte Carlo edge
mask, then GATv2 + BN + readout + dropout + FC). Only the node features change: the
fixed filter-bank PSD (Eqs. 6-8) is replaced by a LEARNED, GRAPH-FILTERED band power:

  1. temporal filter bank: F1 learned FIR filters, shared by all channels
     (the learnable analogue of the 8 Butterworth bands);
  2. graph spatial filtering: for each band f and each of S spatial maps,
     y_i = sum_{j in N(i) or j = i} W[f, s, i, j] x_j, where N(i) is the trial's PLV
     graph (z > tau). W is learned and signed, so a node can become a local
     Laplacian-like / CSP-like spatial filter of its PLV neighbours. This is a graph
     convolution with a learnable adjacency (cf. DGCNN, Song et al., IEEE TAFFC 2018,
     doi:10.1109/TAFFC.2018.2817622), restricted to the paper's PLV topology;
  3. power: square -> mean over ``n_seg`` time segments -> log
     (the learnable analogue of Eqs. 7-8, with coarse time resolution).

``EEGNet`` (Lawhern et al., J. Neural Eng. 15:056013, 2018, doi:10.1088/1741-2552/aace8c)
is the standard compact CNN baseline. It is NOT a graph model; it is reported only
as a reference point.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dense import DenseSFEGAT, n_params  # noqa: F401  (n_params re-exported)

N = 22


class TemporalBank(nn.Module):
    """F1 learned FIR filters shared across channels. x [B,22,T] -> [B,F1,22,T]."""

    def __init__(self, f1=8, kernel=63):
        super().__init__()
        self.conv = nn.Conv2d(1, f1, (1, kernel), padding=(0, kernel // 2), bias=False)
        self.bn = nn.BatchNorm2d(f1)

    def forward(self, x):
        return self.bn(self.conv(x.unsqueeze(1)))


class GraphSpatial(nn.Module):
    """Signed learnable graph filter on the per-trial PLV support (plus self-loops).

    W [F1, S, 22, 22] is initialised to the identity on its first map and to small noise
    elsewhere, so training starts from 'each node = its own channel'.
    """

    def __init__(self, f1=8, s=2, init_noise=0.05):
        super().__init__()
        W = init_noise * torch.randn(f1, s, N, N)
        W[:, 0] += torch.eye(N)
        self.W = nn.Parameter(W)
        self.bn = nn.BatchNorm2d(f1 * s)
        self.f1, self.s = f1, s

    def forward(self, x, conn):
        """x [B,F1,22,T]; conn [B,22,22] bool (edge j->i at [i, j])."""
        B, _, _, T = x.shape
        eye = torch.eye(N, dtype=torch.bool, device=x.device)
        mask = (conn | eye).to(x.dtype)                         # [B,i,j]
        A = self.W.unsqueeze(0) * mask[:, None, None]           # [B,F1,S,i,j]
        y = torch.einsum("bfsij,bfjt->bfsit", A, x)             # [B,F1,S,22,T]
        return self.bn(y.reshape(B, self.f1 * self.s, N, T))


class LogPower(nn.Module):
    """[B,K,22,T] -> log mean power in n_seg equal time segments -> node feats [B,22,K*n_seg]."""

    def __init__(self, n_seg=4, eps=1e-6):
        super().__init__()
        self.n_seg, self.eps = n_seg, eps

    def forward(self, y):
        B, K, Nn, T = y.shape
        L = T // self.n_seg
        p = y[..., :L * self.n_seg].pow(2).reshape(B, K, Nn, self.n_seg, L).mean(-1)
        return torch.log(p + self.eps).permute(0, 2, 1, 3).reshape(B, Nn, K * self.n_seg)


class SFEGATPlus(nn.Module):
    """Learned graph-filtered band power -> the unchanged dense SFE-GAT body."""

    def __init__(self, f1=8, kernel=63, spatial_maps=2, n_seg=4, feat_dropout=0.25,
                 body=None):
        super().__init__()
        self.temporal = TemporalBank(f1, kernel)
        self.spatial = GraphSpatial(f1, spatial_maps)
        self.power = LogPower(n_seg)
        self.feat_dropout = feat_dropout
        body = dict(body or {})
        self.in_dim = f1 * spatial_maps * n_seg
        self.body = DenseSFEGAT(in_dim=self.in_dim, **body)
        self.node_norm = nn.LayerNorm(self.in_dim)

    def node_features(self, x, conn):
        h = self.power(self.spatial(self.temporal(x), conn))
        return self.node_norm(h)

    def forward(self, x, conn, w, return_aux=False):
        h = self.node_features(x, conn)
        h = F.dropout(h, self.feat_dropout, self.training)
        return self.body(h, conn, w, return_aux=return_aux)


class EEGNet(nn.Module):
    """EEGNet-F1,D (Lawhern 2018). x [B,22,T] -> logits. ``conn``/``w`` are ignored."""

    def __init__(self, n_classes=4, f1=8, d=2, f2=16, kernel=64, dropout=0.5, T=1000):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel), padding=(0, kernel // 2), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d, (N, 1), groups=f1, bias=False),   # depthwise spatial
            nn.BatchNorm2d(f1 * d), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, (1, 16), padding=(0, 8), groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, 1, bias=False),                    # separable
            nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        with torch.no_grad():
            k = self.block2(self.block1(torch.zeros(1, 1, N, T))).numel()
        self.fc = nn.Linear(k, n_classes)

    def features(self, x):
        return self.block2(self.block1(x.unsqueeze(1))).flatten(1)

    def forward(self, x, conn=None, w=None, return_aux=False):
        out = self.fc(self.features(x))
        return (out, {"recon": None}) if return_aux else out


class SFEGATDual(nn.Module):
    """Dual-branch SFE-GAT+ (ours): the SFE-GAT+ graph branch (PLV graph, 3 evolution
    blocks, readout) and an EEGNet-style temporal-spatial conv branch, trained jointly;
    their embeddings are concatenated before ONE linear classifier. Dual-branch fusion
    of a graph branch and a CNN branch follows e.g. DB-ATCNet (two branches, one head).
    """

    def __init__(self, graph=None, eegnet=None, T=500, n_classes=4):
        super().__init__()
        self.graph = SFEGATPlus(**(graph or {}))
        self.cnn = EEGNet(T=T, n_classes=n_classes, **(eegnet or {}))
        self.cnn.fc = nn.Identity()                  # branch output = EEGNet features
        with torch.no_grad():
            k = self.cnn.features(torch.zeros(1, N, T)).shape[1]
        b = self.graph.body
        d = b.lin.in_features
        self.drop = b.dropout
        b.lin = nn.Identity()                        # unused; the fused head replaces it
        self.head = nn.Linear(d + k, n_classes)

    @property
    def body(self):                                  # keep_fractions() expects .body
        return self.graph.body

    def node_features(self, x, conn):
        return self.graph.node_features(x, conn)

    def forward(self, x, conn, w, return_aux=False):
        h = F.dropout(self.graph.node_features(x, conn), self.graph.feat_dropout, self.training)
        g, aux = self.graph.body.embed(h, conn, w, return_aux=return_aux)
        z = torch.cat([F.dropout(g, self.drop, self.training), self.cnn.features(x)], 1)
        out = self.head(z)
        return (out, aux) if return_aux else out


def build(spec, T):
    """spec = cfg['model'] dict with 'arch' in {'sfegat_plus', 'eegnet', 'sfegat_dual',
    'atcnet', 'sfegat_atcdual'}. The last two live in sfegat/atcnet.py and take their
    ATCNet settings from spec['atcnet']."""
    arch = spec["arch"]
    keys = {"eegnet": ("f1", "d", "f2", "kernel", "dropout"),
            "sfegat_plus": ("f1", "kernel", "spatial_maps", "n_seg", "feat_dropout", "body")}
    if arch in ("atcnet", "sfegat_atcdual"):
        from .atcnet import ATCNet, SFEGATAtcDual    # lazy: atcnet.py imports this module
        if arch == "atcnet":
            return ATCNet(T=T, **(spec.get("atcnet") or {}))
        g = {k: spec[k] for k in keys["sfegat_plus"] if k in spec}
        return SFEGATAtcDual(graph=g, atcnet=spec.get("atcnet"), T=T)
    if arch == "sfegat_dual":
        g = {k: spec[k] for k in keys["sfegat_plus"] if k in spec}
        return SFEGATDual(graph=g, eegnet=spec.get("eegnet"), T=T)
    if arch not in keys:
        raise ValueError(arch)
    kw = {k: spec[k] for k in keys[arch] if k in spec}
    return EEGNet(T=T, **kw) if arch == "eegnet" else SFEGATPlus(**kw)
