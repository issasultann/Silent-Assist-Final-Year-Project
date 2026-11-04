"""Dense (batched-tensor) SFE-GAT, numerically equivalent to ``sfegat.model.SFEGAT``.

Why it exists: every BCI IV-2a graph has exactly 22 nodes, so a batch can be held as
dense tensors ``x [B, 22, F]`` and ``adj [B, 22, 22]`` instead of PyG's sparse
``edge_index``. The maths below re-implements PyG 2.8 ``GATv2Conv`` (concat heads,
LeakyReLU 0.2, self-loops added, softmax over incoming edges), ``GCNConv``
(``add_remaining_self_loops`` with fill 1, symmetric degree normalisation at the
target) and node-level ``BatchNorm1d`` exactly. On CPU this is roughly an order of
magnitude faster than the scatter-based PyG path, which made Plan A affordable on the
4-core laptop.

The parameter names and shapes are IDENTICAL to ``model.SFEGAT`` so a state_dict moves
between the two (and on to the JS export) unchanged. ``tests/test_dense_equivalence.py``
checks eval-mode logits and per-block edge sets against the PyG model.

Adjacency convention: ``adj[b, i, j]`` is the weight of the directed edge j -> i
(i = target, the node that aggregates). Zero means "no edge". The PLV graph is
symmetric, so this only matters after a training-time Monte Carlo mask, which samples
each directed edge independently (as the sparse model does).

Extra switches (all default OFF = P0, paper-literal):
- ``residual``    : V1, released code (``conv(x).relu() + x``) before BN.
- ``recon``       : V6, the forward also returns a GAE reconstruction loss
                    (PyG ``GAE.recon_loss`` form: BCE on existing edges vs non-edges).
- ``straight_through`` : V7, mask m = hard + P - P.detach() multiplies the edge
                    weights fed to the next GCN and re-weights the next GATv2's
                    attention (alpha' = alpha*m / sum alpha*m), giving the GAE a gradient.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_NODES = 22


class DenseGATv2(nn.Module):
    """PyG GATv2Conv(in, out, heads, concat=True) on dense [B, N, F] input."""

    def __init__(self, in_dim, out_dim, heads=4, negative_slope=0.2, root=False):
        super().__init__()
        self.heads, self.out_dim, self.ns = heads, out_dim, negative_slope
        # root=True: PyG GATv2Conv(residual=True) -- adds W_res x_i so a node keeps its
        # own features instead of only a neighbour average (SFE-GAT+, not in the paper).
        self.res = nn.Linear(in_dim, heads * out_dim, bias=False) if root else None
        self.lin_l = nn.Linear(in_dim, heads * out_dim)
        self.lin_r = nn.Linear(in_dim, heads * out_dim)
        self.att = nn.Parameter(torch.empty(1, heads, out_dim))
        self.bias = nn.Parameter(torch.empty(heads * out_dim))
        self.reset_parameters()

    def reset_parameters(self):
        # Same initialisers as PyG: glorot for lin_l/lin_r/att, zeros for biases.
        for lin in (self.lin_l, self.lin_r):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
        nn.init.xavier_uniform_(self.att.view(self.heads, self.out_dim).unsqueeze(0))
        nn.init.zeros_(self.bias)

    def forward(self, x, conn, edge_scale=None):
        """x [B,N,F]; conn [B,N,N] bool (edge j->i) WITHOUT self-loops.

        edge_scale (V7 only): [B,N,N] multiplicative weights on non-self edges.
        """
        B, N, _ = x.shape
        H, C = self.heads, self.out_dim
        xl = self.lin_l(x).view(B, N, H, C)                     # source (x_j)
        xr = self.lin_r(x).view(B, N, H, C)                     # target (x_i)
        e = F.leaky_relu(xr.unsqueeze(2) + xl.unsqueeze(1), self.ns)  # [B,i,j,H,C]
        # att . e per head as ONE GEMM against a block-diagonal [H*C, H] matrix
        # (same value as (e * att).sum(-1); ~3x faster forward+backward on CPU).
        W = (self.att.view(H, C, 1) * torch.eye(H, dtype=x.dtype, device=x.device)
             .view(H, 1, H)).reshape(H * C, H)
        s = (e.reshape(-1, H * C) @ W).view(B, N, N, H)        # [B,i,j,H]
        eye = torch.eye(N, dtype=torch.bool, device=x.device)
        allowed = conn | eye                                    # PyG adds self-loops
        s = s.masked_fill(~allowed.unsqueeze(-1), float("-inf"))
        alpha = torch.softmax(s, dim=2)                         # over sources j
        if edge_scale is not None:                              # V7 re-weighting
            w = torch.where(eye, torch.ones_like(edge_scale), edge_scale).unsqueeze(-1)
            alpha = alpha * w
            alpha = alpha / alpha.sum(2, keepdim=True).clamp_min(1e-16)
        out = torch.einsum("bijh,bjhc->bihc", alpha, xl).reshape(B, N, H * C)
        if self.res is not None:
            out = out + self.res(x)
        return out + self.bias


class DenseGCN(nn.Module):
    """PyG GCNConv(in, out) with optional edge weights, dense."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, w):
        """w [B,N,N] edge weights (target i, source j), zero diagonal."""
        N = x.shape[1]
        a = w + torch.eye(N, dtype=w.dtype, device=w.device)   # remaining self-loops, fill 1
        deg = a.sum(2)                                          # in-degree at target
        dinv = deg.clamp_min(1e-12).pow(-0.5)
        a = dinv.unsqueeze(2) * a * dinv.unsqueeze(1)
        return torch.bmm(a, self.lin(x)) + self.bias


def _bn(bn, x):
    B, N, F_ = x.shape
    return bn(x.reshape(B * N, F_)).view(B, N, F_)


class DenseEvoBlock(nn.Module):
    def __init__(self, dim=128, hidden=32, heads=4, bottleneck=32, residual=False,
                 eta=0.5, gcn_edge_weight=True, straight_through=False, root=False):
        super().__init__()
        self.gat = DenseGATv2(dim, hidden, heads, root=root)
        self.bn = nn.BatchNorm1d(hidden * heads)
        self.enc = DenseGCN(hidden * heads, bottleneck)
        self.bn_z = nn.BatchNorm1d(bottleneck)
        self.residual, self.eta = residual, eta
        self.gcn_edge_weight, self.st = gcn_edge_weight, straight_through

    def forward(self, x, conn, w, scale=None):
        h = F.relu(self.gat(x, conn, scale))                    # Eq. 12
        if self.residual:
            h = h + x
        h = _bn(self.bn, h)                                     # Eqs. 13-14
        gw = (w if self.gcn_edge_weight else conn.to(h.dtype))
        if scale is not None:
            gw = gw * scale
        z = _bn(self.bn_z, F.relu(self.enc(h, gw)))             # Eq. 15 (+BN32)
        p = torch.sigmoid(torch.bmm(z, z.transpose(1, 2)))      # Eq. 16, all pairs
        thr = torch.rand_like(p) if self.training else torch.full_like(p, self.eta)
        keep = conn & (p > thr)                                 # Eqs. 17-18
        return h, keep, w * keep.to(w.dtype), p, z


class DenseSFEGAT(nn.Module):
    def __init__(self, in_dim=8, hidden=32, heads=4, n_blocks=3, n_classes=4,
                 dropout=0.5, residual=False, eta=0.5, gcn_edge_weight=True,
                 evolve=True, straight_through=False, readout="mean", root=False):
        super().__init__()
        d = hidden * heads
        self.readout = readout   # "mean" = Eq. 22; "flatten" = SFE-GAT+ (keeps channel identity)
        self.stem = DenseGATv2(in_dim, hidden, heads, root=root)
        self.blocks = nn.ModuleList([DenseEvoBlock(d, hidden, heads, 32, residual, eta,
                                                   gcn_edge_weight, straight_through, root)
                                     for _ in range(n_blocks)])
        self.cls_gat = DenseGATv2(d, hidden, heads, root=root)
        self.cls_bn = nn.BatchNorm1d(d)
        self.dropout = dropout
        self.lin = nn.Linear(d * (N_NODES if readout == "flatten" else 1), n_classes)
        self.evolve, self.st = evolve, straight_through

    def forward(self, x, conn, w, return_aux=False):
        g, aux = self.embed(x, conn, w, return_aux)
        g = F.dropout(g, p=self.dropout, training=self.training)  # Eq. 23
        out = self.lin(g)                                        # Eq. 24
        return (out, aux) if return_aux else out

    def embed(self, x, conn, w, return_aux=False):
        """Everything up to the readout (Eq. 22): returns (g [B, D or 22*D], aux|None)."""
        x = self.stem(x, conn)
        recon, keeps, scale = [], [conn], None
        for blk in self.blocks:
            h, keep, w_new, p, _ = blk(x, conn, w, scale)
            if return_aux:
                recon.append(_recon_loss(p, conn))
            x = h
            if self.evolve:
                if self.st:
                    hard = keep.to(p.dtype)
                    scale = (hard + p - p.detach()) * conn.to(p.dtype)
                else:
                    conn, w = keep, w_new
            keeps.append(keep if self.evolve else conn)
        if self.st and scale is not None:
            x = _bn(self.cls_bn, F.relu(self.cls_gat(x, conn, scale)))
        else:
            x = _bn(self.cls_bn, F.relu(self.cls_gat(x, conn)))   # Eqs. 20-21
        g = x.mean(1) if self.readout == "mean" else x.flatten(1)   # Eq. 22
        if return_aux:
            return g, {"recon": torch.stack(recon).mean() if recon else None, "keeps": keeps}
        return g, None


def _recon_loss(p, conn, eps=1e-15):
    """GAE reconstruction BCE: existing edges positive, every other off-diagonal pair
    negative (PyG samples as many negatives as positives; we use all of them, averaged
    separately, which is the expectation of that estimator)."""
    N = conn.shape[-1]
    off = ~torch.eye(N, dtype=torch.bool, device=conn.device)
    pos = conn & off
    neg = (~conn) & off
    lp = -torch.log(p[pos] + eps).mean() if pos.any() else p.sum() * 0
    ln = -torch.log(1 - p[neg] + eps).mean() if neg.any() else p.sum() * 0
    return lp + ln


def to_dense(H, edge_index, edge_weight=None):
    """Lists from ``graph.zscore_threshold`` -> (x [n,22,B], conn [n,22,22] bool,
    w [n,22,22] float32). edge_index[k][0] = source, [1] = target."""
    import numpy as np
    n = len(H)
    conn = np.zeros((n, N_NODES, N_NODES), dtype=bool)
    w = np.zeros((n, N_NODES, N_NODES), dtype=np.float32)
    for k in range(n):
        src, dst = edge_index[k]
        conn[k, dst, src] = True
        w[k, dst, src] = 1.0 if edge_weight is None else edge_weight[k]
    return (torch.as_tensor(np.asarray(H), dtype=torch.float32),
            torch.as_tensor(conn), torch.as_tensor(w))


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
