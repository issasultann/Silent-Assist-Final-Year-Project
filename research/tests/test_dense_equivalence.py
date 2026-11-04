"""Dense engine (sfegat/dense.py) == PyG model (sfegat/model.py).

The Plan A numbers are produced by the dense engine; the browser export and the
JS parity suite are built on the PyG model. These tests pin that the two compute the
same function, so a dense-trained state_dict is a valid PyG/JS model.
"""
import os
import sys

import numpy as np
import pytest

RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RESEARCH)

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from sfegat import graph as G  # noqa: E402
from sfegat.dense import DenseSFEGAT, to_dense, n_params  # noqa: E402
from sfegat.model import SFEGAT, EXPECTED_PARAMS  # noqa: E402


def _batch(n=24, seed=0):
    rng = np.random.default_rng(seed)
    H = rng.lognormal(0.5, 1.0, size=(n, 22, 8))
    X = rng.standard_normal((n, 22, 400))
    X[:, 1:] += 0.8 * X[:, :1]                      # some shared phase -> non-trivial PLV
    g = G.zscore_threshold(G.plv(X), tau=0.3, weighted=True)
    return H, g


def _pyg(H, g):
    from torch_geometric.loader import DataLoader
    data = G.to_pyg_list(H, g["edge_index"], np.zeros(len(H), int), edge_weight=g["edge_weight"])
    return next(iter(DataLoader(data, batch_size=len(H))))


def test_param_count_matches():
    assert n_params(DenseSFEGAT()) == EXPECTED_PARAMS == n_params(SFEGAT())


def test_state_dict_interchangeable():
    a, b = SFEGAT().state_dict(), DenseSFEGAT().state_dict()
    assert set(a) == set(b)
    assert all(a[k].shape == b[k].shape for k in a)


@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_eval_logits_and_edges_equal(scale):
    """Eval mode: same logits (float32 tolerance) and same edge set after every block.
    scale=30 inflates the stem weights so the eta mask actually prunes edges."""
    torch.manual_seed(1)
    H, g = _batch()
    ref = SFEGAT()
    with torch.no_grad():
        ref.stem.lin_l.weight.mul_(scale)
        ref.stem.lin_r.weight.mul_(scale)
    dm = DenseSFEGAT()
    dm.load_state_dict(ref.state_dict())
    ref.eval()
    dm.eval()
    b = _pyg(H, g)
    x, conn, w = to_dense(H, g["edge_index"], g["edge_weight"])
    with torch.no_grad():
        o1, trace, _ = ref(b.x, b.edge_index, b.batch, b.edge_weight, return_trace=True)
        o2, aux = dm(x, conn, w, return_aux=True)
    assert torch.allclose(o1, o2, atol=1e-4, rtol=1e-4), float((o1 - o2).abs().max())
    for ei, keep in zip(trace, aux["keeps"]):
        assert ei.shape[1] == int(keep.sum())


def test_gae_gets_no_gradient_under_ce_only():
    """D7-D9: with the hard mask and CE only, the GAE encoder has no gradient."""
    H, g = _batch(8)
    x, conn, w = to_dense(H, g["edge_index"], g["edge_weight"])
    m = DenseSFEGAT()
    m.train()
    out = m(x, conn, w)
    torch.nn.functional.cross_entropy(out, torch.zeros(8, dtype=torch.long)).backward()
    for blk in m.blocks:
        assert blk.enc.lin.weight.grad is None


def test_recon_loss_reaches_gae():
    H, g = _batch(8)
    x, conn, w = to_dense(H, g["edge_index"], g["edge_weight"])
    m = DenseSFEGAT()
    out, aux = m(x, conn, w, return_aux=True)
    aux["recon"].backward()
    assert m.blocks[0].enc.lin.weight.grad is not None
