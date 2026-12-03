"""SFE-GAT+ (ours) and Euclidean Alignment: invariants, shapes, parameter counts."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))
torch = pytest.importorskip("torch")

from sfegat import align  # noqa: E402
from sfegat.plus_nets import (EEGNet, GraphSpatial, SFEGATDual, SFEGATPlus, build,  # noqa: E402
                              n_params)

CONFIG = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "configs", "improve.yaml"))


def test_ea_mean_cov_is_identity():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((22, 22))
    X = np.einsum("cd,ndt->nct", A, rng.standard_normal((40, 22, 300)))
    Xa = align.fit_apply(X)
    assert np.allclose(align.mean_cov(Xa), np.eye(22), atol=1e-8)


def test_ea_online_uses_only_first_trials():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((30, 22, 200))
    P1 = align.online_fit(X, 10)
    X2 = X.copy()
    X2[10:] *= 5.0                       # later trials must not change the fit
    assert np.allclose(P1, align.online_fit(X2, 10))


def _batch(B=4, T=500):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, 22, T, generator=g)
    conn = torch.rand(B, 22, 22, generator=g) > 0.6
    conn = conn | conn.transpose(1, 2)
    conn &= ~torch.eye(22, dtype=torch.bool)
    return x, conn, conn.float()


def test_sfegat_plus_shapes_and_params():
    torch.manual_seed(0)
    m = SFEGATPlus(f1=8, kernel=31, spatial_maps=2, n_seg=4,
                   body={"hidden": 32, "heads": 4, "n_blocks": 3, "root": True,
                         "readout": "flatten"})
    x, conn, w = _batch()
    out, aux = m(x, conn, w, return_aux=True)
    assert out.shape == (4, 4)
    assert len(aux["keeps"]) == 4        # input graph + one per evolution block
    assert m.node_features(x, conn).shape == (4, 22, 64)
    assert n_params(m) == 256_780   # front end 8,168 + SFE-GAT body 248,612 (hand-checked)


def test_graph_spatial_respects_plv_support():
    """A node's output may depend only on itself and its PLV neighbours."""
    torch.manual_seed(0)
    gs = GraphSpatial(f1=2, s=1).eval()
    x = torch.randn(1, 2, 22, 50, requires_grad=True)
    conn = torch.zeros(1, 22, 22, dtype=torch.bool)
    conn[0, 3, 5] = conn[0, 5, 3] = True
    y = gs(x, conn)
    y[0, :, 3].sum().backward()
    touched = (x.grad[0].abs().sum((0, 2)) > 0).nonzero().flatten().tolist()
    assert touched == [3, 5]


def test_eegnet_shapes_and_params():
    m = EEGNet(T=500, kernel=32)
    x, conn, w = _batch()
    assert m(x).shape == (4, 4)
    assert n_params(m) == 2_164     # hand-checked: Lawhern EEGNet-8,2 at T=500


def test_build_filters_keys():
    spec = {"arch": "eegnet", "f1": 8, "d": 2, "f2": 16, "kernel": 32, "dropout": 0.5,
            "spatial_maps": 2, "body": None}
    assert isinstance(build(spec, 500), EEGNet)


def test_dual_branch_shapes_and_params():
    torch.manual_seed(0)
    spec = {"arch": "sfegat_dual", "f1": 8, "kernel": 31, "spatial_maps": 2, "n_seg": 4,
            "feat_dropout": 0.25,
            "body": {"hidden": 16, "heads": 2, "n_blocks": 3, "root": True, "readout": "flatten"},
            "eegnet": {"f1": 8, "d": 2, "f2": 16, "kernel": 32, "dropout": 0.5}}
    m = build(spec, 500)
    x, conn, w = _batch()
    out, aux = m(x, conn, w, return_aux=True)
    assert out.shape == (4, 4) and aux["recon"] is not None
    # graph branch 30,856 (no own FC) + EEGNet features 1,200 + fused head (704+240)*4+4
    assert n_params(m) == 35_836


# ---------------------------------------------------------------- ATCNet port (2026-12-06)
def _variant_model(name):
    """cfg['model'] of an improve.yaml variant, merged as scripts/improve_results.py does."""
    yaml = pytest.importorskip("yaml")

    def merge(base, over):
        out = dict(base)
        for k, v in (over or {}).items():
            out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) else v
        return out
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    return merge(cfg["base"], cfg["variants"][name])["model"]


def test_atcnet_shapes_and_params():
    from sfegat.atcnet import ATCNet
    torch.manual_seed(0)
    m = build(_variant_model("atcnet"), 500)
    assert type(m) is ATCNet and not hasattr(m, "body")
    x, conn, w = _batch(B=3)
    out, aux = m(x, conn, w, return_aux=True)
    assert out.shape == (3, 4) and aux == {"recon": None}
    assert m(x).shape == (3, 4)                      # conn / w are not needed
    assert m.features(x).shape == (3, 32)
    assert m.n_steps == 17                           # 500 -> /4 -> 125 -> /7 -> 17; windows of 13
    # conv block 17,760 + 5 windows x (LayerNorm 64 + MHA 2,128 + TCN 16,768 + dense 132)
    assert n_params(m) == 113_220
    # the authors' own setting (250 Hz, 1125 samples, kernel 64, first pool 8) gives the
    # 113,732 parameters published in the EEG-ATCNet README
    orig = ATCNet(T=1125, kernel=64, pool1=8)
    assert n_params(orig) == 113_732 and orig.n_steps == 20


def test_atcnet_max_norm_projection():
    """Keras max_norm(0.6): one norm per output filter, one per depth multiplier (depthwise)."""
    from sfegat.atcnet import ATCNet
    torch.manual_seed(0)
    m = ATCNet(T=500)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(10.0)                             # push every kernel norm far above 0.6
    m(_batch(B=3)[0])
    c = m.conv
    norms = [c.temporal.weight.flatten(1).norm(dim=1), c.conv.weight.flatten(1).norm(dim=1),
             c.depthwise.weight.view(16, 2, 22).transpose(0, 1).flatten(1).norm(dim=1)]
    norms += [k.weight.flatten(1).norm(dim=1) for k in m.tcn.modules()
              if isinstance(k, torch.nn.Conv1d)]
    assert len(norms) == 3 + 5 * 4 and norms[2].shape == (2,)
    for n in norms:
        assert torch.allclose(n, torch.full_like(n, 0.6), atol=1e-5)


def test_atcnet_tcn_is_causal_with_19_step_field():
    from sfegat.atcnet import ATCNet
    torch.manual_seed(0)
    tcn = ATCNet(T=500).tcn[0].eval()
    x = torch.randn(1, 32, 30, requires_grad=True)
    tcn(x)[0, :, 25].sum().backward()
    assert (x.grad[0].abs().sum(0) > 0).nonzero().flatten().tolist() == list(range(7, 26))
    x13 = torch.randn(1, 32, 13, requires_grad=True)  # one window: the last step sees all 13
    tcn(x13)[0, :, -1].sum().backward()
    assert bool((x13.grad[0].abs().sum(0) > 0).all())


def test_atc_dual_shapes_params_and_recon():
    from sfegat.atcnet import SFEGATAtcDual
    torch.manual_seed(0)
    m = build(_variant_model("atc_dual_recon"), 500)
    assert type(m) is SFEGATAtcDual and m.body is m.graph.body
    x, conn, w = _batch(B=3)
    out, aux = m(x, conn, w, return_aux=True)
    assert out.shape == (3, 4) and m(x, conn, w).shape == (3, 4)
    assert aux["recon"] is not None and aux["recon"].ndim == 0 and len(aux["keeps"]) == 4
    assert m.node_features(x, conn).shape == (3, 22, 64)
    # graph branch 30,856 (no own FC) + ATCNet branch 112,560 (no per-window dense)
    # + fused head (704 + 32) * 4 + 4 = 2,948
    assert n_params(m) == 146_364


def test_build_old_arch_names_unchanged():
    """The old arch names still give the old classes, with the parameter counts recorded
    before the ATCNet edit (2026-12-06)."""
    old = {"plus": (SFEGATPlus, 256_780), "plus_mean": (SFEGATPlus, 246_028),
           "plus_noroot": (SFEGATPlus, 183_052), "small_recon": (SFEGATPlus, 33_676),
           "eegnet": (EEGNet, 2_164), "dual_recon": (SFEGATDual, 35_836)}
    for v, (cls, n) in old.items():
        torch.manual_seed(0)
        m = build(_variant_model(v), 500)
        assert type(m) is cls and n_params(m) == n, v
    with pytest.raises(ValueError):
        build({"arch": "no_such_arch"}, 500)
