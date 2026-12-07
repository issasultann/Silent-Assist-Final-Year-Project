"""v2 (calibration-free / few-shot) helpers: few-shot sampling and label-free AdaBN."""
import numpy as np
import torch

from sfegat import plus_train as pt
from sfegat.plus_nets import EEGNet


def test_few_shot_idx_k_per_class_deterministic():
    y = np.repeat(np.arange(4), 72)
    for k in (5, 10, 20, 72):
        idx = pt.few_shot_idx(y, k, seed=123)
        assert len(idx) == 4 * k and len(set(idx)) == 4 * k
        assert all((y[idx] == c).sum() == k for c in range(4))
        assert np.array_equal(idx, pt.few_shot_idx(y, k, seed=123))
    assert not np.array_equal(pt.few_shot_idx(y, 5, 1), pt.few_shot_idx(y, 5, 2))


def test_three_seed_draws_cover_more_than_k_trials():
    """Each seed draws its OWN k trials (seed 1000 s + 100 seed + k, as scripts/improve_results.py), so
    a 3-seed ensemble at k < 72 has seen more than k distinct trials per class (report §6.8, caveat 2)."""
    y = np.repeat(np.arange(4), 72)
    for s in (1, 9):
        for k in (5, 10, 20, 72):
            union = set()
            for seed in (0, 1, 2):
                union |= set(pt.few_shot_idx(y, k, 1000 * s + 100 * seed + k).tolist())
            per_class = [sum(1 for i in union if y[i] == c) for c in range(4)]
            assert all(k <= n <= min(3 * k, 72) for n in per_class)
            assert all(n > k for n in per_class) if k < 72 else per_class == [72] * 4


def _data(n=40, T=600, shift=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(n, 22, T, generator=g) * 3.0 + shift,
            "conn": torch.zeros(n, 22, 22, dtype=torch.bool), "w": torch.zeros(n, 22, 22),
            "y": torch.zeros(n, dtype=torch.long)}


def _bn(model):
    return [b for b in model.modules() if isinstance(b, torch.nn.BatchNorm2d)][0]


def test_adabn_uses_no_labels_and_updates_bn():
    cfg = {"data": {"crop": 500, "test_crops": 3}, "model": {"arch": "eegnet"}}
    torch.manual_seed(0)
    m = EEGNet(T=500)
    m.eval()
    before = _bn(m).running_mean.clone()
    d = _data(shift=2.0)
    a1 = pt.adabn(m, d, cfg)
    a2 = pt.adabn(m, dict(d, y=torch.randint(0, 4, (len(d["y"]),))), cfg)   # other labels
    assert torch.equal(_bn(m).running_mean, before)                 # original model untouched
    assert not torch.allclose(_bn(a1).running_mean, before)         # statistics re-estimated
    l1, l2 = pt.predict(a1, d, cfg), pt.predict(a2, d, cfg)
    assert np.allclose(l1, l2)                                      # labels play no role
    assert l1.shape == (40, 4) and not a1.training
