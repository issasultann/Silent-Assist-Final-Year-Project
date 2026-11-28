"""Euclidean Alignment (EA) for cross-session EEG.

He & Wu, "Transfer Learning for Brain-Computer Interfaces: A Euclidean Space Data
Alignment Approach", IEEE TBME 67(2):399-410, 2020, doi:10.1109/TBME.2019.2913914
(arXiv:1808.05464).

For one session with trials X_k [C, T]:
    R = (1/n) sum_k X_k X_k^T / T          (arithmetic mean covariance)
    X~_k = R^{-1/2} X_k                    (so the mean covariance becomes I)

EA needs NO labels. It is fitted per session on that session's own trials. For the
evaluation session E this is transductive but label-free: it uses the unlabeled E
trials, which an online BCI also has once it has seen a short block of unlabeled
calibration data. ``online_fit`` gives the strictly causal version (R from the first
``n`` trials only), for reporting next to the transductive one.

NOT in the SFE-GAT paper. This is an SFE-GAT+ deviation and is labelled as such
everywhere it is used (docs/improving-results.md).
"""
import numpy as np


def mean_cov(X):
    """X [n, C, T] -> arithmetic mean of the per-trial sample covariances [C, C]."""
    X = np.asarray(X, dtype=np.float64)
    C = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
    return C.mean(0)


def inv_sqrtm(R, eps=1e-10):
    """Symmetric inverse square root via eigendecomposition."""
    w, V = np.linalg.eigh(0.5 * (R + R.T))
    w = np.clip(w, eps * w.max(), None)
    return (V * (1.0 / np.sqrt(w))) @ V.T


def fit(X):
    """Return the alignment matrix R^{-1/2} for the session X [n, C, T]."""
    return inv_sqrtm(mean_cov(X))


def online_fit(X, n_first):
    """Causal variant: R from the first ``n_first`` trials (in recording order) only."""
    return fit(np.asarray(X)[:n_first])


def apply(X, P):
    """X~ = P X for every trial. X [n, C, T], P [C, C]."""
    return np.einsum("cd,ndt->nct", P, np.asarray(X, dtype=np.float64))


def fit_apply(X):
    return apply(X, fit(X))
