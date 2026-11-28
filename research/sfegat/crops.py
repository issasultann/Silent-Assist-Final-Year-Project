"""Sliding-window crops of each trial (SFE-GAT+ augmentation, NOT in the paper).

Each 4-s trial window [2, 6) s is cut into K overlapping sub-windows of ``win`` seconds
every ``stride`` seconds. Every crop gets its own node features (same filter bank +
Welch + band integral as the paper, applied to the crop) and its own PLV graph. In
training each crop is a separate graph with the trial's label (K x more graphs); at
test time the K crop predictions of a trial are averaged (mean log-probability), so
the reported accuracy is still per trial, n = 288.

Cache: ``cache/A0sS_crops_w{win}_s{stride}_{variant}.npz`` with H [n, K, 22, 8] and
plv [n, K, 22, 22].
"""
import os

import numpy as np

from . import data as _data
from . import graph as _graph
from . import preprocess as _pp


def crop_offsets(win, stride, total=4.0, fs=_data.FS):
    n = int(round(win * fs))
    offs = np.arange(0, int(round(total * fs)) - n + 1, int(round(stride * fs)))
    return offs, n


def cache_path(subject, session, win, stride, variant):
    return os.path.join(_pp.DEFAULT_CACHE_DIR, "A%02d%s_crops_w%g_s%g_%s.npz"
                        % (int(subject), session, win, stride, variant))


def compute(subject, session, win=3.0, stride=0.25, variant="paper"):
    p = _pp.variant_params(variant)
    X, y, meta = _data.load_subject(subject, session)
    offs, n = crop_offsets(win, stride)
    Xc = np.stack([X[:, :, o:o + n] for o in offs], 1)              # [trials, K, 22, n]
    flat = Xc.reshape(-1, Xc.shape[2], n)
    nper = min(p["nperseg"], n)
    H = _pp.filterbank_psd(flat, order=p["order"], nperseg=nper, noverlap=p["noverlap"],
                           integration=p["integration"])
    P = _graph.plv(flat)
    K = len(offs)
    return {"H": H.reshape(len(y), K, 22, -1), "plv": P.reshape(len(y), K, 22, 22),
            "y": y, "offsets": offs, "win": np.float64(win), "stride": np.float64(stride)}


def load(subject, session, win=3.0, stride=0.25, variant="paper"):
    path = cache_path(subject, session, win, stride, variant)
    if not os.path.exists(path):
        np.savez(path, **compute(subject, session, win, stride, variant))
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
