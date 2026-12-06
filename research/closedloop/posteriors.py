"""Decoder posteriors on BCI IV-2a session E, read from earlier runs (nothing is retrained).

Calibration: one temperature per decoder (Guo et al., ICML 2017), fitted by NLL on the
session-T CV fold-0 held-out trials (StratifiedKFold(4, shuffle, rs=0), 72 per subject, pooled
over the 9 subjects). Session E is never used to fit anything here.

Decoders (names are the report's labels):
  "TS+LR+EA", "FB-TS+LR+EA"      classic Riemannian baselines   runs/*-improve-classic
  "EEGNet+EA"                    CNN baseline, seed 0            runs/*-improve-sd-eegnet
  "SFE-GAT+ (scratch)"           plus_recon, 3-seed logit mean   runs/*-improve-sd-final
  "SFE-GAT+ (pretrain+FT)"       plus_recon LOSO-pretrain + FT   runs/*-improve-ft-*
  "Hybrid"                       pre-registered: 1/2 softmax(headline SFE-GAT+) + 1/2 FB-TS+LR+EA
GPU decoders (added 2026-12-07, after the Kaggle T4 run; runs/cloud-v1/runs, verified by
scripts/verify_cloud_runs.py):
  "ATC-dual SFE-GAT+ (GPU)"      atc_dual_recon (the R1-selected GNN), 5-seed logit mean
  "ATCNet (GPU)"                 ATCNet baseline, 5-seed logit mean
  "Hybrid GPU (ATC-dual + FB-TS)" the same pre-registered 1/2 + 1/2 rule, headline = from-scratch
                                 atc_dual_recon (its T-CV 76.58 beat pretrain+FT's 75.50, rule R4)
"""
import glob
import os

import numpy as np

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
RUNS = os.path.join(RESEARCH, "runs")
CLASSIC = "20261205-143254-improve-classic"
CV_SELECT = "20261205-144050-improve-cv-select"
SD_SCRATCH = "20261205-153322-improve-sd-final"
SD_EEGNET = "20261205-165132-improve-sd-eegnet"
FTCV = "20261206-030132-improve-ftcv-ft"
FT_GLOB = "*-improve-ft-ft*"
GPU_CV = os.path.join("cloud-v1", "runs", "20261206-234244-improve-cv-select4")
GPU_SD = os.path.join("cloud-v1", "runs", "20261207-011409-improve-sd-final5")
GPU_NAMES = {"ATC-dual SFE-GAT+ (GPU)": "atc_dual_recon", "ATCNet (GPU)": "atcnet"}
SUBJECTS = tuple(range(1, 10))

_LABELS = {}


def labels(s, session):
    if (s, session) not in _LABELS:
        import sys
        sys.path.insert(0, RESEARCH)
        from sfegat import data
        _LABELS[(s, session)] = np.asarray(data.load_subject(s, session, tmin=2.0, tmax=2.1)[1])
    return _LABELS[(s, session)]


def fold0_labels(s):
    from sklearn.model_selection import StratifiedKFold
    y = labels(s, "T")
    va = list(StratifiedKFold(4, shuffle=True, random_state=0).split(y, y))[0][1]
    return y[va]


def log_softmax(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def _classic(name, kind, s):
    return np.log(np.clip(np.load(os.path.join(RUNS, CLASSIC, f"{name}_{kind}_A{s:02d}_proba.npy")),
                          1e-12, None))


def _deep(dirs, variant, s, fold):
    files = []
    for d in dirs:
        files += glob.glob(os.path.join(RUNS, d, f"{variant}_A{s:02d}_s*_f{fold}_logits.npy"))
    if not files:
        return None, 0
    return log_softmax(np.mean([np.load(f) for f in sorted(files)], 0)), len(files)


def ft_dirs():
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(RUNS, FT_GLOB)) if os.path.isdir(d))


def raw(name, s):
    """(logp_E [288,4], logp_cv [72,4], n_seeds) for decoder ``name`` and subject ``s``."""
    if name == "TS+LR+EA":
        return _classic("ts_lr_ea", "sd", s), _classic("ts_lr_ea", "cv", s), 1
    if name == "FB-TS+LR+EA":
        return _classic("fbts_lr_ea", "sd", s), _classic("fbts_lr_ea", "cv", s), 1
    if name == "EEGNet+EA":
        e, n = _deep([SD_EEGNET], "eegnet", s, "None")
        return e, _deep([CV_SELECT], "eegnet", s, 0)[0], n
    if name == "SFE-GAT+ (scratch)":
        e, n = _deep([SD_SCRATCH], "plus_recon", s, "None")
        return e, _deep([CV_SELECT], "plus_recon", s, 0)[0], n
    if name == "SFE-GAT+ (pretrain+FT)":
        e, n = _deep(ft_dirs(), "plus_recon", s, "None")
        return e, _deep([FTCV], "plus_recon", s, 0)[0], n
    if name in GPU_NAMES:
        e, n = _deep([GPU_SD], GPU_NAMES[name], s, "None")
        return e, _deep([GPU_CV], GPU_NAMES[name], s, 0)[0], n
    if name.startswith("Hybrid"):
        if name.startswith("Hybrid GPU"):
            base = "ATC-dual SFE-GAT+ (GPU)"
        else:
            base = "SFE-GAT+ (pretrain+FT)" if "FT" in name else "SFE-GAT+ (scratch)"
        ge, gc, n = raw(base, s)
        fe, fc, _ = raw("FB-TS+LR+EA", s)
        mix = lambda a, b: np.log(0.5 * np.exp(a) + 0.5 * np.exp(b))   # noqa: E731
        return mix(ge, fe), mix(gc, fc), n
    raise KeyError(name)


def fit_temperature(logp, y):
    """Grid-search NLL temperature on pooled session-T CV trials (no session E)."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 400))
    nll = [-(log_softmax(logp / t)[np.arange(len(y)), y]).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def load(name, subjects=SUBJECTS):
    """Calibrated posteriors. Returns dict with E probs, labels, temperature and E accuracy."""
    rawd = {s: raw(name, s) for s in subjects}
    missing = [s for s in subjects if rawd[s][0] is None or rawd[s][1] is None]
    if missing:
        raise FileNotFoundError(f"{name}: no logits for subjects {missing}")
    cv = np.concatenate([rawd[s][1] for s in subjects])
    ycv = np.concatenate([fold0_labels(s) for s in subjects])
    T = fit_temperature(cv, ycv)
    out = {"name": name, "temperature": T, "P": {}, "y": {}, "acc": {}, "n_seeds": {}}
    for s in subjects:
        P = np.exp(log_softmax(rawd[s][0] / T))
        y = labels(s, "E")
        out["P"][s], out["y"][s] = P, y
        out["acc"][s] = float((P.argmax(1) == y).mean())
        out["n_seeds"][s] = rawd[s][2]
    out["cv_acc"] = float((cv.argmax(1) == ycv).mean())
    return out
