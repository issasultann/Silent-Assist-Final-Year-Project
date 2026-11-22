"""Sanity check: is our IV-2a data pipeline sound? (2026-11-22)

Standard non-deep pipelines, fit on session T, tested once on session E, per subject.
Every pipeline and hyperparameter is fixed in advance (no selection on E, no tuning);
ALL of them are reported. If the classic methods land near their published range on
our loader, the loader/windowing/labels are fine and the SFE-GAT gap is in the
method; if they are also near 50 %, the data pipeline is suspect.

Pipelines (each run on two pre-registered windows: 2-6 s = our SFE-GAT window,
and 2.5-4.5 s = the classic FBCSP window, 0.5-2.5 s after the cue):
  fbcsp_lda   8 bands 8-40 Hz (4 Hz, Butterworth N=4, zero-phase), mne CSP 4 comps
              per band (log-var, ledoit_wolf), 32 feats -> shrinkage LDA
  ts_lr       8-30 Hz, OAS covariance, Riemannian tangent space -> LogisticRegression
  mdm         8-30 Hz, OAS covariance, Riemannian minimum distance to mean
  logvar_lda  8-30 Hz, per-channel log variance (22 feats) -> shrinkage LDA
Plus our own SFE-GAT node features from cache/ (2-6 s only):
  psd_slda      paper PSD features (uV^2, no log), flattened 176 -> shrinkage LDA
  logpsd_slda   log10 of the same                                   -> shrinkage LDA

Writes runs/<stamp>-sanity-classic/{config.json,results.json} and prints a table.
"""
import json
import os
import platform
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))
from sfegat import data, preprocess  # noqa: E402

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
SEED = 0
WINDOWS = {"w2-6": (2.0, 6.0), "w2.5-4.5": (2.5, 4.5)}
BANDS = preprocess.band_edges()  # 8 x 4 Hz, 8..40


def slda():
    return LDA(solver="lsqr", shrinkage="auto")


def fbcsp_feats(Xtr, ytr, Xte):
    from mne.decoding import CSP
    ftr, fte = [], []
    for lo, hi in BANDS:
        a, b = preprocess.bandpass(Xtr, lo, hi, 4), preprocess.bandpass(Xte, lo, hi, 4)
        csp = CSP(n_components=4, reg="ledoit_wolf", log=True, norm_trace=False)
        ftr.append(csp.fit_transform(a, ytr))
        fte.append(csp.transform(b))
    return np.hstack(ftr), np.hstack(fte)


def run_signal_pipelines(Xtr, ytr, Xte):
    from pyriemann.classification import MDM
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    out = {}
    ftr, fte = fbcsp_feats(Xtr, ytr, Xte)
    out["fbcsp_lda"] = slda().fit(ftr, ytr).predict(fte)
    a, b = preprocess.bandpass(Xtr, 8, 30, 4), preprocess.bandpass(Xte, 8, 30, 4)
    ctr = Covariances("oas").fit_transform(a)
    cte = Covariances("oas").fit_transform(b)
    ts = make_pipeline(TangentSpace(metric="riemann"),
                       LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))
    out["ts_lr"] = ts.fit(ctr, ytr).predict(cte)
    out["mdm"] = MDM(metric="riemann").fit(ctr, ytr).predict(cte)
    lv_tr, lv_te = np.log(a.var(-1)), np.log(b.var(-1))
    out["logvar_lda"] = slda().fit(lv_tr, ytr).predict(lv_te)
    return out


def run_feature_pipelines(s):
    T = np.load(os.path.join(RESEARCH, "cache", f"A{s:02d}T_paper.npz"))
    E = np.load(os.path.join(RESEARCH, "cache", f"A{s:02d}E_paper.npz"))
    Htr, Hte = T["H"].reshape(len(T["H"]), -1), E["H"].reshape(len(E["H"]), -1)
    out = {}
    out["psd_slda"] = make_pipeline(StandardScaler(), slda()).fit(Htr, T["y"]).predict(Hte)
    out["logpsd_slda"] = make_pipeline(StandardScaler(), slda()).fit(
        np.log10(Htr), T["y"]).predict(np.log10(Hte))
    return out, T["y"], E["y"]


def kappa(acc):
    return (acc - 0.25) / 0.75


def main():
    import mne
    import pyriemann
    import sklearn
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESEARCH, "runs", f"{stamp}-sanity-classic")
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"script": os.path.basename(__file__), "seed": SEED, "windows": WINDOWS,
                   "bands": BANDS, "protocol": "fit T, test E once, per subject; no tuning",
                   "python": sys.version, "platform": platform.platform(),
                   "mne": mne.__version__, "pyriemann": pyriemann.__version__,
                   "sklearn": sklearn.__version__, "numpy": np.__version__}, f, indent=2)
    np.random.seed(SEED)
    res = {}  # name -> {subject: [correct, total]}
    for s in data.SUBJECTS:
        t0 = time.time()
        for wname, (t0w, t1w) in WINDOWS.items():
            Xtr, ytr, _ = data.load_subject(s, "T", tmin=t0w, tmax=t1w)
            Xte, yte, _ = data.load_subject(s, "E", tmin=t0w, tmax=t1w)
            for name, pred in run_signal_pipelines(Xtr, ytr, Xte).items():
                res.setdefault(f"{name}@{wname}", {})[s] = [int((pred == yte).sum()), len(yte)]
        fp, _, yE = run_feature_pipelines(s)
        for name, pred in fp.items():
            res.setdefault(f"{name}@w2-6", {})[s] = [int((pred == yE).sum()), len(yE)]
        line = "  ".join(f"{k}={v[s][0] / v[s][1]:.3f}" for k, v in res.items())
        print(f"A{s:02d} ({time.time() - t0:.0f}s) {line}", flush=True)

    summary = {}
    for k, v in res.items():
        accs = [c / n for c, n in v.values()]
        corr, tot = sum(c for c, _ in v.values()), sum(n for _, n in v.values())
        summary[k] = {"per_subject": {f"A{s:02d}": v[s] for s in v},
                      "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
                      "mean_kappa": float(kappa(np.mean(accs))), "correct": corr, "total": tot}
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nrun_dir", run_dir)
    print(f"{'pipeline':<26s}" + "".join(f"  A{s:02d}" for s in data.SUBJECTS) + "    mean  kappa")
    for k, m in summary.items():
        row = "".join(f" {100 * c / n:4.0f}" for c, n in m["per_subject"].values())
        print(f"{k:<26s}{row}   {100 * m['mean_acc']:5.2f}  {m['mean_kappa']:.3f}")


if __name__ == "__main__":
    main()
