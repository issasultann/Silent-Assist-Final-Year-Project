"""Protocol probe (2026-11-22): can the paper's 77.70 % SD number be MATCHED under a
different evaluation protocol than ours (fit T, test E once, last epoch)?

DIAGNOSTIC ONLY. Nothing here is a reported replication number; the official
protocol stays ADR-0001 D11/D13. The paper gives no validation set or model-selection
rule (docs/replication.md), so we probe the two common alternatives in the IV-2a
literature:

  --linear   fast, linear/Riemannian pipelines under 4 protocols (2-6 s window):
               TE    fit T, test E (our protocol)
               TCV   4-fold stratified CV inside session T
               ECV   4-fold stratified CV inside session E
               POOL  T+E pooled, 5-fold stratified random CV (mixes sessions)
             pipelines: psd_slda, logpsd_slda (paper node features), ts_lr
  --oracle   paper-literal P0 GNN trained on T for 500 epochs; session E is scored
             every 10 epochs and we report BOTH the last epoch (our protocol) and the
             best epoch chosen on E ("oracle epoch" = test-set model selection).

Writes runs/<stamp>-protocol-<mode>/{config.json, results.json}.
"""
import argparse
import json
import os
import platform
import sys
import time
import warnings
from multiprocessing import get_context

import numpy as np

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RESEARCH)
warnings.filterwarnings("ignore")
SUBJECTS = range(1, 10)


# ---------------------------------------------------------------- linear protocols
def _feats(s, sess):
    d = np.load(os.path.join(RESEARCH, "cache", f"A{s:02d}{sess}_paper.npz"))
    return d["H"].reshape(len(d["H"]), -1), d["y"]


def _covs(s, sess):
    from pyriemann.estimation import Covariances
    from sfegat import data, preprocess
    X, y, _ = data.load_subject(s, sess)
    return Covariances("oas").fit_transform(preprocess.bandpass(X, 8, 30, 4)), y


def _pipes():
    from pyriemann.tangentspace import TangentSpace
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    sl = lambda: LDA(solver="lsqr", shrinkage="auto")  # noqa: E731
    return {
        "psd_slda": ("psd", lambda: make_pipeline(StandardScaler(), sl())),
        "logpsd_slda": ("psd", lambda: make_pipeline(FunctionTransformer(np.log10),
                                                     StandardScaler(), sl())),
        "ts_lr": ("cov", lambda: make_pipeline(TangentSpace(metric="riemann"),
                                               LogisticRegression(C=1.0, max_iter=2000,
                                                                  random_state=0))),
    }


def _cv(make, X, y, k):
    from sklearn.model_selection import StratifiedKFold
    c = 0
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=0).split(X, y):
        c += int((make().fit(X[tr], y[tr]).predict(X[te]) == y[te]).sum())
    return c, len(y)


def linear(run_dir):
    res = {}
    for s in SUBJECTS:
        src = {"psd": {se: _feats(s, se) for se in "TE"}, "cov": {se: _covs(s, se) for se in "TE"}}
        for name, (kind, make) in _pipes().items():
            (XT, yT), (XE, yE) = src[kind]["T"], src[kind]["E"]
            r = res.setdefault(name, {p: {} for p in ("TE", "TCV", "ECV", "POOL")})
            r["TE"][s] = [int((make().fit(XT, yT).predict(XE) == yE).sum()), len(yE)]
            r["TCV"][s] = list(_cv(make, XT, yT, 4))
            r["ECV"][s] = list(_cv(make, XE, yE, 4))
            r["POOL"][s] = list(_cv(make, np.concatenate([XT, XE]), np.concatenate([yT, yE]), 5))
        print(f"A{s:02d} done", flush=True)
    out = {}
    print(f"\n{'pipeline':<13s}{'protocol':<6s}" + "".join(f"  A{s:02d}" for s in SUBJECTS) + "    mean")
    for name, prot in res.items():
        out[name] = {}
        for p, v in prot.items():
            accs = [c / n for c, n in v.values()]
            out[name][p] = {"per_subject": {f"A{s:02d}": v[s] for s in v}, "mean_acc": float(np.mean(accs))}
            print(f"{name:<13s}{p:<6s}" + "".join(f" {100 * a:4.0f}" for a in accs)
                  + f"   {100 * np.mean(accs):5.2f}")
    return out


# ---------------------------------------------------------------- GNN oracle epoch
def oracle_job(spec):
    import torch
    torch.set_num_threads(1)
    from sfegat import fasttrain as ft
    s, cfg, out = spec["subject"], spec["cfg"], spec["out_dir"]
    os.makedirs(out, exist_ok=True)
    ft.seed_all(0)
    t0 = time.time()
    train, test = ft.load_session(s, "T", cfg), ft.load_session(s, "E", cfg)
    sc = ft.fit_scaler(train, cfg)
    train, test = ft.apply_scaler(train, sc, cfg), ft.apply_scaler(test, sc, cfg)
    cfg = {**cfg, "train": {**cfg["train"], "log_every": 10}}
    # ft.fit logs `val_acc` on whatever set is passed as `val`; here that is session E,
    # ON PURPOSE (oracle-epoch probe). It does not change training, only logging.
    ft.fit(ft.make_model(cfg), train, cfg, 0, os.path.join(out, "train_log.jsonl"), val=test)
    curve = [json.loads(line) for line in open(os.path.join(out, "train_log.jsonl"))]
    best = max(curve, key=lambda r: r["val_acc"])
    r = {"subject": s, "last_epoch": curve[-1]["epoch"], "last_acc": curve[-1]["val_acc"],
         "best_epoch": best["epoch"], "best_acc": best["val_acc"],
         "train_acc_last": curve[-1]["train_acc"], "seconds": round(time.time() - t0, 1)}
    json.dump(r, open(os.path.join(out, "result.json"), "w"), indent=2)
    return r


def oracle(run_dir, variant, workers):
    import yaml
    from sfegat import experiment as ex
    raw = yaml.safe_load(open(os.path.join(RESEARCH, "configs", "plan_a_select.yaml")))
    cfg = ex.resolve(raw, variant)
    specs = [{"subject": s, "cfg": cfg, "out_dir": os.path.join(run_dir, f"{variant}_A{s:02d}")}
             for s in SUBJECTS]
    rs = []
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(oracle_job, specs):
            print(json.dumps(r), flush=True)
            rs.append(r)
    rs.sort(key=lambda r: r["subject"])
    out = {"variant": variant, "config": cfg, "per_subject": rs,
           "mean_last_acc": float(np.mean([r["last_acc"] for r in rs])),
           "mean_best_acc": float(np.mean([r["best_acc"] for r in rs]))}
    print(f"\n{variant}: last-epoch mean {100 * out['mean_last_acc']:.2f}%  |  "
          f"oracle best-epoch-on-E mean {100 * out['mean_best_acc']:.2f}%")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["linear", "oracle"])
    ap.add_argument("--variant", default="p0")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    import sklearn
    import torch
    run_dir = os.path.join(RESEARCH, "runs", time.strftime("%Y%m%d-%H%M%S") + f"-protocol-{a.mode}")
    os.makedirs(run_dir)
    json.dump({"script": os.path.basename(__file__), "args": vars(a), "diagnostic_only": True,
               "python": sys.version, "platform": platform.platform(),
               "torch": torch.__version__, "sklearn": sklearn.__version__},
              open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    print("run_dir", run_dir, flush=True)
    res = linear(run_dir) if a.mode == "linear" else oracle(run_dir, a.variant, a.workers)
    json.dump(res, open(os.path.join(run_dir, "results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
