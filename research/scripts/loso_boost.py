"""Calibration-free (LOSO) analyses, pre-registered in configs/loso_boost.yaml.

  .venv/Scripts/python.exe scripts/loso_boost.py [--workers 4]

Writes runs/<timestamp>-loso-boost/: config.json, env.json, metrics.json, report.md.
L1 cross-subject FB-TS/TS (+EA), L2 LOSO hybrid, L3 ErrP-gated bias adaptation, L4 closed loop.
"""
import argparse
import datetime
import json
import math
import os
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np
import yaml

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RESEARCH)
sys.path.insert(0, os.path.join(RESEARCH, "scripts"))

from closedloop import adapt, errp, posteriors, simulate  # noqa: E402

FB = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 40)]
S = tuple(range(1, 10))


def fl(x, d=2):
    return f"{math.floor(x * 10 ** d + 1e-9) / 10 ** d:.{d}f}"


def covs(X, band):
    from pyriemann.estimation import Covariances
    from sfegat import align, preprocess
    return Covariances("oas").fit_transform(align.fit_apply(preprocess.bandpass(X, band[0], band[1], 4)))


def classic_loso(cfg):
    """L1: cross-subject TS+LR+EA and FB-TS+LR+EA. Returns {name: {s: proba [288, 4]}}."""
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sfegat import data
    w = cfg["window"]
    bands = [tuple(cfg["ts"]["band"])] + FB
    C, Y = {}, {}
    for s in S:                                   # per-session EA-aligned covariances, all bands
        for ses in ("T", "E"):
            X, y, _ = data.load_subject(s, ses, tmin=w[0], tmax=w[1])
            Y[(s, ses)] = np.asarray(y)
            for b in bands:
                C[(s, ses, b)] = covs(X, b)
        print(f"covariances A{s:02d} done", flush=True)
    out = {"TS+LR+EA (LOSO)": {}, "FB-TS+LR+EA (LOSO)": {}}
    for s in S:
        t0 = time.time()
        tr = [(o, ses) for o in S if o != s for ses in ("T", "E")]
        ytr = np.concatenate([Y[k] for k in tr])
        b0 = bands[0]
        ctr = np.concatenate([C[(o, ses, b0)] for o, ses in tr])
        m = make_pipeline(TangentSpace(metric="riemann"),
                          LogisticRegression(C=cfg["ts"]["C"], max_iter=3000, random_state=0)).fit(ctr, ytr)
        out["TS+LR+EA (LOSO)"][s] = m.predict_proba(C[(s, "E", b0)])
        ftr, fte = [], []
        for b in FB:
            ctr = np.concatenate([C[(o, ses, b)] for o, ses in tr])
            ts = TangentSpace(metric="riemann").fit(ctr)
            ftr.append(ts.transform(ctr))
            fte.append(ts.transform(C[(s, "E", b)]))
        m = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["fbts"]["C"], max_iter=3000, random_state=0))
        m.fit(np.hstack(ftr), ytr)
        out["FB-TS+LR+EA (LOSO)"][s] = m.predict_proba(np.hstack(fte))
        print(f"LOSO A{s:02d} ({time.time() - t0:.0f}s) " + " ".join(
            f"{k}={(v[s].argmax(1) == Y[(s, 'E')]).mean():.3f}" for k, v in out.items()), flush=True)
    return out


def softmax(L, T=1.0):
    L = L / T
    e = np.exp(L - L.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _job(a):
    name, P, y, s, cond, lam, tpr, fpr, e, sim = a
    st = simulate.run_session(P, y, s, cond, lam, tpr, fpr, seed=[s, e, int(round(lam * 100))],
                              n_goals=sim["n_goals"], max_trials=sim["max_trials"], eps=sim["eps"],
                              alpha=sim["alpha"], zipf=sim["zipf"], t_mi=sim["t_mi"], t_errp=sim["t_errp"])
    return name, s, cond, simulate.summarise(st)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--loso-run", default=None, help="LOSO run folder under runs/ (e.g. the Kaggle one)")
    ap.add_argument("--gnn", default="plus_recon", help="graph variant name in that folder (hybrid partner)")
    ap.add_argument("--baselines", nargs="*", default=["eegnet"], help="other variants, e.g. eegnet atcnet")
    ap.add_argument("--tag", default="loso-boost")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(RESEARCH, "configs", "loso_boost.yaml"), encoding="utf-8"))
    sim = yaml.safe_load(open(os.path.join(RESEARCH, "configs", "closedloop.yaml"), encoding="utf-8"))["sim"]
    if a.loso_run:                    # a folder under runs/, possibly nested (e.g. cloud-v1/runs/<run>)
        rel = a.loso_run.rstrip("/\\").replace("\\", "/")
        cfg["loso_deep_run"] = rel[5:] if rel.startswith("runs/") else rel
    od = os.path.join(RESEARCH, "runs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + a.tag)
    os.makedirs(od)
    json.dump({"config": cfg, "closedloop_sim": sim}, open(os.path.join(od, "config.json"), "w"), indent=2)
    import sklearn
    json.dump({"python": sys.version, "numpy": np.__version__, "sklearn": sklearn.__version__,
               "platform": platform.platform()}, open(os.path.join(od, "env.json"), "w"), indent=2)
    y = {s: posteriors.labels(s, "E") for s in S}
    dec = {}
    rd = os.path.join(RESEARCH, "runs", cfg["loso_deep_run"])
    gname = {"plus_recon": "SFE-GAT+", "atc_dual_recon": "ATC-dual SFE-GAT+"}.get(a.gnn, a.gnn)
    dec[f"{gname} (LOSO)"] = {s: softmax(np.load(os.path.join(rd, f"{a.gnn}_A{s:02d}_s0_fNone_logits.npy")),
                                         cfg["temperature"]) for s in S}
    for v in a.baselines:
        label = {"eegnet": "EEGNet+EA (LOSO)", "atcnet": "ATCNet+EA (LOSO)"}.get(v, v + " (LOSO)")
        dec[label] = {s: softmax(np.load(os.path.join(rd, f"{v}_A{s:02d}_s0_fNone_logits.npy")),
                                 cfg["temperature"]) for s in S}
    dec.update(classic_loso(cfg))
    dec[f"Hybrid {gname} + FB-TS (LOSO)"] = {s: 0.5 * dec[f"{gname} (LOSO)"][s] + 0.5 * dec["FB-TS+LR+EA (LOSO)"][s]
                                              for s in S}
    for name, P in dec.items():
        for s in S:
            np.save(os.path.join(od, f"{name.split(' ')[0].replace('+', 'p')}_{s}_proba.npy"), P[s])
    ops = errp.operating_points()
    m = {"accuracy": {}, "adapt": {}, "sim": {}}
    for name, P in dec.items():
        acc = {s: float((P[s].argmax(1) == y[s]).mean()) for s in S}
        m["accuracy"][name] = {"per_subject": acc, "mean": float(np.mean(list(acc.values()))),
                               "correct": int(sum((P[s].argmax(1) == y[s]).sum() for s in S))}
        r = {}
        for meth in ("errp", "oracle"):
            per = {}
            for s in S:
                if meth == "oracle":
                    per[s] = adapt.prequential(P[s], y[s], "oracle", eta=cfg["eta"])
                else:
                    per[s] = float(np.mean([adapt.prequential(P[s], y[s], "errp", o["tpr"], o["fpr"], cfg["eta"],
                                                              seed=1000 * s + i) for i, o in enumerate(ops.values())]))
            r[meth] = {"per_subject": per, "mean": float(np.mean(list(per.values())))}
        m["adapt"][name] = r
        print(f"{name:<34s} acc={100 * m['accuracy'][name]['mean']:.2f}  errp-adapt={100 * r['errp']['mean']:.2f}  "
              f"oracle={100 * r['oracle']['mean']:.2f}", flush=True)
    jobs = [(name, P[s], y[s], s, c, cfg["lambda"], o["tpr"], o["fpr"], e, sim)
            for name, P in dec.items() for s in S for c in cfg["conditions"] for e, o in enumerate(ops.values())]
    with Pool(a.workers) as pool:
        res = pool.map(_job, jobs, chunksize=8)
    agg = {}
    for name, s, c, r in res:
        agg.setdefault(name, {}).setdefault(c, {}).setdefault(s, []).append(r)
    for name, by_c in agg.items():
        for c, by_s in by_c.items():
            subj = {s: {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} for s, rs in by_s.items()}
            m["sim"].setdefault(name, {})[c] = {
                "mean": {k: float(np.mean([v[k] for v in subj.values()])) for k in next(iter(subj.values()))},
                "per_subject": subj}
    json.dump(m, open(os.path.join(od, "metrics.json"), "w"), indent=1, default=str)
    L = ["# Calibration-free (LOSO) analyses (configs/loso_boost.yaml; added after the first draft)", "",
         "| Decoder (LOSO) | " + " | ".join(f"A{s:02d}" for s in S) + " | Mean | ErrP-gated adaptation | True-label bound |",
         "|---|" + "---|" * 9 + "---|---|---|"]
    for name in dec:
        acc = m["accuracy"][name]
        L.append(f"| {name} | " + " | ".join(fl(100 * acc["per_subject"][s]) for s in S)
                 + f" | **{fl(100 * acc['mean'])}** ({acc['correct']}/2592) | {fl(100 * m['adapt'][name]['errp']['mean'])}"
                 + f" | {fl(100 * m['adapt'][name]['oracle']['mean'])} |")
    L += ["", "Closed loop (lambda = 0.5): goal success % / wrong actions per 100 / goals per min / committed token errors %", "",
          "| Decoder (LOSO) | " + " | ".join(cfg["conditions"]) + " |", "|---|" + "---|" * len(cfg["conditions"])]
    for name in dec:
        cells = []
        for c in cfg["conditions"]:
            r = m["sim"][name][c]["mean"]
            cells.append(f"{fl(100 * r['success_rate'])} / {fl(r['wrong_exec_per_100'])} / {fl(r['goals_per_min'])} / "
                         f"{fl(100 * r['token_err_committed'])}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    open(os.path.join(od, "report.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print("written", od)


if __name__ == "__main__":
    main()
