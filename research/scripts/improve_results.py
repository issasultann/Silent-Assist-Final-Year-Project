"""Improving-results experiments (2026-12-05). SFE-GAT+ and baselines; NOT paper-literal.

Kinds:
  classic : fixed, pre-registered non-deep pipelines, fit on T, tested once on E
            (and on T-CV fold 0 for comparison). Seconds per subject.
  cv      : deep models, StratifiedKFold(4, shuffle, rs=0) fold(s) on session T only
            (same split as sfegat/experiment.py). USED FOR SELECTION.
  sd      : deep models, train on all of T, test once on E. The reported number.
  loso    : subject-independent; train on the 8 other subjects (T+E), test on the
            held-out subject's E. Epochs = train.loso_epochs (fixed in advance).
  ftcv/ft : stage 5. Start from the subject's LOSO model (other 8 subjects only), then
            fine-tune on its own T (train.ft_epochs, train.ft_lr); ftcv = T-CV fold
            (selection), ft = T -> E. Needs --pretrained-dir <loso run dir>.

Usage (from research/):
  .venv/Scripts/python.exe scripts/improve_results.py --kind classic
  .venv/Scripts/python.exe scripts/improve_results.py --kind cv --variants plus eegnet \
      --subjects 1 2 3 --epochs 5 --tag smoke
  .venv/Scripts/python.exe scripts/improve_results.py --kind sd --variants plus --seeds 0 1 2

Every run writes runs/<stamp>-improve-<kind>[-tag]/ with config.json (+ environment),
one json per job and summary.json.
"""
import argparse
import copy
import json
import os
import platform
import sys
import time
import warnings
from multiprocessing import get_context

import numpy as np

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RESEARCH)
warnings.filterwarnings("ignore")


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def cv_split(y, fold):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(4, shuffle=True, random_state=0).split(y, y))[fold]


# ------------------------------------------------------------------ deep jobs
def deep_job(spec):
    import torch
    torch.set_num_threads(spec.get("threads", 1))
    from sfegat import fasttrain as ft
    from sfegat import plus_train as pt
    from sfegat.plus_nets import n_params
    cfg, kind, s, seed = spec["cfg"], spec["kind"], spec["subject"], spec["seed"]
    ft.seed_all(seed)
    if kind == "loso":
        # subject-independent: the other 8 subjects (T and E, each aligned on its own
        # trials), tested on the held-out subject's E (aligned on its own unlabeled E).
        import torch as _t
        cfg = deep_merge(cfg, {"train": {"epochs": cfg["train"].get("loso_epochs", 30)}})
        parts = [pt.load_session(o, ss, cfg) for o in range(1, 10) if o != s for ss in ("T", "E")]
        train = {k: _t.cat([p[k] for p in parts]) for k in parts[0]}
        test = pt.load_session(s, "E", cfg)
    else:
        T = pt.load_session(s, "T", cfg)
    if kind in ("cv", "ftcv"):
        tr, va = cv_split(T["y"].numpy(), spec["fold"])
        train, test = pt.subset(T, tr), pt.subset(T, va)
    elif kind in ("sd", "ft", "fs"):
        train, test = T, pt.load_session(s, "E", cfg)
        if kind == "fs":
            # v2 few-shot calibration: k trials per class of the subject's OWN session T
            # (seeded draw), never session E.
            idx = pt.few_shot_idx(T["y"].numpy(), spec["shots"], 1000 * s + 100 * seed + spec["shots"])
            train = pt.subset(T, idx)
    ft.seed_all(seed)
    model = pt.make_model(cfg)
    dev = pick_device(spec)
    if kind in ("ft", "ftcv", "fs"):
        # stage 5 / v2: start from this subject's LOSO model (trained on the 8 OTHER subjects
        # only), then fine-tune on its own session T with a smaller lr / epoch budget. Uses the
        # LOSO model of the same seed when it exists (v2 has seeds 0-2), else seed 0 (v1).
        base = spec.get("base_variant") or spec["variant"]
        sd_path = os.path.join(spec["pretrained_dir"], f"{base}_A{s:02d}_s{seed}_fNone.pt")
        if not os.path.exists(sd_path):
            sd_path = os.path.join(spec["pretrained_dir"], f"{base}_A{s:02d}_s0_fNone.pt")
        model.load_state_dict(torch.load(sd_path, map_location="cpu"))
        cfg = deep_merge(cfg, {"train": {"epochs": cfg["train"].get("ft_epochs", 50),
                                         "lr": cfg["train"].get("ft_lr", 3e-4)}})
    model = model.to(dev)
    log = os.path.join(spec["out_dir"], f"{spec['variant']}_A{s:02d}_s{seed}_f{spec.get('fold', 'E')}.log")
    model, secs = pt.timed_fit(model, train, cfg, seed, log_path=log,
                               val=test if kind in ("cv", "ftcv") else None)
    logits = pt.predict(model, test, cfg)
    pred = logits.argmax(1)
    res = {"variant": spec["variant"], "kind": kind, "subject": s, "seed": seed,
           "fold": spec.get("fold"), "params": n_params(model), "seconds": secs,
           "device": str(dev),
           **ft.metrics(test["y"].numpy(), pred)}
    tsub = train if kind != "loso" else pt.subset(train, np.arange(0, len(train["y"]), 8))
    train_acc = float((pt.predict(model, tsub, cfg).argmax(1) == tsub["y"].numpy()).mean())
    res["train_acc_eval"] = train_acc
    if kind == "fs":
        res["shots"] = spec["shots"]
    if hasattr(model, "body"):
        res["keep_fractions"] = keep_fractions(model, test, cfg)
    tag = f"{spec['variant']}_A{s:02d}_s{seed}_f{spec.get('fold', 'E')}"
    np.save(os.path.join(spec["out_dir"], tag + "_logits.npy"), logits)
    if kind == "loso" and spec.get("adabn"):
        # v2: label-free AdaBN on the held-out subject's E inputs, saved next to the plain logits
        la = pt.predict(pt.adabn(model, test, cfg), test, cfg)
        np.save(os.path.join(spec["out_dir"], tag + "_adabn_logits.npy"), la)
        res["accuracy_adabn"] = float((la.argmax(1) == test["y"].numpy()).mean())
        res["correct_adabn"] = int((la.argmax(1) == test["y"].numpy()).sum())
    if kind in ("sd", "loso", "ft"):
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(spec["out_dir"], tag + ".pt"))
    with open(os.path.join(spec["out_dir"], tag + ".json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"{tag}: acc={res['accuracy']:.4f} ({res['correct']}/{res['n']}) "
          f"train={train_acc:.3f} {secs}s", flush=True)
    return res


def pick_device(spec):
    """CPU locally; on a GPU box, worker k of the pool uses cuda:(k mod n_gpus)."""
    import multiprocessing as mp
    import torch
    if spec.get("device"):
        return torch.device(spec["device"])
    if not torch.cuda.is_available():
        return torch.device("cpu")
    wid = (mp.current_process()._identity or (1,))[0] - 1
    return torch.device(f"cuda:{wid % torch.cuda.device_count()}")


def keep_fractions(model, d, cfg):
    """Eval-mode fraction of PLV edges kept after each evolution block (is evolution live?).
    Uses the centre crop of the configured length (fixed 2026-12-05: it used to take the
    1000-sample default, so stage-1 cv-select keep_fractions are NOT valid)."""
    import torch
    from sfegat import plus_train as pt
    model.eval()
    L = pt.merged(cfg)["data"]["crop"]
    off = (d["x"].shape[-1] - L) // 2
    dev = next(model.parameters()).device
    x, conn, w = d["x"][:, :, off:off + L].to(dev), d["conn"].to(dev), d["w"].to(dev)
    with torch.no_grad():
        h = model.node_features(x, conn)
        _, aux = model.body(h, conn, w, return_aux=True)
    base = float(aux["keeps"][0].sum())
    return [float(k.sum()) / base for k in aux["keeps"][1:]] if base else None


def summarise(results):
    out = {}
    for r in results:
        out.setdefault(r["variant"], []).append(r)
    summ = {}
    for v, rs in out.items():
        accs = [r["accuracy"] for r in rs]
        summ[v] = {"n_jobs": len(rs), "mean_acc": float(np.mean(accs)),
                   "std_acc": float(np.std(accs)),
                   "correct": int(sum(r["correct"] for r in rs)),
                   "total": int(sum(r["n"] for r in rs)),
                   "mean_kappa": float(np.mean([r["kappa"] for r in rs])),
                   "mean_train_acc": float(np.mean([r["train_acc_eval"] for r in rs])),
                   "per_subject": {f"A{r['subject']:02d}_s{r['seed']}": r["accuracy"] for r in rs}}
    return summ


# ------------------------------------------------------------------ classic
def classic_feats(Xtr, Xte, band, ea):
    from pyriemann.estimation import Covariances
    from sfegat import align, preprocess
    a = preprocess.bandpass(Xtr, band[0], band[1], 4)
    b = preprocess.bandpass(Xte, band[0], band[1], 4)
    if ea:
        a, b = align.fit_apply(a), align.fit_apply(b)
    return Covariances("oas").fit_transform(a), Covariances("oas").fit_transform(b)


FB = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 40)]


def classic_subject(s, mode):
    """mode 'sd': fit T, test E. mode 'cv': fold 0 of T. Returns {name: (pred, proba)}."""
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sfegat import data
    XT, yT, _ = data.load_subject(s, "T", tmin=2.5, tmax=4.5)
    if mode == "sd":
        XE, yE, _ = data.load_subject(s, "E", tmin=2.5, tmax=4.5)
        Xtr, ytr, Xte, yte = XT, yT, XE, yE
    else:
        tr, va = cv_split(yT, 0)
        Xtr, ytr, Xte, yte = XT[tr], yT[tr], XT[va], yT[va]
    out = {}

    def lr():
        return LogisticRegression(C=1.0, max_iter=3000, random_state=0)
    for ea in (False, True):
        ctr, cte = classic_feats(Xtr, Xte, (8, 30), ea)
        # with EA each session is re-centred to I, so the tangent point is I for both
        ts = TangentSpace(metric="riemann")
        m = make_pipeline(ts, lr()).fit(ctr, ytr)
        out[f"ts_lr{'_ea' if ea else ''}"] = m.predict_proba(cte)
    for ea in (False, True):
        ftr, fte = [], []
        for band in FB:
            ctr, cte = classic_feats(Xtr, Xte, band, ea)
            ts = TangentSpace(metric="riemann").fit(ctr)
            ftr.append(ts.transform(ctr))
            fte.append(ts.transform(cte))
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000,
                                                               random_state=0))
        m.fit(np.hstack(ftr), ytr)
        out[f"fbts_lr{'_ea' if ea else ''}"] = m.predict_proba(np.hstack(fte))
    return out, yte


def run_classic(run_dir):
    res = {}
    for mode in ("cv", "sd"):
        for s in range(1, 10):
            t0 = time.time()
            probs, yte = classic_subject(s, mode)
            for name, p in probs.items():
                np.save(os.path.join(run_dir, f"{name}_{mode}_A{s:02d}_proba.npy"), p)
                c = int((p.argmax(1) == yte).sum())
                res.setdefault(f"{name}@{mode}", {})[f"A{s:02d}"] = [c, len(yte)]
            print(f"{mode} A{s:02d} ({time.time() - t0:.0f}s) " + " ".join(
                f"{k.split('@')[0]}={v[f'A{s:02d}'][0] / v[f'A{s:02d}'][1]:.3f}"
                for k, v in res.items() if k.endswith(mode)), flush=True)
    summ = {k: {"per_subject": v, "mean_acc": float(np.mean([c / n for c, n in v.values()])),
                "correct": sum(c for c, _ in v.values()), "total": sum(n for _, n in v.values())}
            for k, v in res.items()}
    return summ


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(RESEARCH, "configs", "improve.yaml"))
    ap.add_argument("--kind", choices=["classic", "cv", "sd", "loso", "ft", "ftcv", "fs"], required=True)
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--subjects", nargs="*", type=int, default=list(range(1, 10)))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--folds", nargs="*", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pretrained-dir", default=None, help="LOSO run dir (kinds ft / ftcv)")
    ap.add_argument("--device", default=None, help="force a device, e.g. cpu or cuda:0")
    ap.add_argument("--override", default=None,
                    help='JSON deep-merged into every variant cfg (ablations), e.g. {"data":{"ea":"none"}}')
    ap.add_argument("--suffix", default="", help="appended to variant names in outputs (ablations)")
    ap.add_argument("--shots", nargs="*", type=int, default=[5, 10, 20, 72],
                    help="kind fs (v2): trials per class of the subject's own T used for fine-tuning")
    ap.add_argument("--adabn", action="store_true",
                    help="kind loso (v2): also save label-free AdaBN logits on the held-out E")
    a = ap.parse_args()
    import yaml
    import torch
    import sklearn
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESEARCH, "runs", f"{stamp}-improve-{a.kind}" + (f"-{a.tag}" if a.tag else ""))
    os.makedirs(run_dir)
    env = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
           "sklearn": sklearn.__version__, "numpy": np.__version__, "argv": sys.argv}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"args": vars(a), "config": cfg, "env": env}, f, indent=2)
    if a.kind == "classic":
        summ = run_classic(run_dir)
    else:
        specs = []
        for v in a.variants:
            vc = deep_merge(cfg["base"], cfg["variants"][v])
            if a.override:
                vc = deep_merge(vc, json.loads(a.override))
            if a.epochs:
                vc["train"]["epochs"] = vc["train"]["loso_epochs"] = vc["train"]["ft_epochs"] = a.epochs
            for s in a.subjects:
                for seed in a.seeds:
                    for fold in (a.folds if a.kind in ("cv", "ftcv") else [None]):
                        for k in (a.shots if a.kind == "fs" else [None]):
                            specs.append({"cfg": vc, "kind": a.kind, "subject": s, "seed": seed,
                                          "fold": fold, "out_dir": run_dir,
                                          "variant": v + a.suffix + (f"_k{k}" if k else ""),
                                          "base_variant": v, "shots": k, "adabn": a.adabn,
                                          "pretrained_dir": a.pretrained_dir,
                                          "device": a.device})
        if a.workers > 1:
            with get_context("spawn").Pool(a.workers) as pool:
                results = pool.map(deep_job, specs, chunksize=1)
        else:
            results = [deep_job(sp) for sp in specs]
        summ = summarise(results)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print("\nrun_dir", run_dir)
    for k, m in summ.items():
        print(f"{k:<24s} mean_acc={100 * m['mean_acc']:.2f}%  ({m['correct']}/{m['total']})"
              + (f"  train={100 * m['mean_train_acc']:.1f}%" if "mean_train_acc" in m else ""))


if __name__ == "__main__":
    main()
