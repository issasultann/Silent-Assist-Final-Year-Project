"""Plan A experiment runner (dense engine). Model selection on session T only.

Kinds of job:
  cv    : StratifiedKFold(4, shuffle, rs=0) on session T; train on 3 folds (216),
          score the held-out fold (72). Used ONLY to choose between variants.
  sd    : train on all of T (288), test once on E (288). The reported number.
  loso  : subject-independent; train on the other 8 subjects (sessions per
          cfg.loso.train_sessions), test on the held-out subject's session E.

Usage:
  python research/sfegat/experiment.py --config research/configs/plan_a_select.yaml \
      --kind cv --variants p0 v10 --folds 0 --workers 4
  python research/sfegat/experiment.py --config ... --kind sd --variants best --seeds 0 1 2

Every run writes runs/<stamp>-<name>-<kind>/ with config.json (incl. environment),
one result.json per job, and summary.json.
"""
import argparse
import copy
import json
import os
import platform
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
sys.path.insert(0, RESEARCH)


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def resolve(cfg, variant):
    return deep_merge(cfg["base"], cfg["variants"].get(variant, {}))


def job(spec):
    import torch
    torch.set_num_threads(spec.get("threads", 1))
    from sfegat import fasttrain as ft
    cfg, kind, s, seed = spec["cfg"], spec["kind"], spec["subject"], spec["seed"]
    out = spec["out_dir"]
    os.makedirs(out, exist_ok=True)
    ft.seed_all(seed)
    t0 = time.time()
    res = {"variant": spec["variant"], "kind": kind, "subject": s, "seed": seed}
    if kind == "cv":
        from sklearn.model_selection import StratifiedKFold
        T = ft.load_session(s, "T", cfg)
        yT = T["y"].numpy()
        tr, va = list(StratifiedKFold(4, shuffle=True, random_state=0).split(yT, yT))[spec["fold"]]
        train, val = ft.subset(T, tr), ft.subset(T, va)
        sc = ft.fit_scaler(train, cfg)
        train, val = ft.apply_scaler(train, sc, cfg), ft.apply_scaler(val, sc, cfg)
        model = ft.fit(ft.make_model(cfg), train, cfg, seed, os.path.join(out, "train_log.jsonl"), val=val)
        res["fold"] = spec["fold"]
        res["val_T"] = ft.metrics(val["y"].numpy(), ft.predict(model, val).argmax(1))
        res["keep_frac_val"] = ft.keep_fractions(model, val)
    elif kind == "sd":
        train = ft.load_session(s, "T", cfg)
        test = ft.load_session(s, "E", cfg)
        sc = ft.fit_scaler(train, cfg)
        train, test = ft.apply_scaler(train, sc, cfg), ft.apply_scaler(test, sc, cfg)
        model = ft.fit(ft.make_model(cfg), train, cfg, seed, os.path.join(out, "train_log.jsonl"))
        logits = ft.predict(model, test)
        np.save(os.path.join(out, "test_E_logits.npy"), logits)
        res["test_E"] = ft.metrics(test["y"].numpy(), logits.argmax(1))
        res["keep_frac_E"] = ft.keep_fractions(model, test)
        ft.save_model(model, sc, out, cfg)
    elif kind == "loso":
        sess = cfg.get("loso", {}).get("train_sessions", ["T", "E"])
        train = ft.concat([ft.load_session(o, se, cfg) for o in range(1, 10) if o != s for se in sess])
        test = ft.load_session(s, "E", cfg)
        sc = ft.fit_scaler(train, cfg)
        train, test = ft.apply_scaler(train, sc, cfg), ft.apply_scaler(test, sc, cfg)
        model = ft.fit(ft.make_model(cfg), train, cfg, seed, os.path.join(out, "train_log.jsonl"))
        logits = ft.predict(model, test)
        np.save(os.path.join(out, "test_E_logits.npy"), logits)
        res["train_sessions"] = sess
        res["test_E"] = ft.metrics(test["y"].numpy(), logits.argmax(1))
        ft.save_model(model, sc, out, cfg)
    else:
        raise ValueError(kind)
    res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


def summarise(results, kind):
    key = "val_T" if kind == "cv" else "test_E"
    by_var = {}
    for r in results:
        by_var.setdefault(r["variant"], []).append(r)
    out = {}
    for v, rs in sorted(by_var.items()):
        acc = [r[key]["accuracy"] for r in rs]
        per_subj = {}
        for r in rs:
            per_subj.setdefault(r["subject"], []).append(r[key]["accuracy"])
        out[v] = {"metric": key, "n_jobs": len(rs), "mean_accuracy": float(np.mean(acc)),
                  "correct": int(sum(r[key]["correct"] for r in rs)),
                  "total": int(sum(r[key]["n"] for r in rs)),
                  "mean_kappa": float(np.mean([r[key]["kappa"] for r in rs])),
                  "per_subject": {str(k): float(np.mean(a)) for k, a in sorted(per_subj.items())}}
    return out


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--kind", choices=["cv", "sd", "loso"], required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--subjects", type=int, nargs="*", default=list(range(1, 10)))
    ap.add_argument("--folds", type=int, nargs="*", default=[0])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs (selection runs)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    with open(a.config) as f:
        raw = yaml.safe_load(f)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESEARCH, "runs", f"{stamp}-{raw['name']}-{a.kind}{a.tag}")
    os.makedirs(run_dir, exist_ok=True)
    specs = []
    for v in a.variants:
        cfg = resolve(raw, v)
        if a.epochs:
            cfg["train"]["epochs"] = a.epochs
        for seed in a.seeds:
            for s in a.subjects:
                for fold in (a.folds if a.kind == "cv" else [None]):
                    name = f"{v}/s{seed}/{a.kind}_A{s:02d}" + (f"_f{fold}" if fold is not None else "")
                    specs.append({"cfg": cfg, "variant": v, "kind": a.kind, "subject": s,
                                  "seed": seed, "fold": fold, "out_dir": os.path.join(run_dir, name)})
    import torch
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"raw_config": raw, "resolved": {v: resolve(raw, v) for v in a.variants},
                   "args": vars(a), "python": sys.version, "torch": torch.__version__,
                   "platform": platform.platform(), "engine": "dense"}, f, indent=2)
    print("run_dir", run_dir, "jobs", len(specs), flush=True)
    # LOSO jobs are ~16x larger: put them first so the pool stays balanced.
    results = []
    with get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(job, specs):
            m = r.get("val_T") or r.get("test_E")
            print(json.dumps({"variant": r["variant"], "subject": r["subject"], "seed": r["seed"],
                              "acc": round(m["accuracy"], 4), "s": r["seconds"]}), flush=True)
            results.append(r)
    summ = summarise(results, a.kind)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    for v, s in summ.items():
        print(f"{v:>14s} {s['metric']} mean acc {100 * s['mean_accuracy']:.2f}% "
              f"({s['correct']}/{s['total']})  kappa {s['mean_kappa']:.4f}", flush=True)


if __name__ == "__main__":
    main()
