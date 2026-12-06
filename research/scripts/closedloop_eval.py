"""Run the SilentAssist-CL closed-loop evaluation (simulation) and write a run folder.

  .venv/Scripts/python.exe scripts/closedloop_eval.py [--config configs/closedloop.yaml]
      [--subjects 1 2 ...] [--goals N] [--workers 4] [--tag name]

Writes runs/<timestamp>-closedloop-<tag>/: config.json, env.json, metrics.json, report.md.
Every number is a SIMULATION built on real decoder posteriors and real ErrP error rates.
"""
import argparse
import datetime
import json
import math
import os
import platform
import sys
from multiprocessing import Pool

import numpy as np
import yaml

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RESEARCH)

from closedloop import adapt, errp, posteriors, simulate  # noqa: E402

DEC_ALIAS = {"Hybrid (SFE-GAT+ FT + FB-TS)": "Hybrid FT"}


def fl(x, dp=2):
    """Floor (house rule: never round in our favour) a value to dp decimals."""
    f = 10 ** dp
    return f"{math.floor(x * f + 1e-9) / f:.{dp}f}"


def _job(args):
    dec, P, y, s, lam, cond, ename, tpr, fpr, e_idx, sim = args
    st = simulate.run_session(P, y, s, cond, lam, tpr, fpr, seed=[s, e_idx, int(round(lam * 100))],
                              n_goals=sim["n_goals"], max_trials=sim["max_trials"], eps=sim["eps"],
                              alpha=sim["alpha"], zipf=sim["zipf"], t_mi=sim["t_mi"], t_errp=sim["t_errp"])
    return dec, s, lam, cond, ename, st


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(RESEARCH, "configs", "closedloop.yaml"))
    ap.add_argument("--subjects", nargs="*", type=int, default=list(range(1, 10)))
    ap.add_argument("--goals", type=int, default=None, help="override n_goals (smoke tests only)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    sim = dict(cfg["sim"])
    if a.goals:
        sim["n_goals"] = a.goals
    subj = tuple(a.subjects)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(RESEARCH, "runs", f"{ts}-closedloop-{a.tag}")
    os.makedirs(out, exist_ok=True)
    json.dump({"args": vars(a), "config": cfg}, open(os.path.join(out, "config.json"), "w"), indent=2)
    import sklearn
    json.dump({"python": sys.version, "numpy": np.__version__, "sklearn": sklearn.__version__,
               "platform": platform.platform(), "ft_dirs": posteriors.ft_dirs()},
              open(os.path.join(out, "env.json"), "w"), indent=2)

    ops = errp.operating_points(cfg["errp_run"])
    decs = {}
    for name in cfg["decoders"]:
        decs[name] = posteriors.load(name, subj)
        d = decs[name]
        print(f"{name:<32s} T={d['temperature']:.3f}  T-CV acc={100 * d['cv_acc']:.2f}  "
              f"E acc={100 * np.mean([d['acc'][s] for s in subj]):.2f}  seeds={sorted(set(d['n_seeds'].values()))}")

    metrics = {"decoders": {}, "errp": ops, "adapt": {}, "sim": {}}
    for name, d in decs.items():
        metrics["decoders"][name] = {"temperature": d["temperature"], "cv_acc": d["cv_acc"],
                                     "E_acc": {str(s): d["acc"][s] for s in subj},
                                     "E_acc_mean": float(np.mean([d["acc"][s] for s in subj])),
                                     "n_seeds": {str(s): d["n_seeds"][s] for s in subj}}

    # ---- 1. prequential ErrP-gated bias adaptation (chronological session E) -----------------
    etas = [cfg["adapt"]["eta"]] + list(cfg["adapt"]["eta_sensitivity"])
    for name, d in decs.items():
        res = {}
        for eta in etas:
            r = {"none": {}, "errp": {}, "oracle": {}}
            for s in subj:
                P, y = d["P"][s], d["y"][s]
                r["none"][str(s)] = adapt.prequential(P, y, "none")
                r["oracle"][str(s)] = adapt.prequential(P, y, "oracle", eta=eta)
                r["errp"][str(s)] = float(np.mean([adapt.prequential(P, y, "errp", o["tpr"], o["fpr"], eta,
                                                                     seed=1000 * s + i)
                                                   for i, o in enumerate(ops.values())]))
            res[str(eta)] = {k: {"per_subject": v, "mean": float(np.mean(list(v.values())))}
                             for k, v in r.items()}
        metrics["adapt"][name] = res
        e0 = res[str(etas[0])]
        print(f"adapt {name:<28s} none={100 * e0['none']['mean']:.2f} errp={100 * e0['errp']['mean']:.2f} "
              f"oracle={100 * e0['oracle']['mean']:.2f}")

    # ---- 2. closed-loop simulation ---------------------------------------------------------
    jobs = []
    for name, d in decs.items():
        for s in subj:
            for lam in sim["lambdas"]:
                for cond in sim["conditions"]:
                    for e_idx, (ename, o) in enumerate(ops.items()):
                        jobs.append((name, d["P"][s], d["y"][s], s, lam, cond, ename, o["tpr"], o["fpr"],
                                     e_idx, sim))
    print(f"simulation: {len(jobs)} sessions x {sim['n_goals']} goals, {a.workers} workers")
    t0 = datetime.datetime.now()
    with Pool(a.workers) as pool:
        results = pool.map(_job, jobs, chunksize=8)
    print("simulation seconds:", (datetime.datetime.now() - t0).total_seconds())
    agg = {}
    for dec, s, lam, cond, ename, st in results:
        agg.setdefault(dec, {}).setdefault(str(lam), {}).setdefault(cond, {}).setdefault(str(s), {})[ename] = \
            simulate.summarise(st)
    for dec, by_lam in agg.items():
        for lam, by_c in by_lam.items():
            for cond, by_s in by_c.items():
                keys = next(iter(next(iter(by_s.values())).values())).keys()
                subj_means = {s: {k: float(np.mean([v[k] for v in by_e.values()])) for k in keys}
                              for s, by_e in by_s.items()}
                by_c[cond] = {"per_subject": subj_means,
                              "mean": {k: float(np.mean([m[k] for m in subj_means.values()])) for k in keys},
                              "sd_over_subjects": {k: float(np.std([m[k] for m in subj_means.values()], ddof=1))
                                                   if len(subj_means) > 1 else 0.0 for k in keys}}
    metrics["sim"] = agg
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    write_report(out, cfg, sim, decs, metrics, subj)
    print("written", out)


def write_report(out, cfg, sim, decs, m, subj):
    L = ["# SilentAssist-CL closed-loop evaluation (SIMULATION)", "",
         f"Run `{os.path.basename(out)}`. Config: `configs/closedloop.yaml` (pre-registered). Values are floored.",
         "Decoder posteriors are real BCI IV-2a session-E outputs; ErrP TPR/FPR are real BNCI 013-2015 "
         "cross-session rates; the user, goals and the MI-ErrP subject pairing are simulated.", "",
         "## Decoders (session E, single trial, argmax; temperature fitted on session-T CV fold 0)", "",
         "| Decoder | T | T-CV acc | " + " | ".join(f"A{s:02d}" for s in subj) + " | Mean |",
         "|---|---|---|" + "---|" * len(subj) + "---|"]
    for name, d in m["decoders"].items():
        L.append(f"| {name} | {d['temperature']:.3f} | {fl(100 * d['cv_acc'])} | "
                 + " | ".join(fl(100 * d["E_acc"][str(s)]) for s in subj) + f" | **{fl(100 * d['E_acc_mean'])}** |")
    L += ["", "## ErrP operating points (BNCI 013-2015, S1-fitted threshold, scored on S2)", "",
          "| ErrP subject | TPR | FPR | S2 AUC |", "|---|---|---|---|"]
    for k, o in m["errp"].items():
        L.append(f"| {k} | {o['tpr']:.3f} | {o['fpr']:.3f} | {o['auc']:.3f} |")
    eta = str(cfg["adapt"]["eta"])
    L += ["", f"## 1. Prequential ErrP-gated bias adaptation on session E (eta = {eta}; mean over 6 ErrP pairings)", "",
          "Single-trial accuracy, scored before each update, in the recorded trial order.", "",
          "| Decoder | " + " | ".join(f"A{s:02d}" for s in subj) + " | none | ErrP-gated | oracle labels |",
          "|---|" + "---|" * len(subj) + "---|---|---|"]
    for name, res in m["adapt"].items():
        r = res[eta]
        L.append(f"| {name} | " + " | ".join(fl(100 * r["errp"]["per_subject"][str(s)]) for s in subj)
                 + f" | {fl(100 * r['none']['mean'])} | **{fl(100 * r['errp']['mean'])}** | {fl(100 * r['oracle']['mean'])} |")
    L += ["", "Sensitivity to eta (ErrP-gated mean accuracy):", "",
          "| Decoder | " + " | ".join(f"eta={e}" for e in m["adapt"][next(iter(m["adapt"]))]) + " |",
          "|---|" + "---|" * len(m["adapt"][next(iter(m["adapt"]))]) + ""]
    for name, res in m["adapt"].items():
        L.append(f"| {name} | " + " | ".join(fl(100 * res[e]["errp"]["mean"]) for e in res) + " |")
    cols = [("token_acc", "Token acc %", 100), ("token_err_committed", "Committed token errors %", 100),
            ("success_rate", "Goal success %", 100),
            ("trials_per_goal", "MI trials / goal", 1), ("time_per_goal_s", "s / goal", 1),
            ("goals_per_min", "Goals / min", 1), ("wrong_exec_per_100", "Wrong actions / 100 goals", 1),
            ("action_precision", "Action precision %", 100), ("false_rollback_per_100", "False rollbacks / 100", 1)]
    for lam in [str(x) for x in sim["lambdas"]]:
        L += ["", f"## 2. Closed-loop simulation, lambda = {lam} (share of goals the KG habit model cannot predict)", ""]
        for dec in m["sim"]:
            L += [f"### {dec}", "", "| Condition | " + " | ".join(c[1] for c in cols) + " |",
                  "|---|" + "---|" * len(cols)]
            for cond in sim["conditions"]:
                r = m["sim"][dec][lam][cond]["mean"]
                L.append(f"| {cond} {simulate.CONDITIONS[cond]['label']} | "
                         + " | ".join(fl(r[k] * mult) for k, _, mult in cols) + " |")
            L.append("")
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
