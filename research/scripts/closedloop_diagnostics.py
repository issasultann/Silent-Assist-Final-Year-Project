"""POST-HOC diagnostics for the closed-loop simulation (NOT pre-registered; labelled as such).

  .venv/Scripts/python.exe scripts/closedloop_diagnostics.py

(a) Is the C2 rise in wrong actions caused by the KG learning from its own unconfirmed mistakes?
    C2 with the KG history frozen at zero vs C2 as pre-registered.
(b) How much does the ErrP layer depend on the detector? C3/C5 per BNCI 013-2015 subject, and with
    a perfect detector (TPR 1, FPR 0) as an upper bound.
Uses the same config, decoders and seeds as the main run. Writes runs/<ts>-closedloop-diagnostics/.
"""
import datetime, json, os, sys
from multiprocessing import Pool
import numpy as np, yaml
RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RESEARCH)
from closedloop import errp, posteriors, simulate  # noqa: E402

def job(a):
    tag, P, y, s, cond, tpr, fpr, e, sim, learn = a
    st = simulate.run_session(P, y, s, cond, sim["primary_lambda"], tpr, fpr, seed=[s, e, int(round(sim["primary_lambda"] * 100))],
                              n_goals=sim["n_goals"], max_trials=sim["max_trials"], eps=sim["eps"], alpha=sim["alpha"],
                              zipf=sim["zipf"], t_mi=sim["t_mi"], t_errp=sim["t_errp"], learn_history=learn)
    return tag, s, simulate.summarise(st)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(RESEARCH, "configs", "closedloop.yaml"))
    ap.add_argument("--tag", default="diagnostics")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    sim = cfg["sim"]
    ops = errp.operating_points(cfg["errp_run"])
    decs = [cfg["headline_decoder"], cfg["graph_decoder"]]
    jobs = []
    for dname in decs:
        d = posteriors.load(dname)
        for s in range(1, 10):
            P, y = d["P"][s], d["y"][s]
            for e, (en, o) in enumerate(ops.items()):
                jobs.append(((dname, "C2 KG history frozen (diagnostic)"), P, y, s, "C2", o["tpr"], o["fpr"], e, sim, False))
                jobs.append(((dname, "C2 as pre-registered"), P, y, s, "C2", o["tpr"], o["fpr"], e, sim, True))
                for cond in ("C3", "C5"):
                    jobs.append(((dname, f"{cond} ErrP {en}"), P, y, s, cond, o["tpr"], o["fpr"], e, sim, True))
            for cond in ("C3", "C5"):
                jobs.append(((dname, f"{cond} perfect ErrP (TPR 1, FPR 0)"), P, y, s, cond, 1.0, 0.0, 0, sim, True))
    with Pool(4) as pool:
        res = pool.map(job, jobs, chunksize=8)
    agg = {}
    for tag, s, r in res:
        agg.setdefault(tag, {}).setdefault(s, []).append(r)
    out = {}
    for (dname, name), by_s in agg.items():
        keys = by_s[next(iter(by_s))][0].keys()
        subj = {s: {k: float(np.mean([r[k] for r in rs])) for k in keys} for s, rs in by_s.items()}
        out.setdefault(dname, {})[name] = {k: float(np.mean([v[k] for v in subj.values()])) for k in keys}
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    od = os.path.join(RESEARCH, "runs", f"{ts}-closedloop-{a.tag}")
    os.makedirs(od, exist_ok=True)
    json.dump({"note": "POST-HOC diagnostics, not pre-registered", "config": cfg, "config_file": a.config,
               "results": out},
              open(os.path.join(od, "metrics.json"), "w"), indent=1)
    for dname, rows in out.items():
        print(f"\n{dname} (lambda={sim['primary_lambda']}, mean of 9 subjects)")
        print(f"{'case':<40s} succ%  wrong/100  goals/min  falseRB/100  committedErr%")
        for name, r in rows.items():
            print(f"{name:<40s} {100*r['success_rate']:6.2f} {r['wrong_exec_per_100']:9.2f} {r['goals_per_min']:9.2f} "
                  f"{r['false_rollback_per_100']:10.2f} {100*r['token_err_committed']:10.2f}")
    print("written", od)

if __name__ == "__main__":
    main()
