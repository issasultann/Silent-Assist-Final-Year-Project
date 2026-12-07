"""v2 GPU run scored locally: a brand-new user with no, or a few, labelled calibration trials.

  .venv/Scripts/python.exe scripts/calibration_v2.py \
      --loso runs/cloud-v2/runs/20261207-204957-improve-loso-v2 \
      --fs runs/cloud-v2/runs/20261208-034639-improve-fs-v2 [--workers 4]
  .venv/Scripts/python.exe scripts/calibration_v2.py --report-only runs/<id>-calibration-v2

Input: the Kaggle v2 run (scripts/cloud_pipeline_v2.sh), checked first with
scripts/verify_cloud_runs.py --expect v2. Output: runs/<timestamp>-calibration-v2/ with config.json,
env.json, metrics.json and report.md. Nothing is retrained.

Pre-registered vs post-hoc:
  * V1-V4 (cloud_pipeline_v2.sh header, saved before the run): every model, seed and k is reported,
    as the per-seed mean and as the 3-seed logit ensemble; session E chooses nothing.
  * L3-L4 (configs/loso_boost.yaml, saved before the v2 run): ErrP-gated bias adaptation (eta 0.05)
    and the closed loop (lambda 0.5; C0, C1, C2, C5) at temperature 1 on every LOSO decoder. They run
    here on each seed's single model and are averaged over the 3 seeds (seed 0 alone, the exact
    loso_boost form, is stored too). For the plain LOSO and AdaBN models this is the pre-registered
    analysis; for the few-shot models it is POST-HOC.
  * Statistics (post-hoc, as scripts/compare_paper.py): Wilson 95 % CI (trial sampling only) and an
    exact two-sided Wilcoxon test over the 9 subjects (p rounded up), against the paper's LOSO
    66.59 % for k = 0 (like for like) and its SD 77.70 % for k = 72 (= all of session T). k = 5-20
    against the paper's LOSO is context only: that number uses no labelled trial of the new user.
Caveats (repeated in report.md):
  (1) Each seed drew its OWN k trials per class, so a 3-seed ensemble at k < 72 has seen up to 3k
      distinct trials per class; the single-model rows are the clean k-trial numbers. The numbers of
      distinct trials are recomputed here with the same seeded draw.
  (2) Session T was Euclidean-aligned on all 288 of its trials (unlabelled) before the k trials were
      drawn, so the alignment saw more (unlabelled) data than the k calibration trials.
  (3) AdaBN and the per-session alignment of session E use all of the user's unlabelled E trials.
Accuracies are floored to 2 dp (house rule).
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
from scipy.stats import wilcoxon

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RESEARCH)
sys.path.insert(0, os.path.join(RESEARCH, "scripts"))

from closedloop import adapt, errp, posteriors  # noqa: E402
from compare_paper import wilson  # noqa: E402
from improve_report import PAPER_SD, PAPER_SI, fl  # noqa: E402
from loso_boost import _job, softmax  # noqa: E402

MODELS = {"plus_recon": "SFE-GAT+ (30 ep.)", "small_recon_mix_long": "small SFE-GAT+ (60 ep., mixup)",
          "eegnet_long": "EEGNet (200 ep.)", "atcnet_long": "ATCNet (200 ep.)"}
LEVELS = {"loso": "LOSO, no calibration", "adabn": "LOSO + AdaBN (label-free)", "k5": "k = 5 per class",
          "k10": "k = 10 per class", "k20": "k = 20 per class", "k72": "k = 72 per class (all of T)"}
SHOTS = {"loso": 0, "adabn": 0, "k5": 5, "k10": 10, "k20": 20, "k72": 72}
SEEDS = (0, 1, 2)
S = tuple(range(1, 10))
SEC_PER_TRIAL = (7.5, 8.0)   # one cue-paced IV-2a trial incl. the short break (docs/research/assistive-ux-safety.md)


def logit_file(a, model, level, s, seed):
    if level in ("loso", "adabn"):
        tail = "_adabn_logits.npy" if level == "adabn" else "_logits.npy"
        return os.path.join(a.loso, f"{model}_A{s:02d}_s{seed}_fNone{tail}")
    return os.path.join(a.fs, f"{model}_{level}_A{s:02d}_s{seed}_fNone_logits.npy")


def json_correct(a, model, level, s, seed):
    if level in ("loso", "adabn"):
        r = json.load(open(os.path.join(a.loso, f"{model}_A{s:02d}_s{seed}_fNone.json")))
        return r["correct_adabn"] if level == "adabn" else r["correct"]
    r = json.load(open(os.path.join(a.fs, f"{model}_{level}_A{s:02d}_s{seed}_fNone.json")))
    assert r["shots"] == SHOTS[level] and r["kind"] == "fs", r
    return r["correct"]


def test_stats(acc_by_subj, c, n, paper):
    """Pooled accuracy c/n with a Wilson CI for ONE model on 2592 trials, and an exact two-sided
    Wilcoxon over the 9 per-subject differences from the paper (p rounded UP)."""
    acc = np.array([acc_by_subj[s] for s in S])
    lo, hi = wilson(c / n * 2592, 2592)
    d = acc * 100 - np.array(paper)
    p = float(wilcoxon(d, alternative="two-sided", method="exact").pvalue) if np.any(d != 0) else 1.0
    return {"pooled": c / n, "correct": int(c), "n": int(n), "ci": [lo, hi],
            "mean_diff_pp": float(acc.mean() * 100 - np.mean(paper)), "wins": int((d > 0).sum()),
            "p": p, "p_up": math.ceil(p * 1000 - 1e-9) / 1000}


def distinct_trials(k):
    """Mean (over subjects) number of DISTINCT session-T trials per class that the 3 seeds' draws
    of k trials per class cover together: what a 3-seed ensemble has seen."""
    from sfegat.plus_train import few_shot_idx
    per = []
    for s in S:
        y = posteriors.labels(s, "T")
        idx = set()
        for seed in SEEDS:
            idx |= set(few_shot_idx(y, k, 1000 * s + 100 * seed + k).tolist())
        per.append(len(idx) / 4)
    return float(np.mean(per)), float(min(per)), float(max(per))


def f2(x):
    """Floor a value already in its unit to 2 dp (house rule)."""
    return f"{math.floor(x * 100 + 1e-9) / 100:.2f}"


def pp(x):
    """Floor a signed difference given in percentage points (never understates a gap)."""
    return f"{math.floor(x * 100 + 1e-9) / 100:.2f}"


def write_report(od, met, loso, fs, lb):
    """report.md from the metrics (also used by --report-only to rewrite it without re-simulating).
    Minutes: the upper estimate is rounded UP, so calibration time is never understated."""
    R = ["# v2 GPU run: a new user with no or a few labelled calibration trials (scripts/calibration_v2.py)", "",
         f"Runs: `{loso}` and `{fs}`. Accuracies in %, floored to 2 dp; differences are floored signed "
         "differences. Single = mean over the 3 seeds (pooled correct / 3 x 2592); ensemble = 3-seed logit mean.", "",
         "Caveats: (1) each seed drew its own k trials per class, so an ensemble at k < 72 has seen up to 3k distinct "
         "trials per class (row 'distinct'); (2) session T was aligned (EA) on all 288 of its trials, unlabelled; "
         "(3) AdaBN and the alignment of session E use all of the user's unlabelled E trials.", "",
         "## Accuracy on session E (single / ensemble)", "",
         "| Calibration | Minutes of cued trials | Distinct trials per class in the ensemble | " + " | ".join(MODELS.values()) + " |",
         "|---|---|---|" + "---|" * len(MODELS)]
    for lv, name in LEVELS.items():
        mins = met["minutes"].get(lv)
        dt = met["distinct_trials_per_class"].get(lv)
        cells = [f"{fl(met['accuracy'][m][lv]['single']['correct'] / met['accuracy'][m][lv]['single']['n'])} / "
                 f"{fl(met['accuracy'][m][lv]['ensemble']['correct'] / 2592)}" for m in MODELS]
        R.append(f"| {name} | {'0' if not mins else f'{mins[0]:.1f}-{math.ceil(mins[1] * 10 - 1e-9) / 10:.1f}'} | "
                 f"{'0' if not dt else f'{dt[0]:.1f} ({dt[1]:.1f}-{dt[2]:.1f})'} | " + " | ".join(cells) + " |")
    R += ["", "Per-seed pooled accuracy (single models):", ""]
    for m in MODELS:
        R.append(f"- {MODELS[m]}: " + "; ".join(
            f"{lv} " + "/".join(fl(v) for v in met['accuracy'][m][lv]['single']['per_seed_pooled']) for lv in LEVELS))
    hdr = ("| Model | Form | Reference | Pooled acc. (correct/n) | Wilson 95 % CI | Mean diff. (pp) | Subjects above | "
           "Wilcoxon p (exact, n = 9) |\n|---|---|---|---|---|---|---|---|")
    R += ["", "## Against the paper (post-hoc tests; LOSO 66.59 for k = 0, SD 77.70 for k = 72; k = 5-20 vs LOSO is context only)",
          "", hdr]
    for lv in LEVELS:
        for m in MODELS:
            for form in ("single", "ensemble"):
                ref = "vs_paper_sd" if lv == "k72" else "vs_paper_loso"
                t = met["stats"][m][lv][form][ref]
                R.append(f"| {MODELS[m]} | {LEVELS[lv]}, {form} | {'SD 77.70' if lv == 'k72' else 'LOSO 66.59'} | "
                         f"{fl(t['pooled'])} ({t['correct']}/{t['n']}) | {fl(t['ci'][0])}-{fl(t['ci'][1])} | "
                         f"{pp(t['mean_diff_pp'])} | {t['wins']}/9 | {t['p_up']:.3f} |")
    R += ["", "## Per subject (%)", "",
          "| Model | Form | " + " | ".join(f"A{s:02d}" for s in S) + " | Mean |", "|---|---|" + "---|" * 10,
          "| SFE-GAT paper, LOSO | reported | " + " | ".join(f"{v:.2f}" for v in PAPER_SI) + " | 66.59 |",
          "| SFE-GAT paper, SD | reported | " + " | ".join(f"{v:.2f}" for v in PAPER_SD) + " | 77.70 |"]
    for lv in LEVELS:
        for m in MODELS:
            for form in ("single", "ensemble"):
                ps = {int(kk): v for kk, v in met["accuracy"][m][lv][form]["per_subject"].items()}
                R.append(f"| {MODELS[m]} | {LEVELS[lv]}, {form} | " + " | ".join(fl(ps[s]) for s in S)
                         + f" | {fl(np.mean(list(ps.values())))} |")
    R += ["", "## ErrP-gated bias adaptation (L3; eta = 0.05, simulated ErrP outcomes, temperature 1), "
          "single models, mean over 3 seeds: none / ErrP-gated / true labels", "",
          "| Calibration | " + " | ".join(MODELS.values()) + " |", "|---|" + "---|" * len(MODELS)]
    for lv, name in LEVELS.items():
        R.append(f"| {name} | " + " | ".join(
            " / ".join(fl(met["adapt"][m][lv]["mean_over_seeds"][kk]) for kk in ("none", "errp", "oracle")) for m in MODELS) + " |")
    R += ["", f"## Closed loop (L4; SIMULATION, lambda = {lb['lambda']}, temperature 1), single models, mean over 3 seeds",
          "", "Each cell: goal success % / wrong actions per 100 goals / goals per min / committed token errors %", ""]
    for m in MODELS:
        R += [f"### {MODELS[m]}", "", "| Calibration | " + " | ".join(lb["conditions"]) + " |",
              "|---|" + "---|" * len(lb["conditions"])]
        for lv, name in LEVELS.items():
            cells = []
            for cnd in lb["conditions"]:
                r = met["sim"][m][lv][cnd]["mean_over_seeds"]
                cells.append(f"{fl(r['success_rate'])} / {f2(r['wrong_exec_per_100'])} / {f2(r['goals_per_min'])} / "
                             f"{fl(r['token_err_committed'])}")
            R.append(f"| {name} | " + " | ".join(cells) + " |")
        R.append("")
    open(os.path.join(od, "report.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))
    print("written", od)



def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--loso", help="the v2 LOSO run folder (with AdaBN logits)")
    ap.add_argument("--fs", help="the v2 few-shot run folder")
    ap.add_argument("--report-only", default=None, help="an existing calibration-v2 run: rewrite its "
                    "report.md from its metrics.json and config.json (no re-simulation)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="calibration-v2")
    a = ap.parse_args()
    if a.report_only:
        cfg = json.load(open(os.path.join(a.report_only, "config.json")))
        met = json.load(open(os.path.join(a.report_only, "metrics.json")))
        write_report(a.report_only, met, cfg["loso_run"], cfg["fs_run"], cfg["L3_L4_from_loso_boost_yaml"])
        return
    assert a.loso and a.fs, "--loso and --fs are required"
    lb = yaml.safe_load(open(os.path.join(RESEARCH, "configs", "loso_boost.yaml"), encoding="utf-8"))
    sim = yaml.safe_load(open(os.path.join(RESEARCH, "configs", "closedloop.yaml"), encoding="utf-8"))["sim"]
    od = os.path.join(RESEARCH, "runs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + a.tag)
    os.makedirs(od)
    json.dump({"loso_run": a.loso, "fs_run": a.fs, "models": MODELS, "levels": LEVELS, "seeds": SEEDS,
               "L3_L4_from_loso_boost_yaml": {k: lb[k] for k in ("eta", "lambda", "conditions", "temperature")},
               "closedloop_sim": sim, "sec_per_trial": SEC_PER_TRIAL},
              open(os.path.join(od, "config.json"), "w"), indent=2)
    import scipy
    json.dump({"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
               "platform": platform.platform()}, open(os.path.join(od, "env.json"), "w"), indent=2)

    y = {s: posteriors.labels(s, "E") for s in S}
    L = {}                                                   # (model, level, seed, s) -> logits
    for m in MODELS:
        for lv in LEVELS:
            for seed in SEEDS:
                for s in S:
                    x = np.load(logit_file(a, m, lv, s, seed))
                    assert x.shape == (288, 4) and np.isfinite(x).all()
                    assert int((x.argmax(1) == y[s]).sum()) == json_correct(a, m, lv, s, seed), (m, lv, s, seed)
                    L[(m, lv, seed, s)] = x
    print(f"loaded and re-checked {len(L)} logit files", flush=True)

    met = {"accuracy": {}, "stats": {}, "distinct_trials_per_class": {}, "minutes": {}, "adapt": {}, "sim": {}}
    for lv, k in SHOTS.items():
        if k:
            met["minutes"][lv] = [4 * k * t / 60 for t in SEC_PER_TRIAL]
            met["distinct_trials_per_class"][lv] = distinct_trials(k)
    for m in MODELS:
        for lv in LEVELS:
            c = {seed: {s: int((L[(m, lv, seed, s)].argmax(1) == y[s]).sum()) for s in S} for seed in SEEDS}
            ens = {s: int((np.mean([L[(m, lv, seed, s)] for seed in SEEDS], 0).argmax(1) == y[s]).sum()) for s in S}
            single_subj = {s: float(np.mean([c[seed][s] for seed in SEEDS])) / 288 for s in S}
            acc = {"single": {"per_subject": single_subj, "correct": sum(sum(v.values()) for v in c.values()),
                              "n": 2592 * len(SEEDS), "per_seed_pooled": [sum(c[seed].values()) / 2592 for seed in SEEDS]},
                   "ensemble": {"per_subject": {s: ens[s] / 288 for s in S}, "correct": sum(ens.values()), "n": 2592}}
            met["accuracy"].setdefault(m, {})[lv] = acc
            st = {}
            for form in ("single", "ensemble"):
                r = acc[form]
                st[form] = {"vs_paper_loso": test_stats(r["per_subject"], r["correct"], r["n"], PAPER_SI),
                            "vs_paper_sd": test_stats(r["per_subject"], r["correct"], r["n"], PAPER_SD)}
            met["stats"].setdefault(m, {})[lv] = st

    # L3: ErrP-gated bias adaptation, per seed's single model at temperature 1
    ops = errp.operating_points()
    T, eta = lb["temperature"], lb["eta"]
    for m in MODELS:
        for lv in LEVELS:
            per_seed = []
            for seed in SEEDS:
                r = {"errp": {}, "oracle": {}, "none": {}}
                for s in S:
                    P = softmax(L[(m, lv, seed, s)], T)
                    r["none"][s] = adapt.prequential(P, y[s], "none")
                    r["oracle"][s] = adapt.prequential(P, y[s], "oracle", eta=eta)
                    r["errp"][s] = float(np.mean([adapt.prequential(P, y[s], "errp", o["tpr"], o["fpr"], eta,
                                                                    seed=1000 * s + i) for i, o in enumerate(ops.values())]))
                per_seed.append({kk: float(np.mean(list(v.values()))) for kk, v in r.items()})
            met["adapt"].setdefault(m, {})[lv] = {
                "mean_over_seeds": {kk: float(np.mean([p[kk] for p in per_seed])) for kk in per_seed[0]},
                "seed0": per_seed[0], "per_seed": per_seed}
    print("ErrP-gated adaptation done", flush=True)

    # L4: closed loop, per seed's single model at temperature 1
    jobs = [(f"{m}|{lv}|{seed}", softmax(L[(m, lv, seed, s)], T), y[s], s, cnd, lb["lambda"], o["tpr"], o["fpr"], e, sim)
            for m in MODELS for lv in LEVELS for seed in SEEDS for s in S for cnd in lb["conditions"]
            for e, o in enumerate(ops.values())]
    print(f"closed loop: {len(jobs)} simulated sessions on {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(_job, jobs, chunksize=16)
    agg = {}
    for name, s, cnd, r in res:
        agg.setdefault(name, {}).setdefault(cnd, {}).setdefault(s, []).append(r)
    keys = list(res[0][3].keys())
    for m in MODELS:
        for lv in LEVELS:
            out = {}
            for cnd in lb["conditions"]:
                seed_means = []
                for seed in SEEDS:
                    by_s = agg[f"{m}|{lv}|{seed}"][cnd]
                    subj = {s: {kk: float(np.mean([r[kk] for r in rs])) for kk in keys} for s, rs in by_s.items()}
                    seed_means.append({kk: float(np.mean([v[kk] for v in subj.values()])) for kk in keys})
                out[cnd] = {"mean_over_seeds": {kk: float(np.mean([sm[kk] for sm in seed_means])) for kk in keys},
                            "seed0": seed_means[0], "per_seed": seed_means}
            met["sim"].setdefault(m, {})[lv] = out
    json.dump(met, open(os.path.join(od, "metrics.json"), "w"), indent=1, default=str)

    write_report(od, met, a.loso, a.fs, lb)

if __name__ == "__main__":
    main()
