"""Collect improving-results runs into one markdown report (floored to 2 dp).

  python scripts/improve_report.py --runs runs [--classic runs/20261205-143254-improve-classic]
      [--out runs/improve_report.md]

Reads every runs/*-improve-*/ job json + logits. For SD-type runs it reports, per variant:
per-seed mean accuracy, the logit-average seed ensemble, and (if --classic is given)
the pre-registered hybrid  p = 1/2 softmax(ensemble logits) + 1/2 p(FB-TS+LR+EA).
Paper numbers (Gao, Cao & Ma, Sensors 2026, Fig. 3 / Table 3) are printed alongside.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RESEARCH)

PAPER_SD = [80.21, 61.46, 89.24, 70.49, 72.92, 71.88, 86.11, 85.07, 81.94]   # mean 77.70
PAPER_SI = [70.14, 52.08, 77.43, 67.71, 55.21, 56.94, 74.31, 79.17, 66.32]   # mean 66.59


def fl(x):
    """Floor a fraction to a percentage with 2 dp (house rule: never round up)."""
    return "%.2f" % (math.floor(x * 10000 + 1e-9) / 100)


def softmax(L):
    e = np.exp(L - L.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def labels_E(s, cache={}):
    if s not in cache:
        from sfegat import data
        cache[s] = data.load_subject(s, "E", tmin=2.0, tmax=2.1)[1]
    return cache[s]


def jobs(run_dir):
    out = []
    for f in glob.glob(os.path.join(run_dir, "*.json")):
        if os.path.basename(f) in ("config.json", "summary.json"):
            continue
        r = json.load(open(f))
        r["_logits"] = f[:-5] + "_logits.npy"
        out.append(r)
    return out


def row(name, accs_by_subj, total=None):
    cells = [fl(accs_by_subj[s]) if s in accs_by_subj else "—" for s in range(1, 10)]
    mean = np.mean([accs_by_subj[s] for s in accs_by_subj]) if accs_by_subj else float("nan")
    tail = f"**{fl(mean)}**" + (f" ({total})" if total else "")
    n = len(accs_by_subj)
    return f"| {name} | " + " | ".join(cells) + f" | {tail}{'' if n == 9 else f' [{n}/9 subj]'} |"


HDR = "| Model | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |\n|---|---|---|---|---|---|---|---|---|---|---|"


def sd_section(run_dirs, classic):
    lines = []
    by_var = {}
    for d in run_dirs:
        for r in jobs(d):
            by_var.setdefault(r["variant"], []).append(r)
    for v, rs in sorted(by_var.items()):
        seeds = sorted({r["seed"] for r in rs})
        per_seed = {}
        for r in rs:
            per_seed.setdefault(r["subject"], []).append(r["accuracy"])
        lines.append(row(f"{v} — mean of {len(seeds)} seed(s)",
                         {s: float(np.mean(a)) for s, a in per_seed.items()}))
        if all("accuracy_adabn" in r for r in rs):          # v2 LOSO: label-free AdaBN logits
            ab = {}
            for r in rs:
                ab.setdefault(r["subject"], []).append(r["accuracy_adabn"])
            lines.append(row(f"{v} + AdaBN — mean of {len(seeds)} seed(s)",
                             {s: float(np.mean(a)) for s, a in ab.items()}))
            if len(seeds) > 1:
                ens_ab, c_ab = {}, 0
                for s in sorted(ab):
                    P = softmax(np.mean([np.load(r["_logits"].replace("_logits.npy", "_adabn_logits.npy"))
                                         for r in rs if r["subject"] == s], 0))
                    ens_ab[s] = float((P.argmax(1) == labels_E(s)).mean())
                    c_ab += int((P.argmax(1) == labels_E(s)).sum())
                lines.append(row(f"{v} + AdaBN — {len(seeds)}-seed ensemble", ens_ab, f"{c_ab}/{288 * len(ens_ab)}"))
        if len(seeds) > 1 or classic:
            ens, hyb, c_e, c_h = {}, {}, 0, 0
            for s in sorted(per_seed):
                Ls = [np.load(r["_logits"]) for r in rs if r["subject"] == s]
                y = labels_E(s)
                P = softmax(np.mean(Ls, 0))
                ens[s] = float((P.argmax(1) == y).mean())
                c_e += int((P.argmax(1) == y).sum())
                if classic:
                    Q = np.load(os.path.join(classic, f"fbts_lr_ea_sd_A{s:02d}_proba.npy"))
                    H = 0.5 * P + 0.5 * Q
                    hyb[s] = float((H.argmax(1) == y).mean())
                    c_h += int((H.argmax(1) == y).sum())
            if len(seeds) > 1:
                lines.append(row(f"{v} — {len(seeds)}-seed ensemble", ens, f"{c_e}/{288 * len(ens)}"))
            if classic and not v.startswith(("eegnet", "atcnet")):
                lines.append(row(f"{v} ⊕ FB-TS+EA — hybrid (ours)", hyb, f"{c_h}/{288 * len(hyb)}"))
    return lines


def cv_section(run_dirs):
    lines = []
    by_var = {}
    for d in run_dirs:
        for r in jobs(d):
            by_var.setdefault(r["variant"], {}).setdefault(r["subject"], []).append(r)
    for v, subj in sorted(by_var.items()):
        acc = {s: sum(r["correct"] for r in rs) / sum(r["n"] for r in rs) for s, rs in subj.items()}
        c = sum(r["correct"] for rs in subj.values() for r in rs)
        n = sum(r["n"] for rs in subj.values() for r in rs)
        folds = sorted({r["fold"] for rs in subj.values() for r in rs})
        lines.append(row(f"{v} (folds {','.join(map(str, folds))})", acc, f"{c}/{n}"))
    return lines


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")         # Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(RESEARCH, "runs"))
    ap.add_argument("--classic", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(os.path.join(a.runs, "*-improve-*")) if os.path.isdir(d)
                  and not re.search(r"smoke|quick", d))
    kinds = {}
    for d in dirs:
        k = re.search(r"-improve-([a-z]+)", d).group(1)
        kinds.setdefault(k, []).append(d)
    out = ["# SFE-GAT+ results report (auto-generated by scripts/improve_report.py)", "",
           "Accuracies in %, floored to 2 dp. Paper = Gao, Cao & Ma, Sensors 2026 (Fig. 3).", ""]
    out += ["## Paper (reported)", HDR,
            row("SFE-GAT paper, SD", {i + 1: v / 100 for i, v in enumerate(PAPER_SD)}),
            row("SFE-GAT paper, LOSO", {i + 1: v / 100 for i, v in enumerate(PAPER_SI)}), ""]
    for k, title in (("cv", "Session-T CV (selection only)"), ("ftcv", "Fine-tune, session-T CV")):
        if k in kinds:
            out += [f"## {title}", "Runs: " + ", ".join(os.path.basename(d) for d in kinds[k]),
                    HDR] + cv_section(kinds[k]) + [""]
    for k, title in (("sd", "Subject-dependent, T → E (paper protocol)"),
                     ("ft", "LOSO-pretrain + fine-tune, T → E"),
                     ("fs", "v2 few-shot calibration: LOSO model fine-tuned on k trials/class of own T → E"),
                     ("loso", "Subject-independent (LOSO), test = held-out subject's E")):
        if k in kinds:
            out += [f"## {title}", "Runs: " + ", ".join(os.path.basename(d) for d in kinds[k]),
                    HDR] + sd_section(kinds[k], a.classic if k in ("sd", "ft") else None) + [""]
    text = "\n".join(out)
    path = a.out or os.path.join(a.runs, "improve_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("\nwritten", path)


if __name__ == "__main__":
    main()
