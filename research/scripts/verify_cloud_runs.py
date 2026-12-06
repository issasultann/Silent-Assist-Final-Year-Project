"""Check a downloaded cloud results folder before any number from it is used.

  python scripts/verify_cloud_runs.py runs/cloud-v1/runs [--expect v1]

For every job (*.json next to *_logits.npy) in every <root>/*-improve-*/ folder:
  * recompute the accuracy from the saved logits with the LOCAL copy of the labels
    (session E for sd/ft/loso/fs; the session-T validation fold for cv/ftcv) and require
    it to equal the job's own `correct` / `n` exactly (this also proves the trial order on
    the cloud machine matches ours);
  * require finite logits of shape (n, 4);
  * count jobs per variant and compare with the pre-registered design (--expect v1|v2).
Exit code 1 if anything fails.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RESEARCH)


def labels(s, sess, cache={}):
    if (s, sess) not in cache:
        from sfegat import data
        cache[s, sess] = np.asarray(data.load_subject(s, sess, tmin=2.0, tmax=2.1)[1])
    return cache[s, sess]


def cv_val_idx(y, fold):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(4, shuffle=True, random_state=0).split(y, y))[fold][1]


# pre-registered designs: kind-tag -> (variants, seeds-or-folds per subject)
EXPECT = {
    "v1": {"cv-select4": (7, 4), "sd-final5": (3, 5), "loso-final": (3, 1), "ftcv-ft4": (1, 4),
           "ft-ft5": (1, 5), "sd-abl-noevo": (1, 3), "sd-abl-norecon": (1, 3), "sd-abl-noea": (1, 3),
           "sd-abl-mean": (1, 3), "sd-abl-permgraph": (1, 3), "sd-abl-nograph": (1, 3)},
    # fs jobs are stored per (model, k) as variant "<model>_k<k>": 4 models x 4 k = 16 variants,
    # 3 seeds each (same 432-job design as V3; fixed 2026-12-08, it was written as (4, 12))
    "v2": {"loso-v2": (4, 3), "fs-v2": (16, 3)},
}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--expect", choices=sorted(EXPECT), default=None)
    a = ap.parse_args()
    bad, n_jobs, seen = [], 0, {}
    for d in sorted(glob.glob(os.path.join(a.root, "*-improve-*"))):
        tag = re.sub(r"^\d{8}-\d{6}-improve-", "", os.path.basename(d))
        per_var = {}
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            if os.path.basename(f) in ("config.json", "summary.json"):
                continue
            r = json.load(open(f))
            lp = f[:-5] + "_logits.npy"
            if not os.path.exists(lp):
                bad.append(f"{f}: no logits")
                continue
            L = np.load(lp)
            s = r["subject"]
            if r["kind"] in ("cv", "ftcv"):
                yT = labels(s, "T")
                y = yT[cv_val_idx(yT, r["fold"])]
            else:
                y = labels(s, "E")
            ok = (L.shape == (len(y), 4) and np.isfinite(L).all()
                  and int((L.argmax(1) == y).sum()) == r["correct"] and r["n"] == len(y))
            if not ok:
                bad.append(f"{os.path.basename(d)}/{os.path.basename(f)}: shape {L.shape}, "
                           f"recomputed {int((L.argmax(1) == y).sum()) if L.shape[0] == len(y) else '?'}"
                           f" vs json {r['correct']}/{r['n']}")
            if r.get("accuracy_adabn") is not None:
                La = np.load(f[:-5] + "_adabn_logits.npy")
                if int((La.argmax(1) == y).sum()) != r["correct_adabn"]:
                    bad.append(f"{f}: AdaBN logits disagree with json")
            per_var.setdefault(r["variant"], []).append(r)
            n_jobs += 1
        seen[tag] = per_var
        print(f"{os.path.basename(d):45s} " + ", ".join(
            f"{v}: {len(rs)} jobs, {sum(x['correct'] for x in rs)}/{sum(x['n'] for x in rs)}"
            for v, rs in sorted(per_var.items())))
    if a.expect:
        for tag, (nv, per_subj) in EXPECT[a.expect].items():
            pv = seen.get(tag)
            if pv is None:
                bad.append(f"missing run folder *-improve-{tag}")
                continue
            if len(pv) != nv or any(len(rs) != 9 * per_subj for rs in pv.values()):
                bad.append(f"{tag}: expected {nv} variant(s) x {9 * per_subj} jobs, got "
                           + str({v: len(rs) for v, rs in pv.items()}))
    print(f"\n{n_jobs} jobs checked; {len(bad)} problem(s)")
    for b in bad:
        print("  FAIL", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
