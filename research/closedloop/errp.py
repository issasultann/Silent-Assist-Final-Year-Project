"""Real ErrP detector operating points (BNCI 013-2015, cross-session S1 -> S2).

Source: research/runs/errp-B-slda-20261014-160835-36b562d0/metrics.json, key
per_subject.Sxx.s2_thr_ii_ba_max. The detector (shrinkage LDA on 8 fronto-central channels x 9
windows) was fitted on session 1 only and its threshold (BA-max on session-1 out-of-fold scores)
was fixed before session 2 was scored (docs/errp.md §3). TPR = P(detect | error),
FPR = P(detect | correct). These are class-conditional rates, so they do not depend on how often
the MI decoder errs.

Assumption (stated in the report): ErrP detectability is independent of MI decodability, so
each BCI IV-2a subject is paired with each of the 6 BNCI 013-2015 subjects and results are
averaged over the 6 pairings.
"""
import glob
import json
import os

RESEARCH = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
RUN = "errp-B-slda-20261014-160835-36b562d0"


def operating_points(run=RUN):
    path = glob.glob(os.path.join(RESEARCH, "runs", run, "metrics.json"))[0]
    m = json.load(open(path))
    out = {}
    for name, v in sorted(m["per_subject"].items()):
        op = v["s2_thr_ii_ba_max"]
        out[name] = {"tpr": float(op["tpr"]), "fpr": float(op["fpr"]), "auc": float(v["s2_auc"])}
    return out
