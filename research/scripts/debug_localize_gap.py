"""Diagnostic: where does the GNN lose the signal that sLDA finds?

Same split as debug_train_eval_gap.py (session T, 4-fold stratified, fold 0), only
session-T data. Variants change one thing at a time against the root+flatten base:
  base      root + flatten readout (SFE-GAT+ diag base)
  noedge    conn/w all zero -> every GATv2 sees only its self-loop (= per-node MLP)
  fullg     fixed complete graph instead of per-trial PLV graph
  noevo     evolution blocks keep the input graph (evolve=False)
  reg       dropout 0.7 + weight decay 1e-2
  adamw     AdamW lr 1e-3, wd 1e-2
Flags: --crops (5 crops/trial, test = mean crop logit), --names a,b.
Prints eval-mode train/val accuracy per variant, plus sLDA on the same tensors.
"""
import copy
import sys

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, r"C:\Users\AK\Documents\FYP\research")
from sfegat import fasttrain as ft  # noqa: E402

torch.set_num_threads(4)
BASE = {"features": {"log10": True, "standardize": "channel_band"},
        "graph": {"tau": 0.3, "eta": 0.5},
        "model": {"dropout": 0.5, "root": True, "readout": "flatten"},
        "train": {"lr": 0.01, "weight_decay": 1e-3, "batch_size": 64, "epochs": 30}}


def variant(name):
    c = copy.deepcopy(BASE)
    if name == "noevo":
        c["model"]["evolve"] = False
    elif name == "reg":
        c["model"]["dropout"] = 0.7
        c["train"]["weight_decay"] = 1e-2
    elif name == "adamw":
        c["train"].update(optimizer="adamw", lr=1e-3, weight_decay=1e-2)
    return c


def strip_edges(d):
    return {**d, "conn": torch.zeros_like(d["conn"]), "w": torch.zeros_like(d["w"])}


def full_graph(d):
    eye = torch.eye(22, dtype=torch.bool)
    conn = (~eye).expand_as(d["conn"]).clone()
    return {**d, "conn": conn, "w": conn.float()}


def acc(m, d):
    return float((ft.predict(m, d).argmax(1) == d["y"].numpy()).mean())


args = sys.argv[1:]
if "--crops" in args:           # stage-2 check: 3-s crops every 0.25 s (5 per trial)
    args.remove("--crops")
    BASE["features"]["crops"] = {"win": 3.0, "stride": 0.25}
names = ["base", "noedge", "fullg", "noevo", "reg", "adamw"]
if "--names" in args:
    i = args.index("--names")
    names = args[i + 1].split(",")
    del args[i:i + 2]
subjects = [int(s) for s in args] or [8, 3]
for subj in subjects:
    T = ft.load_session(subj, "T", BASE)
    y = T["y"].numpy()
    tr, va = list(StratifiedKFold(4, shuffle=True, random_state=0).split(y, y))[0]
    a, b = ft.subset(T, tr), ft.subset(T, va)
    sc = ft.fit_scaler(a, BASE)
    a, b = ft.apply_scaler(a, sc, BASE), ft.apply_scaler(b, sc, BASE)
    lda = LDA(solver="lsqr", shrinkage="auto").fit(a["x"].reshape(len(tr), -1).numpy(), y[tr])
    print(f"A0{subj} sLDA val {(lda.predict(b['x'].reshape(len(va), -1).numpy()) == y[va]).mean():.3f}",
          flush=True)
    for nm in names:
        cfg = variant(nm)
        aa, bb = a, b
        if nm == "noedge":
            aa, bb = strip_edges(a), strip_edges(b)
        elif nm == "fullg":
            aa, bb = full_graph(a), full_graph(b)
        ft.seed_all(0)
        m = ft.fit(ft.make_model(cfg), aa, cfg, 0)
        print(f"A0{subj} {nm:7s} train {acc(m, aa):.3f}  val {acc(m, bb):.3f}", flush=True)
