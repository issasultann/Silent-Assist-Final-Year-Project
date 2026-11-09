"""Fast trainer on the dense SFE-GAT (``sfegat.dense``). Plan A engine.

Same protocol as ``train.py`` (SGD, batch 64, fixed epoch count, last epoch, CE), but
on dense tensors, plus the pre-registered variants as config switches:

features.log10        V10: node features = log10(band power in uV^2)
features.standardize  "none" | "channel_band": z-score each (channel, band) with
                      mean/std fitted on the TRAINING trials only (stored with the
                      model so the browser can apply the same transform)
model.residual        V1 (released code)
model.dropout         0.5 paper, 0.2 code (V2)
model.straight_through V7
train.recon_weight    V6 lambda (0 = paper CE-only)
train.momentum        paper silent; 0 is P0

Nothing here ever looks at session E except ``evaluate`` on a finished model.
"""
import json
import os
import time

import numpy as np

FEATURE_DEFAULTS = {"variant": "paper", "log10": False, "standardize": "none", "node_id": "none"}

# Electrode positions (metres, MNE ``standard_1005`` montage, head frame) for the 22
# BCI IV-2a channels in ``data.CHANNELS`` order. Used by node_id = "coords" (V13).
COORDS_1005 = (
    (0.0003, 0.0585, 0.0665), (-0.0602, 0.0227, 0.0555), (-0.0341, 0.0260, 0.0800),
    (0.0004, 0.0274, 0.0887), (0.0348, 0.0264, 0.0788), (0.0623, 0.0237, 0.0556),
    (-0.0803, -0.0138, 0.0292), (-0.0654, -0.0116, 0.0644), (-0.0362, -0.0100, 0.0898),
    (0.0004, -0.0092, 0.1002), (0.0377, -0.0096, 0.0884), (0.0671, -0.0109, 0.0636),
    (0.0835, -0.0128, 0.0292), (-0.0636, -0.0470, 0.0656), (-0.0355, -0.0473, 0.0913),
    (0.0004, -0.0473, 0.0994), (0.0384, -0.0471, 0.0907), (0.0666, -0.0466, 0.0656),
    (-0.0286, -0.0805, 0.0754), (0.0003, -0.0811, 0.0826), (0.0319, -0.0805, 0.0767),
    (0.0002, -0.1022, 0.0506),
)


def node_id_matrix(mode):
    """[22, k] per-node identity features appended AFTER scaling (V13).

    The paper's model is permutation-equivariant (shared GATv2 weights) and ends in a
    mean pool, so without this it cannot tell C3 from C4 except through the per-trial
    PLV topology. "coords": 10-05 positions x 10 (about [-1, 1]); "onehot": I_22.
    """
    import torch
    if mode == "none":
        return None
    if mode == "coords":
        return torch.tensor(COORDS_1005, dtype=torch.float32) * 10.0
    if mode == "onehot":
        return torch.eye(22)
    raise ValueError(mode)


def in_dim(cfg):
    m = node_id_matrix({**FEATURE_DEFAULTS, **cfg.get("features", {})}["node_id"])
    return 8 + (0 if m is None else m.shape[1])


def load_session(subject, session, cfg):
    """Raw dense tensors for one session, trial-major so splits stay per trial:
    x [n, K, 22, 8], conn/w [n, K, 22, 22], y [n]. K = 1 without crops."""
    import torch
    from sfegat import graph, preprocess
    from sfegat.dense import to_dense
    f = {**FEATURE_DEFAULTS, **cfg.get("features", {})}
    cr = f.get("crops")
    if cr:
        from sfegat import crops
        c = crops.load(subject, session, cr["win"], cr["stride"], f["variant"])
    else:
        c = preprocess.load_features(subject, session, f["variant"])
        c = {"H": c["H"][:, None], "plv": c["plv"][:, None], "y": c["y"]}
    n, K = c["H"].shape[:2]
    plv = c["plv"].reshape(n * K, 22, 22)
    g = graph.zscore_threshold(plv, tau=cfg["graph"]["tau"], weighted=True)
    H = c["H"].reshape(n * K, 22, -1)
    H = np.log10(H) if f["log10"] else H
    x, conn, w = to_dense(H, g["edge_index"], g["edge_weight"])
    if cfg["graph"].get("mode", "plv") == "full":      # diagnostic: fixed complete graph
        conn = ~torch.eye(22, dtype=torch.bool).expand(n * K, 22, 22).clone()
        w = conn.float()
    elif cfg["graph"].get("mode", "plv") == "none":    # ablation: no edges, self-loops only
        conn = torch.zeros_like(conn)
        w = torch.zeros_like(w)
    if not cfg["model"].get("gcn_edge_weight", True):
        w = conn.float()
    return {"x": x.view(n, K, 22, -1), "conn": conn.view(n, K, 22, 22),
            "w": w.view(n, K, 22, 22), "y": torch.as_tensor(c["y"], dtype=torch.long)}


def flatten(d):
    """Trial-major -> one graph per crop (labels repeated)."""
    n, K = d["x"].shape[:2]
    return {"x": d["x"].reshape(n * K, 22, -1), "conn": d["conn"].reshape(n * K, 22, 22),
            "w": d["w"].reshape(n * K, 22, 22), "y": d["y"].repeat_interleave(K)}


def subset(d, idx):
    import torch
    idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
    return {k: v[idx] for k, v in d.items()}


def concat(ds):
    import torch
    return {k: torch.cat([d[k] for d in ds]) for k in ds[0]}


def fit_scaler(train, cfg):
    """Feature scaler fitted on training trials only. Returns (mean, std) or None."""
    mode = {**FEATURE_DEFAULTS, **cfg.get("features", {})}["standardize"]
    if mode == "none":
        return None
    x = train["x"].reshape(-1, 22, train["x"].shape[-1])
    if mode == "channel_band":
        mu, sd = x.mean(0), x.std(0)
    elif mode == "band":
        mu, sd = x.mean((0, 1), keepdim=True)[0], x.std((0, 1), keepdim=True)[0]
    else:
        raise ValueError(mode)
    return mu, sd.clamp_min(1e-6)


def apply_scaler(d, scaler, cfg=None):
    """Train-fit scaling, then (if configured) append the node-identity columns."""
    import torch
    x = d["x"] if scaler is None else (d["x"] - scaler[0]) / scaler[1]
    nid = node_id_matrix({**FEATURE_DEFAULTS, **(cfg or {}).get("features", {})}["node_id"])
    if nid is not None:
        x = torch.cat([x, nid.expand(*x.shape[:-1], nid.shape[1])], -1)
    return {**d, "x": x}


def make_model(cfg):
    from sfegat.dense import DenseSFEGAT
    m = cfg["model"]
    return DenseSFEGAT(in_dim=in_dim(cfg), dropout=m["dropout"], residual=m.get("residual", False),
                       eta=cfg["graph"]["eta"], gcn_edge_weight=m.get("gcn_edge_weight", True),
                       evolve=m.get("evolve", True),
                       straight_through=m.get("straight_through", False),
                       readout=m.get("readout", "mean"), root=m.get("root", False))


def fit(model, train, cfg, seed, log_path=None, val=None):
    """Train for cfg.train.epochs. ``val`` (session-T held-out only) is logged, never
    used to stop or select."""
    import torch
    import torch.nn.functional as F
    t = cfg["train"]
    train = flatten(train)
    lam = float(t.get("recon_weight", 0.0))
    if t.get("optimizer", "sgd") == "adamw":             # SFE-GAT+ option; paper = SGD
        opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    else:
        opt = torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t.get("momentum", 0.0),
                              weight_decay=t["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    n, bs = len(train["y"]), t["batch_size"]
    log = open(log_path, "w") if log_path else None
    every = int(t.get("log_every", 10))
    for ep in range(1, t["epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot, correct = 0.0, 0
        for s in range(0, n, bs):
            i = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            if lam > 0:
                out, aux = model(train["x"][i], train["conn"][i], train["w"][i], return_aux=True)
                loss = F.cross_entropy(out, train["y"][i]) + lam * aux["recon"]
            else:
                out = model(train["x"][i], train["conn"][i], train["w"][i])
                loss = F.cross_entropy(out, train["y"][i])
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(i)
            correct += int((out.argmax(-1) == train["y"][i]).sum())
        if log and (ep % every == 0 or ep == 1 or ep == t["epochs"]):
            rec = {"epoch": ep, "train_loss": tot / n, "train_acc": correct / n}
            if val is not None:
                rec["val_acc"] = float((predict(model, val).argmax(1) == val["y"].numpy()).mean())
            log.write(json.dumps(rec) + "\n")
            log.flush()
    if log:
        log.close()
    return model


def predict(model, d, bs=256):
    """Per-trial logits [n, 4]; with crops, the mean of the K crop logits."""
    import torch
    n, K = d["x"].shape[:2]
    f = flatten(d)
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, n * K, bs):
            out.append(model(f["x"][s:s + bs], f["conn"][s:s + bs], f["w"][s:s + bs]))
    return torch.cat(out).view(n, K, -1).mean(1).numpy()


def keep_fractions(model, d):
    """Eval-mode fraction of the input edges kept after each evo block (inertness check)."""
    import torch
    f = flatten(d)
    model.eval()
    with torch.no_grad():
        _, aux = model(f["x"], f["conn"], f["w"], return_aux=True)
    base = float(aux["keeps"][0].sum())
    if base == 0:                       # graph.mode "none": no edges to keep
        return None
    return [float(k.sum()) / base for k in aux["keeps"][1:]]


def metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "correct": int((np.asarray(y_true) == np.asarray(y_pred)).sum()),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
            "kappa": float(cohen_kappa_score(y_true, y_pred)), "n": int(len(y_true))}


def seed_all(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_model(model, scaler, out_dir, cfg):
    import torch
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    if scaler is not None:
        np.savez(os.path.join(out_dir, "scaler.npz"), mean=scaler[0].numpy(), std=scaler[1].numpy())
    with open(os.path.join(out_dir, "features.json"), "w") as f:
        json.dump({**FEATURE_DEFAULTS, **cfg.get("features", {})}, f, indent=2)


def timed(fn):
    def wrap(*a, **k):
        t0 = time.time()
        r = fn(*a, **k)
        r["seconds"] = round(time.time() - t0, 1)
        return r
    return wrap
