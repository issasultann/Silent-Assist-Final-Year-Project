"""Trainer for the raw-EEG models in ``plus_nets`` (SFE-GAT+ and the EEGNet baseline).

Data for one session: X [n, 22, T_load] after band-pass and (optionally) Euclidean
Alignment, plus the paper's per-trial PLV graph (from the 2-6 s feature cache,
z-score, tau) as dense conn / w. Training uses random crops of ``crop`` samples out of
the loaded window (cropped training, Schirrmeister et al., Hum. Brain Mapp. 2017,
doi:10.1002/hbm.23730); test logits are the mean over ``test_crops`` evenly spaced
crops. Session E is only ever passed to ``predict``.
"""
import json
import time

import numpy as np

DEFAULTS = {
    "data": {"tmin": 1.5, "tmax": 6.0, "band": [4.0, 40.0], "order": 4, "ea": "session",
             "crop": 1000, "test_crops": 3, "tau": 0.3, "decim": 1,
             "graph": "plv"},
    "train": {"epochs": 300, "batch_size": 32, "lr": 1e-3, "weight_decay": 1e-2,
              "label_smoothing": 0.1, "recon_weight": 0.0, "schedule": "cosine",
              "mixup": 0.0},
}


def merged(cfg):
    out = {}
    for k in ("data", "train"):
        out[k] = {**DEFAULTS[k], **cfg.get(k, {})}
    out["model"] = dict(cfg["model"])
    return out


def load_session(subject, session, cfg):
    import torch
    from sfegat import align, data, graph, preprocess
    from sfegat.dense import to_dense
    d = merged(cfg)["data"]
    X, y, _ = data.load_subject(subject, session, tmin=d["tmin"], tmax=d["tmax"])
    X = preprocess.bandpass(X, d["band"][0], d["band"][1], d["order"])
    if d["decim"] > 1:                        # band-limited to 40 Hz, so 250 -> 125 Hz is safe
        X = np.ascontiguousarray(X[..., ::d["decim"]])
    ea = d["ea"]
    if ea == "session":
        X = align.fit_apply(X)
    elif isinstance(ea, str) and ea.startswith("online:"):
        X = align.apply(X, align.online_fit(X, int(ea.split(":")[1])))
    elif ea in (None, "none", False):
        X = X / X.std()                       # one scalar per session, no labels used
    else:
        raise ValueError(ea)
    c = preprocess.load_features(subject, session, "paper")
    g = graph.zscore_threshold(c["plv"], tau=d["tau"], weighted=True)
    _, conn, w = to_dense(c["H"], g["edge_index"], g["edge_weight"])
    gm = d["graph"]
    if gm == "none":                          # ABLATION ONLY: no edges (self-loops remain)
        conn, w = torch.zeros_like(conn), torch.zeros_like(w)
    elif gm == "full":                        # ABLATION: complete graph, unit weights
        conn = ~torch.eye(22, dtype=torch.bool).expand_as(conn).clone()
        w = conn.float()
    elif gm == "permuted":                    # ABLATION (cf. paper R-GAT): each trial's PLV
        g_ = torch.Generator().manual_seed(1000 * subject + (0 if session == "T" else 1))
        for k in range(conn.shape[0]):        # graph with node labels shuffled: same density
            p = torch.randperm(22, generator=g_)      # and degrees, no spatial meaning
            conn[k], w[k] = conn[k][p][:, p], w[k][p][:, p]
    elif gm != "plv":
        raise ValueError(gm)
    return {"x": torch.as_tensor(X, dtype=torch.float32), "conn": conn, "w": w,
            "y": torch.as_tensor(y, dtype=torch.long)}


def subset(dd, idx):
    import torch
    idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
    return {k: v[idx] for k, v in dd.items()}


def few_shot_idx(y, k, seed):
    """v2 few-shot calibration: k trials per class drawn (seeded, without replacement) from y."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), min(k, int((y == c).sum())),
                                              replace=False) for c in np.unique(y)]))


def adabn(model, d, cfg, bs=128):
    """AdaBN (Li et al., Pattern Recognit. 2018, doi:10.1016/j.patcog.2018.03.005): re-estimate
    every BatchNorm's running statistics on the target data ``d`` WITHOUT labels (only d["x"],
    d["conn"], d["w"] are used), then return an adapted copy in eval mode. Same transductive,
    label-free assumption as per-session Euclidean Alignment."""
    import copy
    import torch
    m = copy.deepcopy(model)
    m.eval()
    bns = [b for b in m.modules() if isinstance(b, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return m
    for b in bns:
        b.reset_running_stats()
        b.momentum = None                           # cumulative average over all target batches
        b.train()
    c = merged(cfg)["data"]
    L, T_total = c["crop"], d["x"].shape[-1]
    dev = next(m.parameters()).device
    n = d["x"].shape[0]
    with torch.no_grad():
        for off in _crop_offsets(T_total, L, c["test_crops"]):
            for s in range(0, n, bs):
                m(d["x"][s:s + bs, :, off:off + L].to(dev), d["conn"][s:s + bs].to(dev),
                  d["w"][s:s + bs].to(dev))
    m.eval()
    return m


def make_model(cfg, T=None):
    from sfegat.plus_nets import build
    return build(merged(cfg)["model"], T or merged(cfg)["data"]["crop"])


def _crop_offsets(T_total, L, k):
    if k <= 1 or T_total == L:
        return [(T_total - L) // 2]
    return [int(round(o)) for o in np.linspace(0, T_total - L, k)]


def fit(model, train, cfg, seed, log_path=None, val=None):
    """Fixed epoch budget, last epoch kept. ``val`` (session T only) is logged, never
    used to stop or to select."""
    import torch
    import torch.nn.functional as F
    c = merged(cfg)
    t, L = c["train"], c["data"]["crop"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, t["epochs"])
             if t["schedule"] == "cosine" else None)
    gen = torch.Generator().manual_seed(seed)
    n, T_total = train["x"].shape[0], train["x"].shape[-1]
    lam = float(t["recon_weight"])
    mix = float(t["mixup"])
    dev = next(model.parameters()).device
    log = open(log_path, "w") if log_path else None
    for ep in range(1, t["epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot, correct = 0.0, 0
        for s in range(0, n, t["batch_size"]):
            i = perm[s:s + t["batch_size"]]
            if len(i) < 2:                       # BatchNorm needs > 1 sample
                continue
            off = int(torch.randint(0, T_total - L + 1, (1,), generator=gen))
            xb = train["x"][i, :, off:off + L].to(dev)
            cb, wb, yb = train["conn"][i].to(dev), train["w"][i].to(dev), train["y"][i].to(dev)
            opt.zero_grad(set_to_none=True)
            if mix > 0:
                # mixup (Zhang et al., ICLR 2018) on the signals; the two trials' PLV graphs
                # are merged by union (max weight) so every edge either trial had is kept.
                lam_m = float(torch.distributions.Beta(mix, mix).sample())
                j = torch.randperm(len(i), generator=gen).to(dev)
                xb = lam_m * xb + (1 - lam_m) * xb[j]
                cb, wb = cb | cb[j], torch.maximum(wb, wb[j])
                out, aux = model(xb, cb, wb, return_aux=True)
                loss = (lam_m * F.cross_entropy(out, yb, label_smoothing=t["label_smoothing"])
                        + (1 - lam_m) * F.cross_entropy(out, yb[j], label_smoothing=t["label_smoothing"]))
            else:
                out, aux = model(xb, cb, wb, return_aux=True)
                loss = F.cross_entropy(out, yb, label_smoothing=t["label_smoothing"])
            if lam > 0 and aux.get("recon") is not None:
                loss = loss + lam * aux["recon"]
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(i)
            correct += int((out.argmax(-1) == yb).sum())
        if sched:
            sched.step()
        if log and (ep % 10 == 0 or ep == 1 or ep == t["epochs"]):
            rec = {"epoch": ep, "train_loss": tot / n, "train_acc": correct / n}
            if val is not None:
                rec["val_acc"] = float((predict(model, val, cfg).argmax(1)
                                        == val["y"].numpy()).mean())
            log.write(json.dumps(rec) + "\n")
            log.flush()
    if log:
        log.close()
    return model


def predict(model, d, cfg, bs=128):
    """Per-trial logits [n, 4]: mean over evenly spaced test crops."""
    import torch
    c = merged(cfg)["data"]
    L, T_total = c["crop"], d["x"].shape[-1]
    model.eval()
    acc = 0
    offs = _crop_offsets(T_total, L, c["test_crops"])
    dev = next(model.parameters()).device
    with torch.no_grad():
        for off in offs:
            outs = [model(d["x"][s:s + bs, :, off:off + L].to(dev), d["conn"][s:s + bs].to(dev),
                          d["w"][s:s + bs].to(dev)).cpu()
                    for s in range(0, len(d["y"]), bs)]
            acc = acc + torch.cat(outs)
    return (acc / len(offs)).numpy()


def timed_fit(*a, **k):
    t0 = time.time()
    m = fit(*a, **k)
    return m, round(time.time() - t0, 1)
