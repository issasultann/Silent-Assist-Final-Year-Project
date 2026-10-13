"""Export SFE-GAT+ (OURS, not the paper's method) for the browser POC.

Writes (real export, from a TRAINED state_dict):
    POC/js/data/sfegat-plus-weights.js   SA.data.sfegatPlusWeights  (manifest + float32 b64 blob)
    POC/js/data/mi-replay-plus.js        SA.data.miReplayPlus       (A01 session-E trials,
                                         PREPROCESSED OFFLINE for this model + their PLV graph)

    .venv/Scripts/python.exe -m export.export_sfegat_plus \
        --state-dict runs/<stamp>-improve-sd-final/plus_A01_s0_fE.pt
        [--config configs/improve.yaml --variant plus] [--per-class 5]

The config is taken from the run's ``config.json`` next to the state_dict when it exists
(variant = file-name prefix, e.g. ``plus`` from ``plus_A01_s0_fE.pt``), else from
``--config``/``--variant``.

Parity fixtures (RANDOM weights, never written to POC/js/data):
    .venv/Scripts/python.exe -m export.export_sfegat_plus --fixtures
  -> research/.cache/parity/plus/{sfegat-plus-weights,mi-replay-plus}.<tag>.js and
     plus_<tag>.pt for tag 'init' (SFEGATPlus as built after torch.manual_seed(0)),
     'calib' (same seed, BatchNorm running stats from one train-mode pass with momentum 1 on
     32 session-E crops, so BN is exercised) and 'mixsign' (calib + signed random bn_z
     scale and eta = 0.98, fixture only, so the evolution masks really prune edges).
  ``run.plan`` is 'improve' (the 2026-12-05 improving-results track), not 'B'.

Browser-side preprocessing contract (manifest ``input``): the band-pass (zero-phase
Butterworth, sosfiltfilt), the decimation and the Euclidean Alignment (R^-1/2 fitted on all
288 unlabeled trials of the session, label-free; He & Wu 2020) are done HERE, offline, exactly
as ``sfegat.plus_train.load_session``. The JS port only runs the network on the stored
float32 trials. The PLV graph A0 is also exported (it comes from the paper feature cache:
raw 2-6 s broadband PLV, z-score, tau), as float32-rounded weights, exactly what the
trainer feeds the model.

Trial selection: the same A01E trial indices as POC/js/data/mi-replay.js where possible
(label-blind except for the per-class quota, never filtered by correctness); a trial is
replaced by the next one of its class in trial order only if it fails the margin guard
(min |z - tau| and, for every test crop and block, min |p_e - eta| >= 1e-6 in float64).
"""
import argparse
import copy
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
ROOT = os.path.dirname(RESEARCH)
if RESEARCH not in sys.path:
    sys.path.insert(0, RESEARCH)

from export import jsdata  # noqa: E402

DATA = os.path.join(ROOT, "POC", "js", "data")
OUT_W = os.path.join(DATA, "sfegat-plus-weights.js")
OUT_R = os.path.join(DATA, "mi-replay-plus.js")
P0_REPLAY = os.path.join(DATA, "mi-replay.js")
FIXTURE_DIR = os.path.join(RESEARCH, ".cache", "parity", "plus")
DEFAULT_CONFIG = os.path.join(RESEARCH, "configs", "improve.yaml")
CAP_W, CAP_R = 1_500_000, 2_000_000
MARGIN = 1e-6
CLASSES = ("left", "right", "feet", "tongue")
TOKENS = ("PREV", "NEXT", "SELECT", "BACK")
LICENCE_W = ("weights trained by us on BCI Competition IV-2a / BNCI Horizon 001-2014 "
             "(Brunner et al. 2008), %s")


def trained_on(state_dict):
    """Training data of a plus*_A<ss>_s<seed>_f<fold>.pt from scripts/improve_results.py."""
    m = SD_NAME.match(os.path.basename(state_dict or ""))
    if not m:
        return "training data unknown (state_dict name not recognised)"
    s, fold = int(m.group("subject")), m.group("fold")
    if fold == "E":
        return "A%02d session T (kind sd)" % s
    if "loso" in os.path.basename(os.path.dirname(os.path.abspath(state_dict))):
        return "the 8 subjects other than A%02d, sessions T+E (kind loso)" % s
    return "A%02d session T, CV fold %s" % (s, fold)
LICENCE_R = ("BCI Competition IV 2a / BNCI Horizon 001-2014, Brunner et al. 2008 — CC BY-NC-ND 4.0 "
             "(pending supervisor confirmation)")
SD_NAME = re.compile(r"^(?P<variant>.+)_A(?P<subject>\d\d)_s(?P<seed>\d+)_f(?P<fold>\w+)\.pt$")


# ----------------------------------------------------------------------------- config
def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def resolve_cfg(state_dict=None, config=DEFAULT_CONFIG, variant="plus"):
    """-> (cfg, info). Prefer the run's own config.json beside the state_dict."""
    src = config
    if state_dict:
        m = SD_NAME.match(os.path.basename(state_dict))
        if m:
            variant = m.group("variant")
        cj = os.path.join(os.path.dirname(os.path.abspath(state_dict)), "config.json")
        if os.path.isfile(cj):
            with open(cj) as f:
                full = json.load(f)["config"]
            src = cj
        else:
            full = None
    else:
        full = None
    if full is None:
        import yaml
        with open(config) as f:
            full = yaml.safe_load(f)
    if variant not in full["variants"]:
        raise SystemExit("variant %r not in %s" % (variant, src))
    cfg = deep_merge(full["base"], full["variants"][variant])
    if cfg["model"]["arch"] != "sfegat_plus":
        raise SystemExit("variant %r is %s, not sfegat_plus" % (variant, cfg["model"]["arch"]))
    return cfg, {"variant": variant, "configSource": os.path.relpath(src, ROOT).replace("\\", "/"),
                 "trainedOn": trained_on(state_dict) if state_dict else "nothing (random init, parity fixture)"}


def make_model(cfg, state_dict=None, seed=0):
    import torch
    from sfegat import plus_train as pt
    torch.manual_seed(seed)
    model = pt.make_model(cfg)
    if state_dict:
        model.load_state_dict(torch.load(state_dict, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


# ----------------------------------------------------------------------------- data
def load_E(subject, cfg):
    """Session E exactly as the trainer sees it + the raw z-scored PLV (for the margin)."""
    from sfegat import graph, plus_train as pt, preprocess
    from sfegat.plus_train import merged
    E = pt.load_session(subject, "E", cfg)
    c = preprocess.load_features(subject, "E", "paper")
    E["Z"] = graph.zscore_threshold(c["plv"], tau=merged(cfg)["data"]["tau"], weighted=True)["Z"]
    return E


def edges_of(conn, w):
    """Dense conn/w [22,22] (target i, source j) -> edge list in row-major (src, dst) order,
    the order SA.eeg.graph.build uses. w is the float32 value the model is fed."""
    conn, w = np.asarray(conn, dtype=bool), np.asarray(w, dtype=np.float32)
    src, dst = np.nonzero(conn.T)
    return {"src": src.astype(int).tolist(), "dst": dst.astype(int).tolist(),
            "w": [float(v) for v in w[dst, src]], "n": int(src.size)}


def crop_offsets(cfg, T_total):
    from sfegat.plus_train import _crop_offsets, merged
    d = merged(cfg)["data"]
    return _crop_offsets(T_total, d["crop"], d["test_crops"])


# ----------------------------------------------------------------------------- reference
def reference(model64, x32, conn, w, cfg):
    """Float64, stage-by-stage eval forward of ONE trial on every test crop (model64 must be
    ``model.double().eval()``). Mirrors DenseSFEGAT.forward and cross-checks it."""
    import torch
    import torch.nn.functional as F
    from sfegat.dense import _bn
    from sfegat.plus_train import merged
    d = merged(cfg)["data"]
    L = d["crop"]
    body = model64.body
    if body.st:
        raise NotImplementedError("straight_through variant is not exported")
    eta = body.blocks[0].eta
    X = torch.as_tensor(np.asarray(x32, dtype=np.float32).astype(np.float64))[None]
    c0 = torch.as_tensor(np.asarray(conn, dtype=bool))[None]
    w0 = torch.as_tensor(np.asarray(w, dtype=np.float32).astype(np.float64))[None]
    offs = crop_offsets(cfg, X.shape[-1])
    crops = []
    with torch.no_grad():
        for off in offs:
            xc = X[..., off:off + L]
            h = model64.node_features(xc, c0)
            x = body.stem(h, c0)
            cb, wb, keeps, pmins = c0, w0, [c0[0].numpy().copy()], []
            for blk in body.blocks:
                hh, keep, w_new, p, _ = blk(x, cb, wb, None)
                pe = p[cb]
                pmins.append(float((pe - eta).abs().min()) if pe.numel() else float("inf"))
                x = hh
                if body.evolve:
                    cb, wb = keep, w_new
                keeps.append(cb[0].numpy().copy())
            cc = _bn(body.cls_bn, F.relu(body.cls_gat(x, cb)))
            g = cc.mean(1) if body.readout == "mean" else cc.flatten(1)
            logits = body.lin(g)[0]
            full = model64(xc, c0, w0)[0]
            assert torch.allclose(full, logits, rtol=0, atol=1e-10), "stage-wise reference != model forward"
            crops.append({"offset": int(off), "logits": logits.numpy().copy(), "H": h[0].numpy().copy(),
                          "keeps": keeps, "pMin": pmins, "edgeCounts": [int(k.sum()) for k in keeps]})
    logits = np.mean([c["logits"] for c in crops], axis=0)
    e = np.exp(logits - logits.max())
    mid = len(crops) // 2
    return {"logits": logits, "probs": e / e.sum(), "pred": int(np.argmax(logits)), "crops": crops,
            "edgeCounts": crops[mid]["edgeCounts"], "pMin": min(min(c["pMin"]) for c in crops)}


def p0_indices():
    """A01E indices used by the existing P0 replay file (None if absent / unreadable)."""
    try:
        _, _, obj = jsdata.read_js(P0_REPLAY)
        return [int(r["index"]) for r in obj["records"]]
    except Exception:
        return None


def select(model64, E, cfg, per_class, preferred=None):
    """-> (taken indices, {index: reference}, excluded). Lazy: only candidates are evaluated."""
    tau = cfg["data"].get("tau", 0.3)
    y = E["y"].numpy()
    off = ~np.eye(22, dtype=bool)
    refs, excluded = {}, []

    def ok(i):
        if i not in refs:
            refs[i] = reference(model64, E["x"][i].numpy(), E["conn"][i].numpy(), E["w"][i].numpy(), cfg)
            zmin = float(np.min(np.abs(E["Z"][i][off] - tau)))
            refs[i]["zMin"] = zmin
            if not (zmin >= MARGIN and refs[i]["pMin"] >= MARGIN):
                excluded.append({"index": int(i), "reason": "margin: zMin=%.3g pMin=%.3g" % (zmin, refs[i]["pMin"])})
        r = refs[i]
        return r["zMin"] >= MARGIN and r["pMin"] >= MARGIN

    taken = {c: [] for c in range(4)}
    for i in (preferred or []):
        c = int(y[i])
        if len(taken[c]) < per_class and ok(i):
            taken[c].append(i)
    for i in range(len(y)):
        c = int(y[i])
        if len(taken[c]) < per_class and i not in taken[c] and ok(i):
            taken[c].append(i)
    if any(len(v) < per_class for v in taken.values()):
        raise AssertionError("not enough eligible trials: %r" % {c: len(v) for c, v in taken.items()})
    return sorted(i for v in taken.values() for i in v), refs, excluded


# ----------------------------------------------------------------------------- manifests
def tensors_of(model):
    out, arrs, off = [], [], 0
    for k, v in model.state_dict().items():
        if k.endswith("num_batches_tracked"):
            continue
        a = v.detach().cpu().numpy().astype(np.float32)
        out.append({"name": k, "shape": list(a.shape), "offset": off, "length": int(a.size)})
        arrs.append(a.ravel())
        off += a.size
    return out, np.concatenate(arrs)


def input_manifest(cfg, T_total):
    from sfegat.plus_train import merged
    d = merged(cfg)["data"]
    fs = 250.0 / d["decim"]
    return {"preprocessedOffline": True,
            "note": "band-pass, decimation and Euclidean Alignment were applied OFFLINE in Python "
                    "(research/sfegat/plus_train.load_session); the browser only runs the network",
            "fsRaw": 250, "fs": fs, "decim": d["decim"], "window": [d["tmin"], d["tmax"]],
            "band": list(d["band"]), "filterOrder": d["order"], "filter": "scipy butter(bandpass, sos) + sosfiltfilt",
            "ea": d["ea"], "nSamples": int(T_total), "crop": d["crop"], "testCrops": d["test_crops"],
            "testCropOffsets": crop_offsets(cfg, T_total), "units": "EA-whitened (dimensionless)"}


def weights_manifest(model, cfg, run, source, info, deployment, T_total):
    from sfegat.plus_nets import n_params
    from sfegat.plus_train import merged
    from sfegat import data as sdata
    m = merged(cfg)["model"]
    b = dict(m.get("body") or {})
    tensors, flat = tensors_of(model)
    body = model.body
    man = {
        "format": "sfegat-plus-weights/1", "run": run, "source": source, "licence": LICENCE_W % info["trainedOn"],
        "trainedOn": info["trainedOn"],
        "method": "SFE-GAT+ (ours; NOT the paper's method): learned graph-filtered band power -> SFE-GAT body",
        "variant": info["variant"], "configSource": info["configSource"],
        "classes": list(CLASSES), "classesSource": list(sdata.CLASSES), "tokens": list(TOKENS),
        "channels": list(sdata.CHANNELS), "nChannels": 22, "input": input_manifest(cfg, T_total),
        "graph": {"source": "exported per trial (paper feature cache: raw 2-6 s broadband PLV, z-score incl. diag, "
                            "z > tau, weighted, float32)", "tau": merged(cfg)["data"]["tau"], "cmp": ">"},
        "mask": {"eta": float(body.blocks[0].eta), "cmp": ">"},
        "frontend": {"f1": m["f1"], "kernel": m["kernel"], "spatialMaps": m["spatial_maps"], "nSeg": m["n_seg"],
                     "logEps": float(model.power.eps), "bnEps": 1e-5, "lnEps": float(model.node_norm.eps),
                     "featDropout": m.get("feat_dropout", 0.25)},
        "model": {"inDim": int(model.in_dim), "hidden": int(b.get("hidden", 32)), "heads": int(b.get("heads", 4)),
                  "nBlocks": len(body.blocks), "bottleneck": 32, "nClasses": 4, "nNodes": 22,
                  "residual": bool(body.blocks[0].residual), "gcnEdgeWeight": bool(body.blocks[0].gcn_edge_weight),
                  "evolve": bool(body.evolve), "root": body.stem.res is not None, "readout": body.readout,
                  "gat": {"negativeSlope": 0.2, "addSelfLoops": True, "shareWeights": False, "concat": True},
                  "gcn": {"addSelfLoops": True, "normalize": True}, "bnEps": 1e-5, "nParams": int(n_params(model))},
        "calibration": {"temperature": None, "fitOn": "none (SFE-GAT+ is not temperature-calibrated)"},
        "deployment": deployment, "dtype": "float32-le", "totalElements": int(flat.size), "tensors": tensors,
    }
    return {"manifest": man, "b64": jsdata.B64(flat)}


def trial_sha(x32):
    return hashlib.sha256(np.ascontiguousarray(x32, dtype="<f4").tobytes()).hexdigest()


def replay_obj(E, taken, refs, excluded, cfg, run, deployment, rule, subject):
    from sfegat import data as sdata
    y = E["y"].numpy()
    recs = []
    for i in taken:
        x32 = E["x"][i].numpy().astype(np.float32)
        r = refs[i]
        recs.append({"id": "A%02dE-t%03d" % (subject, i), "index": int(i), "trueCls": CLASSES[int(y[i])],
                     "nSamples": int(x32.shape[-1]), "sha256": trial_sha(x32),
                     "graph": edges_of(E["conn"][i].numpy(), E["w"][i].numpy()),
                     "expected": {"logits": r["logits"].tolist(), "probs": r["probs"].tolist(), "probsCal": None,
                                  "pred": CLASSES[r["pred"]], "edgeCounts": r["edgeCounts"],
                                  "cropLogits": [c["logits"].tolist() for c in r["crops"]]},
                     "b64": jsdata.B64(x32)})
    ex = next((r for r in recs if r["trueCls"] == "feet" and r["expected"]["pred"] == "feet"), None) \
        or next((r for r in recs if r["trueCls"] == r["expected"]["pred"]), None) or recs[0]
    man = {"format": "mi-replay-plus/1", "run": run, "dataset": "BCI Competition IV-2a (BNCI 001-2014)",
           "subject": "A%02d" % subject, "session": "E", "decoder": "sfegat_plus",
           "input": input_manifest(cfg, int(E["x"].shape[-1])), "channels": list(sdata.CHANNELS),
           "classes": list(CLASSES),
           "preprocessing": "OFFLINE in Python: Butterworth band-pass %s Hz (order %d, zero-phase), decimation x%d, "
                            "Euclidean Alignment (%s, label-free). Stored trials are model input, not raw uV."
                            % (cfg["data"]["band"], cfg["data"]["order"], cfg["data"]["decim"], cfg["data"]["ea"]),
           "selection": {"rule": rule, "excluded": excluded, "nFailedMargin": len(excluded)},
           "deployment": deployment, "exemplarId": ex["id"],
           "exemplarRule": "first correctly decoded feet (SELECT) trial; picked for the viva script and disclosed",
           "licence": LICENCE_R}
    return {"manifest": man, "records": recs}


# ----------------------------------------------------------------------------- export
def run_export(model, cfg, info, run, source, out_w, out_r, per_class=5, subject=1, sd_json=None,
               E=None, preferred="p0"):
    import torch
    from sfegat import plus_train as pt
    torch.set_num_threads(1)
    E = E if E is not None else load_E(subject, cfg)
    model.eval()
    logits32 = pt.predict(model, E, cfg)                         # the trainer's own float32 path
    y = E["y"].numpy()
    acc = float((logits32.argmax(1) == y).mean())
    trainer_acc = None
    if sd_json and os.path.isfile(sd_json):
        with open(sd_json) as f:
            trainer_acc = json.load(f).get("accuracy")
    model64 = copy.deepcopy(model).double().eval()
    pref = p0_indices() if (preferred == "p0" and subject == 1) else preferred if isinstance(preferred, list) else None
    taken, refs, excluded = select(model64, E, cfg, per_class, pref)
    preds64 = np.array([refs[i]["pred"] for i in taken])
    dis = int((preds64 != logits32[taken].argmax(1)).sum())
    deployment = {"subject": "A%02d" % subject, "session": "E", "n": int(len(y)),
                  "sessionEAccuracy": acc, "trainerReportedAccuracy": trainer_acc,
                  "nSubset": len(taken), "subsetAccuracy": float((preds64 == y[taken]).mean()),
                  "f32VsF64PredDisagreements": dis,
                  "accuracyNote": "float32 plus_train.predict on all session-E trials (3-crop mean); subset = float64 "
                                  "reference on the exported float32 trials"}
    rule = ("same A01E indices as mi-replay.js where they pass the margin guard, else the next trial of the class "
            "in trial order (first %d per class); never filtered by correctness" % per_class) if pref else \
        ("first %d per class in trial order passing the margin guard; never filtered by correctness" % per_class)
    T_total = int(E["x"].shape[-1])
    W = weights_manifest(model, cfg, run, source, info, deployment, T_total)
    R = replay_obj(E, taken, refs, excluded, cfg, run, deployment, rule, subject)
    iw = jsdata.write_js(out_w, "sfegatPlusWeights", W, "export_sfegat_plus.py", run, "SFE-GAT+ state_dict (%s)" % source,
                         LICENCE_W % info["trainedOn"])
    ir = jsdata.write_js(out_r, "miReplayPlus", R, "export_sfegat_plus.py", run,
                         "BCI Competition IV-2a A%02d session E (%d trials, preprocessed offline)" % (subject, len(taken)),
                         LICENCE_R)
    if iw["bytes"] > CAP_W or ir["bytes"] > CAP_R:
        raise AssertionError("size cap: weights %d (cap %d), replay %d (cap %d)" % (iw["bytes"], CAP_W, ir["bytes"], CAP_R))
    return {"weights": iw, "replay": ir, "taken": taken, "excluded": excluded, "deployment": deployment,
            "edgeCounts": {i: refs[i]["edgeCounts"] for i in taken}}


def _inside(path, d):
    return os.path.normcase(os.path.abspath(path)).startswith(os.path.normcase(os.path.abspath(d)) + os.sep)


def make_fixtures(out_dir=FIXTURE_DIR, tags=("init", "calib", "mixsign"), per_class=2, config=DEFAULT_CONFIG, variant="plus"):
    """Random-weight parity fixtures (never under POC/)."""
    import torch
    if _inside(out_dir, os.path.join(ROOT, "POC")):
        raise SystemExit("fixtures (random weights) must not be written under POC/")
    torch.set_num_threads(1)
    os.makedirs(out_dir, exist_ok=True)
    cfg, info = resolve_cfg(None, config, variant)
    E = load_E(1, cfg)
    out = {}
    for tag in tags:
        model = make_model(cfg, None, seed=0)
        if tag in ("calib", "mixsign"):
            calibrate_bn(model, E, cfg)
        if tag == "mixsign":
            mix_sign_bnz(model)
        run = {"id": "parity-random-%s-seed0" % tag, "plan": "improve", "preliminary": True, "seed": 0, "stub": True}
        src = "RANDOM-INIT SFEGATPlus (torch.manual_seed(0)%s) — parity fixture, NOT a trained model" % (
            {"calib": "; BN running stats from one train-mode pass",
             "mixsign": "; BN stats from one train-mode pass, signed random bn_z scale, eta 0.98"}.get(tag, ""))
        torch.save(model.state_dict(), os.path.join(out_dir, "plus_%s.pt" % tag))
        out[tag] = run_export(model, cfg, info, run, src, os.path.join(out_dir, "sfegat-plus-weights.%s.js" % tag),
                              os.path.join(out_dir, "mi-replay-plus.%s.js" % tag), per_class=per_class, E=E)
    with open(os.path.join(out_dir, "fixtures.json"), "w") as f:
        json.dump({"config": cfg, "info": info, "tags": list(tags),
                   "taken": {t: out[t]["taken"] for t in tags},
                   "edgeCounts": {t: {str(k): v for k, v in out[t]["edgeCounts"].items()} for t in tags}}, f, indent=1)
    return out


def calibrate_bn(model, E, cfg):
    """BN running stats := batch stats of one train-mode pass (momentum 1) on the first 32
    session-E crops. Weights unchanged; only makes BN non-trivial for the parity test."""
    import torch
    from sfegat.plus_train import merged
    L = merged(cfg)["data"]["crop"]
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.momentum = 1.0
    torch.manual_seed(1)
    model.train()
    with torch.no_grad():
        model(E["x"][:32, :, :L], E["conn"][:32], E["w"][:32])
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.momentum = 0.1
    model.eval()


def mix_sign_bnz(model, eta=0.98):
    """Fixture only: signed random bn_z scale (bias 0) and eta = 0.98 in every block, so the
    eval masks (p > eta) really prune edges. With untrained weights the node codes of one
    trial are nearly parallel (p_e in ~[0.7, 1.0]), so eta = 0.5 never prunes; eta is read by
    the JS from manifest.mask.eta, so both sides use the same threshold."""
    import torch
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for blk in model.body.blocks:
            n = blk.bn_z.weight.numel()
            blk.bn_z.weight.copy_(2 * torch.rand(n, generator=g) - 1)
            blk.bn_z.bias.zero_()
            blk.eta = eta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dict", help="trained plus*_A01_s<seed>_fE.pt (research/runs/*-improve-sd-*/)")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--variant", default="plus")
    ap.add_argument("--per-class", type=int, default=5)
    ap.add_argument("--out-weights", default=OUT_W)
    ap.add_argument("--out-replay", default=OUT_R)
    ap.add_argument("--fixtures", action="store_true", help="random-weight parity fixtures -> research/.cache/parity/plus/")
    a = ap.parse_args(argv)
    if a.fixtures:
        res = make_fixtures(config=a.config, variant=a.variant)
        print(json.dumps({t: {"taken": r["taken"], "excluded": len(r["excluded"]), "deployment": r["deployment"],
                              "bytes": [r["weights"]["bytes"], r["replay"]["bytes"]]} for t, r in res.items()}, indent=1))
        return
    if not a.state_dict:
        raise SystemExit("--state-dict is required (random weights are only allowed with --fixtures)")
    sd = os.path.abspath(a.state_dict)
    m = SD_NAME.match(os.path.basename(sd))
    subject = int(m.group("subject")) if m else 1
    seed = int(m.group("seed")) if m else 0
    cfg, info = resolve_cfg(sd, a.config, a.variant)
    model = make_model(cfg, sd)
    run_dir = os.path.basename(os.path.dirname(sd))
    run = {"id": run_dir + "/" + os.path.basename(sd), "plan": "improve", "preliminary": True, "seed": seed, "stub": False}
    source = os.path.relpath(sd, ROOT).replace("\\", "/")
    res = run_export(model, cfg, info, run, source, a.out_weights, a.out_replay, a.per_class, subject,
                     sd_json=sd[:-3] + ".json")
    print(json.dumps({k: v for k, v in res.items() if k != "edgeCounts"}, indent=1, default=str))


if __name__ == "__main__":
    main()
