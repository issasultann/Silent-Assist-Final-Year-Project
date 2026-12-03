"""SFE-GAT+ (ours): JS (POC/js/eeg under Node) vs PyTorch float64, on RANDOM weight sets.

Fixtures (never in POC/js/data): research/.cache/parity/plus/, written by
    .venv/Scripts/python.exe -m export.export_sfegat_plus --fixtures
(generated here on first use if absent; needs the BCI IV-2a A01 files). Tags: 'init'
(SFEGATPlus after torch.manual_seed(0)), 'calib' (BN stats from one train-mode pass),
'mixsign' (calib + signed bn_z scale, eta 0.98, so the evolution masks prune).

Python side: the state_dict ``plus_<tag>.pt`` -> ``model.double().eval()`` on the exported
float32 trial and float32 edge weights, every test crop (export_sfegat_plus.reference, which
asserts it equals the module's own forward). Tolerances: node features H rel <= 1e-9; edge
lists per block and crop identical (same order); per-crop and 3-crop-mean logits abs <= 1e-4
(the P0 gate); predicted class identical.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RESEARCH)
torch = pytest.importorskip("torch")

from export import export_sfegat_plus as XP, jsdata  # noqa: E402

FIX = XP.FIXTURE_DIR
RUNNER = os.path.join(RESEARCH, "export", "node_runner.js")
NODE = shutil.which("node")
TAGS = ("init", "calib", "mixsign")
LOGIT_GATE, H_REL = 1e-4, 1e-9

pytestmark = pytest.mark.skipif(NODE is None, reason="node not on PATH")


def _have():
    return all(os.path.isfile(os.path.join(FIX, f)) for t in TAGS for f in
               ("plus_%s.pt" % t, "sfegat-plus-weights.%s.js" % t, "mi-replay-plus.%s.js" % t))


@pytest.fixture(scope="module")
def fixtures():
    if not _have():
        try:
            XP.make_fixtures()
        except Exception as e:  # data missing
            pytest.skip("cannot build SFE-GAT+ parity fixtures: %s" % e)
    with open(os.path.join(FIX, "fixtures.json")) as f:
        return json.load(f)


def _js(tag):
    inp, out = os.path.join(FIX, "runner_in.%s.json" % tag), os.path.join(FIX, "runner_out.%s.json" % tag)
    with open(inp, "w") as f:
        json.dump({"weights": os.path.join(FIX, "sfegat-plus-weights.%s.js" % tag),
                   "replay": os.path.join(FIX, "mi-replay-plus.%s.js" % tag), "records": None, "stages": True}, f)
    p = subprocess.run([NODE, RUNNER, "sfegat_plus", inp, out], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    with open(out) as f:
        return json.load(f)


def _python(tag, cfg):
    _, _, W = jsdata.read_js(os.path.join(FIX, "sfegat-plus-weights.%s.js" % tag))
    _, _, R = jsdata.read_js(os.path.join(FIX, "mi-replay-plus.%s.js" % tag))
    model = XP.make_model(cfg, os.path.join(FIX, "plus_%s.pt" % tag))
    for blk in model.body.blocks:                 # eta is not in the state_dict (mixsign fixture)
        blk.eta = W["manifest"]["mask"]["eta"]
    from sfegat.plus_nets import n_params
    npar = n_params(model)
    m64 = model.double().eval()
    out = []
    for rec in R["records"]:
        x = jsdata.decode_f32(rec["b64"]).reshape(22, rec["nSamples"])
        g = rec["graph"]
        conn = np.zeros((22, 22), bool)
        w = np.zeros((22, 22), np.float32)
        conn[g["dst"], g["src"]] = True
        w[g["dst"], g["src"]] = g["w"]
        out.append((rec, XP.reference(m64, x, conn, w, cfg)))
    return W, out, npar


@pytest.mark.parametrize("tag", TAGS)
def test_plus_js_matches_pytorch(fixtures, tag):
    cfg = fixtures["config"]
    js = _js(tag)
    W, py, npar = _python(tag, cfg)
    assert js["ok"], js.get("error")
    assert js["weights"]["nParams"] == npar == W["manifest"]["model"]["nParams"]
    assert len(js["records"]) == len(py) >= 4
    worst = {"H": 0.0, "cropLogits": 0.0, "logits": 0.0}
    for r, (rec, ref) in zip(js["records"], py):
        assert r["id"] == rec["id"] and r["shaOk"], r["id"]
        assert [c["offset"] for c in r["crops"]] == [c["offset"] for c in ref["crops"]]
        for cj, cp in zip(r["crops"], ref["crops"]):
            e = float(np.max(np.abs(np.asarray(cj["H"]) - cp["H"].ravel())) / np.max(np.abs(cp["H"])))
            worst["H"] = max(worst["H"], e)
            assert e <= H_REL, "%s crop %d H rel %.3g" % (r["id"], cj["offset"], e)
            for b, (gj, keep) in enumerate(zip(cj["graphs"], cp["keeps"])):
                src, dst = np.nonzero(keep.T)
                assert gj["src"] == src.tolist() and gj["dst"] == dst.tolist(), \
                    "%s crop %d block %d edge set differs" % (r["id"], cj["offset"], b)
            assert cj["edgeCounts"] == cp["edgeCounts"]
            d = float(np.max(np.abs(np.asarray(cj["logits"]) - cp["logits"])))
            worst["cropLogits"] = max(worst["cropLogits"], d)
            assert d <= LOGIT_GATE
        d = float(np.max(np.abs(np.asarray(r["logits"]) - ref["logits"])))
        worst["logits"] = max(worst["logits"], d)
        assert d <= LOGIT_GATE, "%s mean logits abs err %.3g" % (r["id"], d)
        assert int(np.argmax(r["logits"])) == ref["pred"]
        assert r["edgeCounts"] == ref["edgeCounts"]          # display crop = middle crop
        # the 'expected' block written into the data file agrees with the JS forward too
        assert np.max(np.abs(np.asarray(r["probs"]) - np.asarray(rec["expected"]["probs"]))) <= 1e-6
    print("%s worst: %s" % (tag, json.dumps(worst)))


def test_mixsign_fixture_prunes(fixtures):
    counts = [v for v in fixtures["edgeCounts"]["mixsign"].values()]
    assert any(c[0] > c[-1] for c in counts), "no evolution pruning exercised"


def test_fixtures_not_in_poc():
    data = os.path.join(os.path.dirname(RESEARCH), "POC", "js", "data")
    for f in ("sfegat-plus-weights.js", "mi-replay-plus.js"):
        p = os.path.join(data, f)
        if os.path.isfile(p):
            _, _, obj = jsdata.read_js(p)
            assert obj["manifest"]["run"]["stub"] is False, "random-weight fixture leaked into POC/js/data"
