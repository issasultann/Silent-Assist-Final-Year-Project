/*
 * SA.eeg.sfegatPlus (EEG) — SFE-GAT+ (OURS, not the paper's method) forward pass, float64,
 * eval mode: research/sfegat/plus_nets.py SFEGATPlus + research/sfegat/plus_train.py predict.
 *   load(data = SA.data.sfegatPlusWeights) -> model
 *     decodes the blob once; front-end tensors (temporal.*, spatial.*, node_norm.*) are
 *     checked here, 'body.*' tensors are handed (prefix stripped) to SA.eeg.sfegat.build,
 *     which checks them exactly as for P0 (root -> res.weight, readout 'flatten').
 *     THROWS on missing / extra / wrong-shape tensors.
 *   cropOffsets(man, Ttotal) -> [int]   manifest.input.testCropOffsets, else
 *     plus_train._crop_offsets: round-half-even(linspace(0, Ttotal - crop, testCrops)).
 *   forward(model, trial) -> result; trial = {X: Float64Array[C*Ttotal] (preprocessed offline:
 *     band-pass, decimation, Euclidean Alignment), C, T: Ttotal, edges: {src, dst, w, n}
 *     (the trial's PLV graph A0, exported)}.
 *     For each test crop: H = plusFrontend(X[:, off:off+crop], A0) -> SA.eeg.sfegat.forwardBody.
 *     logits = mean over crops (as predict()); probs = softmax(logits).
 *   result = {logits, probs, probsCal: null|.., pred, predIdx, conf, calibrated, graphs, edgeCounts,
 *             stages, crops: [{offset, logits, edgeCounts, graphs, H}], displayCrop, elapsedMs, timings}
 *     graphs/edgeCounts/stages are those of the DISPLAY crop (the middle test crop): every crop
 *     evolves its own graph, so the brain view shows one of them (documented, not averaged).
 */
(function (root) {
  'use strict';
  var SA = root.SA = root.SA || {};
  SA.eeg = SA.eeg || {};
  var M = SA.eeg.sfegatPlus = SA.eeg.sfegatPlus || {};

  function now() {
    var p = root.performance;
    return p && typeof p.now === 'function' ? p.now() : Date.now();
  }

  function frontShapes(fe, inDim, C) {
    var F1 = fe.f1, K = fe.kernel, S = fe.spatialMaps, ex = {};
    function bn(pre, f) { ['weight', 'bias', 'running_mean', 'running_var'].forEach(function (k) { ex[pre + '.' + k] = [f]; }); }
    ex['temporal.conv.weight'] = [F1, 1, 1, K]; bn('temporal.bn', F1);
    ex['spatial.W'] = [F1, S, C, C]; bn('spatial.bn', F1 * S);
    ex['node_norm.weight'] = [inDim]; ex['node_norm.bias'] = [inDim];
    return ex;
  }
  M.frontShapes = frontShapes;

  M.load = function (data) {
    data = data || SA.data && SA.data.sfegatPlusWeights;
    if (!data || !data.manifest) throw new Error('sfegatPlus.load: no SA.data.sfegatPlusWeights');
    if (data.__model) return data.__model;
    var man = data.manifest, fe = man.frontend, mm = man.model, C = mm.nNodes || 22;
    if (fe.f1 * fe.spatialMaps * fe.nSeg !== mm.inDim) throw new Error('sfegatPlus.load: f1*S*nSeg != model.inDim');
    var blob = SA.core.b64.decodeF32(data.b64);
    if (man.totalElements != null && blob.length !== man.totalElements) {
      throw new Error('sfegatPlus.load: blob has ' + blob.length + ' elements, manifest says ' + man.totalElements);
    }
    var all = SA.eeg.sfegat.sliceTensors(man, blob, 'sfegatPlus.load'), ex = frontShapes(fe, mm.inDim, C), t = {}, body = {};
    Object.keys(all).forEach(function (n) {
      if (n.indexOf('body.') === 0) { body[n.slice(5)] = all[n]; return; }
      if (!(n in ex)) throw new Error('sfegatPlus.load: unexpected tensor ' + n);
      if (!SA.eeg.sfegat.sameShape(all[n].shape, ex[n])) {
        throw new Error('sfegatPlus.load: ' + n + ' shape ' + JSON.stringify(all[n].shape) + ' != ' + JSON.stringify(ex[n]));
      }
      t[n] = all[n];
    });
    Object.keys(ex).forEach(function (n) { if (!(n in t)) throw new Error('sfegatPlus.load: missing tensor ' + n); });
    var bodyMan = { model: mm, mask: man.mask, classes: man.classes, calibration: man.calibration };
    var bodyModel = SA.eeg.sfegat.build(bodyMan, body);
    var eps = fe.bnEps == null ? 1e-5 : fe.bnEps;
    function bn(pre) {
      return { weight: t[pre + '.weight'], bias: t[pre + '.bias'], running_mean: t[pre + '.running_mean'],
               running_var: t[pre + '.running_var'], eps: eps };
    }
    var front = { f1: fe.f1, kernel: fe.kernel, spatialMaps: fe.spatialMaps, nSeg: fe.nSeg, logEps: fe.logEps,
                  lnEps: fe.lnEps, conv_w: t['temporal.conv.weight'], tbn: bn('temporal.bn'), sw: t['spatial.W'],
                  sbn: bn('spatial.bn'), ln_w: t['node_norm.weight'], ln_b: t['node_norm.bias'] };
    var model = { manifest: man, front: front, body: bodyModel,
                  nParams: bodyModel.nParams + Object.keys(t).reduce(function (a, n) { return /running_/.test(n) ? a : a + t[n].length; }, 0) };
    try { Object.defineProperty(data, '__model', { value: model, enumerable: false, configurable: true }); } catch (e) { /* frozen */ }
    return model;
  };

  function roundHalfEven(v) {
    var f = Math.floor(v), d = v - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  M.cropOffsets = function (man, Ttotal) {
    var inp = man.input || {}, L = inp.crop, k = inp.testCrops || 1;
    if (inp.testCropOffsets && Ttotal === inp.nSamples) return inp.testCropOffsets.slice();
    if (Ttotal < L) throw new Error('sfegatPlus: trial has ' + Ttotal + ' samples < crop ' + L);
    if (k <= 1 || Ttotal === L) return [Math.floor((Ttotal - L) / 2)];
    var out = [];
    for (var i = 0; i < k; i++) out.push(roundHalfEven((Ttotal - L) * i / (k - 1)));
    return out;
  };

  M.forward = function (model, trial) {
    var t0 = now(), man = model.manifest, C = trial.C || 22, Tt = trial.T || (trial.X.length / C);
    var L = man.input.crop, offs = M.cropOffsets(man, Tt), mask = SA.eeg.plusFrontend.maskFromEdges(trial.edges, C);
    var nC = man.model.nClasses, acc = new Float64Array(nC), crops = [], disp = Math.floor(offs.length / 2), dispR = null;
    var timings = { featuresMs: 0, graphMs: 0 };
    offs.forEach(function (off, ci) {
      var xc = new Float64Array(C * L);
      for (var c = 0; c < C; c++) xc.set(trial.X.subarray(c * Tt + off, c * Tt + off + L), c * L);
      var t1 = now(), st = {};
      var H = SA.eeg.plusFrontend.compute(model.front, xc, C, L, mask, st);
      timings.featuresMs += now() - t1;
      var tm = {}, r = SA.eeg.sfegat.forwardBody(model.body, H, trial.edges, C, tm, st);
      timings.graphMs += tm.graphMs || 0;
      for (var j = 0; j < nC; j++) acc[j] += r.logits[j];
      crops.push({ offset: off, logits: r.logits, edgeCounts: r.edgeCounts, graphs: r.graphs, H: H });
      if (ci === disp) dispR = r;
    });
    for (var j = 0; j < nC; j++) acc[j] /= offs.length;
    var ten = SA.eeg.tensor, probs = ten.softmax(acc);
    var T = man.calibration && typeof man.calibration.temperature === 'number' ? man.calibration.temperature : null;
    var probsCal = null;
    if (T) { var sc = new Float64Array(nC); for (j = 0; j < nC; j++) sc[j] = acc[j] / T; probsCal = ten.softmax(sc); }
    var idx = ten.argmax(acc), use = probsCal || probs;
    var elapsed = now() - t0;
    timings.totalMs = elapsed;
    return { logits: acc, probs: probs, probsCal: probsCal, predIdx: idx, pred: man.classes[idx], conf: use[idx],
             calibrated: !!probsCal, temperature: T, graphs: dispR.graphs, edgeCounts: dispR.edgeCounts,
             stages: dispR.stages, crops: crops, displayCrop: disp, elapsedMs: elapsed, timings: timings };
  };
})(typeof window !== 'undefined' ? window : globalThis);
