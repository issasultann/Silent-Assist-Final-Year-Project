/*
 * SA.eeg.plusFrontend (EEG) — SFE-GAT+ learned node features, float64, eval mode
 * (research/sfegat/plus_nets.py TemporalBank -> GraphSpatial -> LogPower, then
 * SFEGATPlus.node_norm). SFE-GAT+ is OURS, not the paper's method (docs/improving-results.md).
 * Input: ONE crop of a trial that was ALREADY band-passed, decimated and Euclidean-aligned
 * offline in Python (research/export/export_sfegat_plus.py) — none of that runs here.
 *   temporal(x, C, T, w [F1*K], K) -> Float64Array[F1*C*T]
 *       Conv2d(1, F1, (1, K), padding (0, K>>1), bias=False): cross-correlation,
 *       y[f,c,t] = sum_k w[f,k] * x[c, t + k - (K>>1)], zero padding outside [0, T).
 *   bn2d(y, Ch, M, W) -> y normalised per channel (layout [Ch, M]); BatchNorm2d eval mode.
 *   spatial(x, F1, S, C, T, W [F1*S*C*C], mask [C*C]) -> Float64Array[F1*S*C*T]
 *       y[f,s,i,t] = sum_j W[f,s,i,j] * mask[i,j] * x[f,j,t]; mask[i,j] = 1 iff edge j->i in
 *       the trial's PLV graph or i = j. Output channel index k = f*S + s.
 *   logPower(y, K, C, T, nSeg, eps) -> Float64Array[C * K*nSeg]
 *       L = floor(T / nSeg); p[k,n,s] = mean_{l<L} y[k,n,s*L+l]^2;
 *       h[n, k*nSeg + s] = log(p + eps)   (the permute(0,2,1,3).reshape of LogPower).
 *   layerNorm(h, N, D, w, b, eps) -> Float64Array[N*D]  (biased variance, as torch)
 *   maskFromEdges(edges, C) -> Uint8Array[C*C]   (row = target i, col = source j, + diagonal)
 *   compute(fe, X, C, T, mask, stages?) -> H Float64Array[C * inDim]
 *       fe = {f1, kernel, spatialMaps, nSeg, logEps, conv_w, tbn, sw, sbn, ln_w, ln_b, lnEps}
 */
(function (root) {
  'use strict';
  var SA = root.SA = root.SA || {};
  SA.eeg = SA.eeg || {};
  var P = SA.eeg.plusFrontend = SA.eeg.plusFrontend || {};

  P.temporal = function (x, C, T, w, K) {
    var F1 = w.length / K, pad = K >> 1, out = new Float64Array(F1 * C * T);
    for (var f = 0; f < F1; f++) {
      var wo = f * K;
      for (var c = 0; c < C; c++) {
        var xo = c * T, oo = (f * C + c) * T;
        for (var t = 0; t < T; t++) {
          var s = 0, k0 = pad - t > 0 ? pad - t : 0, k1 = T + pad - t < K ? T + pad - t : K;
          for (var k = k0; k < k1; k++) s += w[wo + k] * x[xo + t + k - pad];
          out[oo + t] = s;
        }
      }
    }
    return out;
  };

  P.bn2d = function (y, Ch, M, W) {
    var eps = W.eps == null ? 1e-5 : W.eps;
    for (var c = 0; c < Ch; c++) {
      var inv = 1 / Math.sqrt(W.running_var[c] + eps), mu = W.running_mean[c], g = W.weight[c], b = W.bias[c], o = c * M;
      for (var i = 0; i < M; i++) y[o + i] = (y[o + i] - mu) * inv * g + b;
    }
    return y;
  };

  P.maskFromEdges = function (edges, C) {
    var m = new Uint8Array(C * C);
    for (var i = 0; i < C; i++) m[i * C + i] = 1;
    for (var e = 0; e < edges.n; e++) m[edges.dst[e] * C + edges.src[e]] = 1;
    return m;
  };

  P.spatial = function (x, F1, S, C, T, W, mask) {
    var out = new Float64Array(F1 * S * C * T);
    for (var f = 0; f < F1; f++) {
      for (var s = 0; s < S; s++) {
        var wo = (f * S + s) * C * C, oo = (f * S + s) * C * T;
        for (var i = 0; i < C; i++) {
          var row = oo + i * T;
          for (var j = 0; j < C; j++) {
            if (!mask[i * C + j]) continue;
            var a = W[wo + i * C + j], xo = (f * C + j) * T;
            for (var t = 0; t < T; t++) out[row + t] += a * x[xo + t];
          }
        }
      }
    }
    return out;
  };

  P.logPower = function (y, K, C, T, nSeg, eps) {
    var L = Math.floor(T / nSeg), D = K * nSeg, h = new Float64Array(C * D);
    for (var k = 0; k < K; k++) {
      for (var n = 0; n < C; n++) {
        var o = (k * C + n) * T;
        for (var s = 0; s < nSeg; s++) {
          var acc = 0, b = o + s * L;
          for (var l = 0; l < L; l++) acc += y[b + l] * y[b + l];
          h[n * D + k * nSeg + s] = Math.log(acc / L + eps);
        }
      }
    }
    return h;
  };

  P.layerNorm = function (h, N, D, w, b, eps) {
    var out = new Float64Array(N * D);
    for (var n = 0; n < N; n++) {
      var o = n * D, mu = 0, v = 0, d;
      for (d = 0; d < D; d++) mu += h[o + d];
      mu /= D;
      for (d = 0; d < D; d++) v += (h[o + d] - mu) * (h[o + d] - mu);
      var inv = 1 / Math.sqrt(v / D + eps);
      for (d = 0; d < D; d++) out[o + d] = (h[o + d] - mu) * inv * w[d] + b[d];
    }
    return out;
  };

  P.compute = function (fe, X, C, T, mask, stages) {
    var F1 = fe.f1, S = fe.spatialMaps;
    var y = P.bn2d(P.temporal(X, C, T, fe.conv_w, fe.kernel), F1, C * T, fe.tbn);
    var z = P.bn2d(P.spatial(y, F1, S, C, T, fe.sw, mask), F1 * S, C * T, fe.sbn);
    var lp = P.logPower(z, F1 * S, C, T, fe.nSeg, fe.logEps == null ? 1e-6 : fe.logEps);
    var H = P.layerNorm(lp, C, F1 * S * fe.nSeg, fe.ln_w, fe.ln_b, fe.lnEps == null ? 1e-5 : fe.lnEps);
    if (stages) { stages.logPower = lp; stages.H = H; }
    return H;
  };
})(typeof window !== 'undefined' ? window : globalThis);
