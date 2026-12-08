/* SilentAssist - SA.brain.oscilloscope: HiDPI canvas EEG/ErrP scope. Owner: VIZ.
 * Reads waveforms ONLY from SA.data.miReplay / SA.data.errpReplay (via SA.core.b64) and live SA.bus events
 * (eeg:decoded, errp:observed, app:ready). No domain-module access. rAF is used only for the short MI playhead sweep.
 *   mount(hostEl, mode)  mode: 'auto' (ErrP after an observation, else MI) | 'errp'. */
(function (root) {
  'use strict';
  var SA = root.SA = root.SA || {};
  SA.brain = SA.brain || {};

  var FS_E = 512, T0_E = 512, I0 = 410, I1 = 922, WIN0 = 614, WIN1 = 870;       // ErrP: event at sample 512, plot -200..+800 ms
  var CH_E = { FCz: 46, Cz: 47 };
  var MI_CH = [['C3', 7], ['Cz', 9], ['C4', 11]];
  var CLS = [['left', 'PREV'], ['right', 'NEXT'], ['feet', 'SELECT'], ['tongue', 'BACK']];
  var COL = { FCz: '#FFC94D', Cz: '#6CD4FF', grid: 'rgba(255,255,255,0.08)', text: '#B5C0CE', bad: '#FF8A8A', ok: '#5CE085' };
  var FONT = '600 11px "Segoe UI Variable Text","Segoe UI",system-ui,sans-serif';
  var views = [], state = { mi: null, errp: null }, cache = {}, inited = false;

  function reduced() { try { return SA.store.get('prefs.reducedMotion') === true; } catch (e) { return false; } }
  function now() { return (root.performance && root.performance.now) ? root.performance.now() : 0; }

  function f32(str) { return SA.core.b64.decodeF32(str); }
  function errpEpoch(id) {
    var R = SA.data && SA.data.errpReplay;
    if (!R) return null;
    var key = 'e:' + id;
    if (cache[key] !== undefined) return cache[key];
    var ep = null, i;
    for (i = 0; i < R.epochs.length; i++) if (R.epochs[i].id === id) ep = R.epochs[i];
    if (!ep) { cache[key] = null; return null; }
    var raw = f32([].concat(ep.dataB64).join('')), C = R.manifest.nChannels, T = R.manifest.nSamples, out = {}, t, c, car, nm;
    for (nm in CH_E) out[nm] = new Float64Array(I1 - I0);
    for (t = I0; t < I1; t++) {                                  // CAR over all channels, then smooth + baseline (410..512)
      car = 0; for (c = 0; c < C; c++) car += raw[c * T + t]; car /= C;
      for (nm in CH_E) out[nm][t - I0] = raw[CH_E[nm] * T + t] - car;
    }
    for (nm in CH_E) {
      var a = out[nm], b = 0, k, sm = new Float64Array(a.length);
      for (k = 0; k < 102; k++) b += a[k]; b /= 102;
      for (k = 0; k < a.length; k++) { var s = 0, n = 0, j; for (j = Math.max(0, k - 3); j <= Math.min(a.length - 1, k + 3); j++) { s += a[j]; n++; } sm[k] = s / n - b; }
      out[nm] = sm;
    }
    cache[key] = { ch: out, label: ep.label, id: ep.id };
    return cache[key];
  }
  function miTrial(id) {
    var R = SA.data && SA.data.miReplay;
    if (!R || !id) return null;
    var key = 'm:' + id;
    if (cache[key] !== undefined) return cache[key];
    var rec = null, i;
    for (i = 0; i < R.records.length; i++) if (R.records[i].id === id) rec = R.records[i];
    if (!rec) { cache[key] = null; return null; }
    var raw = f32(rec.b64), T = R.manifest.nSamples, out = MI_CH.map(function (c) { return raw.subarray(c[1] * T, (c[1] + 1) * T); });
    cache[key] = out; return out;
  }
  function simulated(cls, T) {                                   // physiologically-shaped mu/beta rhythm with contralateral ERD
    var out = [0, 1, 2].map(function () { return new Float64Array(T); }), c, t, erd, ph;
    for (c = 0; c < 3; c++) {
      erd = (cls === 'left' && c === 2) || (cls === 'right' && c === 0) || (cls === 'feet' && c === 1) ? 0.35 : 1;
      for (t = 0; t < T; t++) {
        ph = t / 250;
        out[c][t] = erd * (9 * Math.sin(2 * Math.PI * (10 + c * 0.4) * ph + c) + 4 * Math.sin(2 * Math.PI * 21 * ph + 2 * c)) * (0.8 + 0.2 * Math.sin(ph * 1.7));
      }
    }
    return out;
  }

  function fit(v) {
    var cv = v.canvas, dpr = Math.min(3, root.devicePixelRatio || 1), w = cv.clientWidth || 300, h = cv.clientHeight || 150;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    var g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    return { g: g, w: w, h: h };
  }
  function line(g, arr, i0, i1, x0, x1, y0, amp, scale, color, wid) {
    g.beginPath(); g.strokeStyle = color; g.lineWidth = wid || 1.6; g.lineJoin = 'round';
    var n = i1 - i0, step = Math.max(1, Math.floor(n / Math.max(1, (x1 - x0) * 1.5)));
    for (var i = 0; i < n; i += step) { var x = x0 + (x1 - x0) * i / (n - 1), y = y0 - arr[i0 + i] * scale; if (i === 0) g.moveTo(x, y); else g.lineTo(x, y); }
    g.stroke();
  }
  function label(g, txt, x, y, color, align) { g.font = FONT; g.fillStyle = color || COL.text; g.textAlign = align || 'left'; g.fillText(txt, x, y); }

  function drawErrp(v, ep, meta) {
    var f = fit(v), g = f.g, W = f.w, H = f.h, padL = 40, padR = 12, top = 22, bot = 18, gaugeH = 26, ph = H - top - bot - gaugeH;
    var T = I1 - I0, mid = top + ph / 2, mn = 0, mx = 0, nm, k, tx = function (i) { return padL + (W - padL - padR) * i / (T - 1); };
    for (nm in ep.ch) for (k = 0; k < T; k++) { mn = Math.min(mn, ep.ch[nm][k]); mx = Math.max(mx, ep.ch[nm][k]); }
    var amp = Math.max(4, Math.abs(mn), Math.abs(mx)) * 1.15, sc = (ph / 2) / amp;
    g.fillStyle = 'rgba(255,201,77,0.10)'; g.fillRect(tx(WIN0 - I0), top, tx(WIN1 - I0) - tx(WIN0 - I0), ph);
    g.strokeStyle = COL.grid; g.lineWidth = 1; g.beginPath();
    [-1, 0, 1].forEach(function (m) { var y = mid + m * ph / 2 * 0.8; g.moveTo(padL, y); g.lineTo(W - padR, y); }); g.stroke();
    g.strokeStyle = 'rgba(255,255,255,0.35)'; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(tx(T0_E - I0), top); g.lineTo(tx(T0_E - I0), top + ph); g.stroke(); g.setLineDash([]);
    for (nm in ep.ch) line(g, ep.ch[nm], 0, T, padL, W - padR, mid, 0, sc, COL[nm], nm === 'FCz' ? 2.2 : 1.4);
    var tr = 0, ti = WIN0 - I0, a = ep.ch.FCz;                   // FCz trough inside the decision window
    for (k = WIN0 - I0; k < WIN1 - I0; k++) if (a[k] < tr) { tr = a[k]; ti = k; }
    g.fillStyle = COL.FCz; g.beginPath(); g.arc(tx(ti), mid - tr * sc, 3.6, 0, 6.2832); g.fill();
    label(g, (tr < 0 ? '\u2212' : '') + Math.abs(tr).toFixed(1) + ' \u00B5V', tx(ti) + 8, Math.min(top + ph - 4, mid - tr * sc + 14), COL.FCz);
    label(g, 'action', tx(T0_E - I0) + 4, top + 11, COL.text);
    label(g, '+200 ms', tx(WIN0 - I0), H - bot - gaugeH + 14, COL.text);
    label(g, '+700 ms', tx(WIN1 - I0), H - bot - gaugeH + 14, COL.text, 'right');
    label(g, 'FCz', 6, top + 12, COL.FCz); label(g, 'Cz', 6, top + 26, COL.Cz);
    label(g, (ep.label === 'error' ? 'Error' : 'Correct') + ' epoch \u00B7 ' + ep.id, W - padR, 13, COL.text, 'right');
    if (meta && meta.q != null) {                                // posterior gauge q vs threshold t*
      var gx = padL, gw = W - padL - padR, gy = H - gaugeH + 4, q = Math.max(0, Math.min(1, meta.q)), ts = Math.max(0, Math.min(1, meta.tStar));
      g.fillStyle = 'rgba(255,255,255,0.10)'; g.fillRect(gx, gy + 6, gw, 7);
      g.fillStyle = q > ts ? COL.bad : COL.ok; g.fillRect(gx, gy + 6, gw * q, 7);
      g.fillStyle = '#FFFFFF'; g.fillRect(gx + gw * ts - 1, gy + 1, 2, 17);
      label(g, 'q ' + q.toFixed(2), gx, gy + 28 > H ? H - 2 : gy + 26, COL.text);
      label(g, 't* ' + ts.toFixed(4) + (q > ts ? '  \u2192 rollback' : '  \u2192 keep'), gx + gw, H - 3, q > ts ? COL.bad : COL.ok, 'right');
    }
  }

  function drawMi(v) {
    var f = fit(v), g = f.g, W = f.w, H = f.h, m = state.mi || { cls: null, probs: null, trialId: null }, T = 1000;
    var real = miTrial(m.trialId), data = real || simulated(m.cls, T), barW = Math.min(150, W * 0.36), plotR = W - barW - 14, rowH = (H - 26) / 3;
    var prog = reduced() || !m.t0 ? 1 : Math.min(1, (now() - m.t0) / 1400), hi = Math.floor((T - 1) * prog) + 1;
    for (var c = 0; c < 3; c++) {
      var y0 = 18 + rowH * c + rowH / 2, mx = 1; for (var k = 0; k < T; k += 4) mx = Math.max(mx, Math.abs(data[c][k]));
      g.strokeStyle = COL.grid; g.beginPath(); g.moveTo(34, y0); g.lineTo(plotR, y0); g.stroke();
      line(g, data[c], 0, hi, 34, 34 + (plotR - 34) * hi / T, y0, 0, (rowH * 0.42) / mx, COL.Cz, 1.3);
      label(g, MI_CH[c][0], 4, y0 + 4, COL.text);
    }
    label(g, real ? 'BCI IV-2a replay \u00B7 ' + m.trialId : 'Simulated waveform', 34, 12, real ? COL.ok : COL.text);
    var probs = m.probs || CLS.map(function (c, i) { return m.cls ? (c[0] === m.cls ? 0.9 : 0.033) : 0.25; }), best = 0, i;
    for (i = 1; i < 4; i++) if (probs[i] > probs[best]) best = i;
    for (i = 0; i < 4; i++) {
      var by = 20 + i * ((H - 30) / 4), bx = W - barW;
      g.fillStyle = 'rgba(255,255,255,0.10)'; g.fillRect(bx + 52, by, barW - 52, 10);
      g.fillStyle = i === best && m.cls ? COL.FCz : 'rgba(181,192,206,0.55)'; g.fillRect(bx + 52, by, (barW - 52) * Math.max(0.02, probs[i]), 10);
      label(g, CLS[i][1], bx, by + 9, i === best && m.cls ? '#FFFFFF' : COL.text);
    }
    if (prog < 1) schedule();
  }

  function draw(v) {
    if (!v.host.offsetParent && v.host.offsetWidth === 0) return;
    var showErrp = v.mode === 'errp' || (state.errp && state.errp.at > (state.mi ? state.mi.at : 0));
    var ep = state.errp && errpEpoch(state.errp.epochId);
    if (showErrp && ep) { drawErrp(v, ep, state.errp); v.host.setAttribute('data-scope', 'errp'); }
    else if (v.mode === 'errp') { var d = errpEpoch('SYN-error-seed509'); if (d) drawErrp(v, d, null); v.host.setAttribute('data-scope', 'errp'); }
    else { drawMi(v); v.host.setAttribute('data-scope', 'mi'); }
  }
  var pending = false;
  function schedule() {
    if (pending) return; pending = true;
    var run = function () { pending = false; views.forEach(function (v) { try { draw(v); } catch (e) { if (root.console) root.console.error('brain/oscilloscope', e); } }); };
    if (typeof root.requestAnimationFrame === 'function') root.requestAnimationFrame(run); else run();
  }

  function mount(host, mode) {
    if (!host || host.__saScope) return;
    host.__saScope = true;
    var cv = root.document.createElement('canvas');
    cv.className = 'sa-scope-canvas'; cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', mode === 'errp' ? 'ErrP waveform at FCz and Cz with the 200 to 700 millisecond decision window' : 'Motor imagery EEG at C3, Cz and C4 with four-class posterior bars');
    host.appendChild(cv);
    views.push({ host: host, canvas: cv, mode: mode });
    schedule();
  }

  function init() {
    if (inited || !root.document) return;
    inited = true;
    mount(root.document.getElementById('sa-scope-view'), 'auto');
    mount(root.document.getElementById('sa-errp-scope'), 'errp');
    SA.bus.on('eeg:decoded', function (p) {
      state.mi = { cls: p && p.cls, probs: p && p.probs, trialId: p && p.trial && p.trial.id, t0: now() + 1, at: now() };
      schedule();
    });
    SA.bus.on('errp:observed', function (p) {
      if (!p) return;
      state.errp = { epochId: p.epochId, q: p.q, tStar: p.tStar, decision: p.decision, at: now() + 2 };
      schedule();
    });
    SA.bus.on('store:changed', function (e) { if (e && /^ui\.(screen|subState)/.test(e.path || '')) schedule(); });
    if (typeof root.addEventListener === 'function') root.addEventListener('resize', schedule);
  }

  SA.brain.oscilloscope = { init: init, mount: mount, redraw: schedule };
  if (root.document && SA.bus && SA.bus.on) SA.bus.on('app:ready', init);
})(typeof window !== 'undefined' ? window : globalThis);
