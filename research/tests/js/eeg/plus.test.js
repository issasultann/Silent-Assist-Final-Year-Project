/* SFE-GAT+ (ours) browser port — node --test research/tests/js/eeg/plus.test.js
 * - gatv2 root term: zero res_w == no res_w (P0 path unchanged)
 * - SA.config.eeg.decoder: default 'p0'; 'sfegat_plus' without its data files -> P0 fallback
 * - with the random-weight parity fixture injected (research/.cache/parity/plus, written by
 *   `python -m export.export_sfegat_plus --fixtures`): replay decodes with SFE-GAT+, payload
 *   and UI pill say so, probs equal the exported float64 reference. */
'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const { loadPOC } = require('../run_node.js');

const FIX = path.resolve(__dirname, '..', '..', '..', '.cache', 'parity', 'plus');
const W_FIX = path.join(FIX, 'sfegat-plus-weights.mixsign.js'), R_FIX = path.join(FIX, 'mi-replay-plus.mixsign.js');

function boot(decoder, inject) {
  const r = loadPOC({ quiet: true });
  assert.deepStrictEqual(r.errors, []);
  if (inject) for (const f of inject) vm.runInContext(fs.readFileSync(f, 'utf8'), r.ctx, { filename: f });
  if (decoder) r.SA.config.eeg.decoder = decoder;
  r.SA.app.start({ headless: true });
  r.SA.store.set('prefs.decodeAnimation', false, 'harness');
  return r.SA;
}

test('gatv2: zero res_w equals the paper GATv2 (P0 unchanged)', () => {
  const { SA } = loadPOC({ only: ['js/core/', 'js/eeg/'], quiet: true });
  const N = 4, Fin = 3, H = 2, Fo = 2, D = H * Fo, rnd = (n, s) => Float64Array.from({ length: n }, (_, i) => Math.sin(i * 1.7 + s));
  const W = { lin_l_w: rnd(D * Fin, 1), lin_l_b: rnd(D, 2), lin_r_w: rnd(D * Fin, 3), lin_r_b: rnd(D, 4), att: rnd(D, 5), bias: rnd(D, 6) };
  const edges = { src: [0, 1, 2, 3], dst: [1, 0, 3, 2], w: [1, 1, 1, 1], n: 4 }, x = rnd(N * Fin, 7), o = { heads: H, outPerHead: Fo };
  const a = SA.eeg.gatv2.forward(x, N, Fin, edges, W, o);
  const b = SA.eeg.gatv2.forward(x, N, Fin, edges, Object.assign({ res_w: new Float64Array(D * Fin) }, W), o);
  assert.deepStrictEqual(Array.from(a), Array.from(b));
  const c = SA.eeg.gatv2.forward(x, N, Fin, edges, Object.assign({ res_w: rnd(D * Fin, 8) }, W), o);
  const lin = SA.eeg.tensor.linear(x, N, Fin, rnd(D * Fin, 8), null, D);
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(c[i] - a[i] - lin[i]) < 1e-12);
});

test('decoder: default is P0; sfegat_plus without data falls back to P0', () => {
  let SA = boot(null);
  assert.strictEqual(SA.config.eeg.decoder, 'p0');
  assert.strictEqual(SA.store.get('decoder.model').id, 'p0');
  if (SA.data.sfegatPlusWeights && SA.data.miReplayPlus) return;   // real export present: fallback case n/a
  SA = boot('sfegat_plus');
  const m = SA.store.get('decoder.model');
  assert.strictEqual(m.id, 'p0');
  assert.strictEqual(m.fallback, true);
});

test('decoder: sfegat_plus decodes replay with SFE-GAT+ and labels it', { skip: !(fs.existsSync(W_FIX) && fs.existsSync(R_FIX)) && 'run export_sfegat_plus --fixtures' }, () => {
  const SA = boot('sfegat_plus', [W_FIX, R_FIX]);
  const m = SA.store.get('decoder.model');
  assert.strictEqual(m.id, 'sfegat_plus');
  assert.strictEqual(m.fallback, false);
  assert.deepStrictEqual(SA.store.get('decoder.catalog').map((c) => c.id), SA.data.miReplayPlus.records.map((r) => r.id));
  SA.bus.emit('harness:set', { key: 'decoder.mode', value: 'replay' });
  const got = [];
  SA.bus.on('eeg:decoded', (p) => got.push(p));
  SA.bus.emit('input:decodeRequest', { cuedCls: 'left' });
  assert.strictEqual(got.length, 1);
  const p = got[0], rec = SA.data.miReplayPlus.records.filter((r) => r.trueCls === 'left')[0];
  assert.strictEqual(p.decoder, 'sfegat_plus');
  assert.strictEqual(p.trial.id, rec.id);
  assert.strictEqual(p.graphs.length, 4);
  assert.deepStrictEqual(p.edgeCounts, rec.expected.edgeCounts);
  assert.ok(p.expectedMaxAbs <= 1e-6, 'probs vs exported reference ' + p.expectedMaxAbs);
  const pill = SA.ui.format.decoderPill(SA.store.snapshot().decoder);
  assert.ok(/SFE-GAT\+ \(ours, not the paper\)/.test(pill), pill);
  assert.ok(/STUB/.test(pill), 'random fixture weights must be flagged as stub: ' + pill);
  // synthetic trials (raw EEG) still go through P0
  const s = SA.eeg.decoder.decode(SA.eeg.synth.trial('feet', 0));
  assert.strictEqual(s.decoder, 'p0');
});
