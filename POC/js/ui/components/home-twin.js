/* SilentAssist - SA.ui.homeTwin: live architectural floor plan of the simulated home (Master Bedroom + Living Room).
 * Reads SA.store devices / context only; redraws on store:changed (rAF-batched). Mounts into #sa-home-twin. Owner: UI. */
(function (root) {
  'use strict';
  var SA = root.SA = root.SA || {};
  SA.ui = SA.ui || {};
  var NS = 'http://www.w3.org/2000/svg';
  var doc = null, host = null, svg = null, refs = {}, scheduled = false, inited = false;

  function el(tag, attrs, parent, text) {
    var e = doc.createElementNS(NS, tag);
    for (var k in (attrs || {})) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  function build() {
    host.setAttribute('role', 'img');
    host.setAttribute('aria-label', 'Live floor plan of the simulated home: Master Bedroom and Living Room device states');
    svg = el('svg', { viewBox: '0 0 640 128', preserveAspectRatio: 'xMidYMid meet', 'class': 'ht-svg', 'aria-hidden': 'true' });
    var defs = el('defs', {}, svg);
    var g = el('radialGradient', { id: 'ht-warm', cx: '50%', cy: '50%', r: '50%' }, defs);
    el('stop', { offset: '0%', 'stop-color': '#FFC470', 'stop-opacity': '0.85' }, g);
    el('stop', { offset: '100%', 'stop-color': '#FFC470', 'stop-opacity': '0' }, g);
    var c = el('linearGradient', { id: 'ht-cool', x1: '0', y1: '0', x2: '0', y2: '1' }, defs);
    el('stop', { offset: '0%', 'stop-color': '#6CD4FF', 'stop-opacity': '0.5' }, c);
    el('stop', { offset: '100%', 'stop-color': '#6CD4FF', 'stop-opacity': '0' }, c);
    var tv = el('linearGradient', { id: 'ht-tv', x1: '0', y1: '0', x2: '1', y2: '0' }, defs);
    el('stop', { offset: '0%', 'stop-color': '#9FD6FF', 'stop-opacity': '0.55' }, tv);
    el('stop', { offset: '100%', 'stop-color': '#9FD6FF', 'stop-opacity': '0' }, tv);

    refs.bed = el('g', { 'class': 'ht-room', 'data-room': 'MasterBedroom' }, svg);
    refs.liv = el('g', { 'class': 'ht-room', 'data-room': 'LivingRoom' }, svg);
    el('rect', { x: 6, y: 6, width: 424, height: 116, rx: 16, 'class': 'ht-wall' }, refs.bed);
    el('rect', { x: 438, y: 6, width: 196, height: 116, rx: 16, 'class': 'ht-wall' }, refs.liv);
    el('text', { x: 22, y: 24, 'class': 'ht-label' }, refs.bed, 'MASTER BEDROOM');
    el('text', { x: 454, y: 24, 'class': 'ht-label' }, refs.liv, 'LIVING ROOM');
    refs.bedHere = el('text', { x: 418, y: 24, 'text-anchor': 'end', 'class': 'ht-here' }, refs.bed, '');
    refs.livHere = el('text', { x: 620, y: 24, 'text-anchor': 'end', 'class': 'ht-here' }, refs.liv, '');

    /* furniture (outline only) */
    el('rect', { x: 176, y: 62, width: 120, height: 52, rx: 8, 'class': 'ht-furn' }, refs.bed);
    el('rect', { x: 184, y: 68, width: 48, height: 20, rx: 6, 'class': 'ht-furn' }, refs.bed);
    el('rect', { x: 240, y: 68, width: 48, height: 20, rx: 6, 'class': 'ht-furn' }, refs.bed);
    el('rect', { x: 466, y: 76, width: 112, height: 36, rx: 10, 'class': 'ht-furn' }, refs.liv);

    /* lights */
    refs.glowCeil = el('circle', { cx: 112, cy: 56, r: 54, fill: 'url(#ht-warm)', 'class': 'ht-glow' }, refs.bed);
    refs.glowLamp = el('circle', { cx: 318, cy: 92, r: 40, fill: 'url(#ht-warm)', 'class': 'ht-glow' }, refs.bed);
    refs.glowLiv = el('circle', { cx: 536, cy: 62, r: 64, fill: 'url(#ht-warm)', 'class': 'ht-glow' }, refs.liv);
    refs.ceil = el('circle', { cx: 112, cy: 56, r: 7, 'class': 'ht-lamp' }, refs.bed);
    refs.lamp = el('circle', { cx: 318, cy: 92, r: 5, 'class': 'ht-lamp' }, refs.bed);
    refs.livLamp = el('circle', { cx: 536, cy: 62, r: 7, 'class': 'ht-lamp' }, refs.liv);

    /* ceiling fan */
    refs.fan = el('g', { 'class': 'ht-fan', transform: 'translate(232 50)' }, refs.bed);
    refs.rotor = el('g', { 'class': 'ht-rotor' }, refs.fan);
    [0, 120, 240].forEach(function (a) { el('ellipse', { cx: 0, cy: -13, rx: 4.5, ry: 12, transform: 'rotate(' + a + ')', 'class': 'ht-blade' }, refs.rotor); });
    el('circle', { r: 3, 'class': 'ht-hub' }, refs.fan);

    /* air conditioner (wall unit) */
    refs.acWave = el('rect', { x: 352, y: 38, width: 62, height: 60, rx: 10, fill: 'url(#ht-cool)', 'class': 'ht-aura' }, refs.bed);
    refs.ac = el('rect', { x: 352, y: 30, width: 62, height: 14, rx: 5, 'class': 'ht-ac' }, refs.bed);
    refs.acTemp = el('text', { x: 383, y: 41, 'text-anchor': 'middle', 'class': 'ht-temp' }, refs.bed, '');

    /* TV on the bedroom wall */
    refs.tvGlow = el('rect', { x: 20, y: 34, width: 120, height: 76, fill: 'url(#ht-tv)', 'class': 'ht-tvglow' }, refs.bed);
    refs.tv = el('rect', { x: 14, y: 46, width: 7, height: 52, rx: 2, 'class': 'ht-tv' }, refs.bed);

    host.appendChild(svg);
  }

  function update() {
    var st = SA.store.snapshot(), dv = st.devices || {}, room = (st.context && st.context.activeRoom) || '';
    function lamp(node, glow, d) {
      var on = d && d.power === 'on', k = on ? (0.3 + 0.7 * (d.brightness / 100)) : 0;
      glow.style.opacity = String(k); glow.setAttribute('data-on', on ? 'true' : 'false');
      node.setAttribute('data-on', on ? 'true' : 'false');
    }
    lamp(refs.ceil, refs.glowCeil, dv.BedroomCeilingLight);
    lamp(refs.lamp, refs.glowLamp, dv.BedsideLamp);
    lamp(refs.livLamp, refs.glowLiv, dv.LivingRoomLight);
    var f = dv.CeilingFan || {}, spd = f.power === 'on' ? ({ low: 4, medium: 2.2, high: 1.1 }[f.speed] || 4) : 0;
    refs.rotor.setAttribute('data-spin', spd ? 'true' : 'false');
    refs.rotor.style.animationDuration = spd ? spd + 's' : '0s';
    refs.fan.setAttribute('data-on', spd ? 'true' : 'false');
    var a = dv.AirConditioner || {}, acOn = a.power === 'on', haz = acOn && (a.setpoint < 18 || a.setpoint > 30);
    refs.acWave.style.opacity = acOn ? '1' : '0';
    refs.ac.setAttribute('data-on', acOn ? 'true' : 'false'); refs.ac.setAttribute('data-hazard', haz ? 'true' : 'false');
    refs.acTemp.textContent = acOn ? a.setpoint + '\u00B0C' : 'AC off';
    var t = dv.SmartTV || {}, tvOn = t.power === 'on';
    refs.tvGlow.style.opacity = tvOn ? '1' : '0'; refs.tv.setAttribute('data-on', tvOn ? 'true' : 'false');
    refs.bed.setAttribute('data-active', room === 'MasterBedroom' ? 'true' : 'false');
    refs.liv.setAttribute('data-active', room === 'LivingRoom' ? 'true' : 'false');
    refs.bedHere.textContent = room === 'MasterBedroom' ? 'YOU ARE HERE' : '';
    refs.livHere.textContent = room === 'LivingRoom' ? 'YOU ARE HERE' : '';
  }

  function schedule() {
    if (scheduled || !host) return;
    scheduled = true;
    var run = function () { scheduled = false; try { update(); } catch (e) { if (root.console) root.console.error('ui/homeTwin', e); } };
    if (typeof root.requestAnimationFrame === 'function') root.requestAnimationFrame(run); else run();
  }

  function init() {
    if (inited) return;
    doc = root.document; host = doc && doc.getElementById('sa-home-twin');
    if (!host) return;
    inited = true;
    build(); update();
    SA.bus.on('store:changed', schedule);
    SA.bus.on('ui:rendered', schedule);
  }

  SA.ui.homeTwin = { init: init, update: update };
  /* self-wire after boot (no document access at load time) */
  if (root.document && typeof root.addEventListener === 'function') {
    SA.bus && SA.bus.on && SA.bus.on('app:ready', init);
  }
})(typeof window !== 'undefined' ? window : globalThis);
