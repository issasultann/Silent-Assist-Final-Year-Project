/* SilentAssist - SA.ui.icons: geometric vector icons, 1.75px stroke, round caps (SF Symbols optical weight). Owner: UI.
 * render(doc, key, state) -> <svg> (aria-hidden). Pure SVG, no emoji, no network. Unknown key -> generic ring. */
(function (root) {
  'use strict';
  var SA = root.SA = root.SA || {};
  SA.ui = SA.ui || {};
  var NS = 'http://www.w3.org/2000/svg';

  /* Each icon is a list of [tag, attrs] drawn in a 28x28 box. */
  var P = function (d) { return ['path', { d: d }]; };
  var C = function (cx, cy, r) { return ['circle', { cx: cx, cy: cy, r: r }]; };
  var L = function (x1, y1, x2, y2) { return ['line', { x1: x1, y1: y1, x2: x2, y2: y2 }]; };
  var R = function (x, y, w, h, rx) { return ['rect', { x: x, y: y, width: w, height: h, rx: rx }]; };

  var SHAPES = {
    visual: [P('M3 14s4-7 11-7 11 7 11 7-4 7-11 7S3 14 3 14z'), C(14, 14, 3.5)],
    audio: [P('M5 11v6M9 8v12M14 5v18M19 8v12M23 11v6')],
    lights: [P('M9 15a5 5 0 1 1 10 0c0 2-1.5 3-2 4.5h-6C10.5 18 9 17 9 15z'), L(11.5, 22, 16.5, 22), L(12.5, 25, 15.5, 25), L(14, 3, 14, 4.5), L(4.5, 8, 5.8, 9), L(23.5, 8, 22.2, 9)],
    fans: [C(14, 14, 2), P('M14 12c-1-4-1-7 2-8 2.500-.7 3.500 2 2 4.500-.8 1.300-2.500 2.600-4 3.500z'), P('M16 14c4-1 7-1 8 2 .7 2.500-2 3.500-4.500 2-1.300-.8-2.600-2.500-3.500-4z'), P('M13 15.500c-3 3-5.500 4-7.500 2-1.800-1.800-.5-4.200 2.200-4.600 1.500-.2 3.500.3 5.300 1.600z')],
    ac: [R(3, 6, 22, 9, 3), L(7, 11, 21, 11), P('M8 19c0 2 2 2 2 4M14 19c0 2 2 2 2 4M20 19c0 2 2 2 2 4')],
    tv: [R(3, 5, 22, 15, 3), L(10, 24, 18, 24), L(14, 20, 14, 24)],
    presets: [P('M14 3l1.800 5.200L21 10l-5.200 1.800L14 17l-1.800-5.200L7 10l5.200-1.800z'), P('M21 17l.9 2.600L24.500 20.500l-2.600.9L21 24l-.9-2.600L17.500 20.500l2.600-.9z')],
    NightMode: [P('M22 17.500A9 9 0 0 1 10.500 6 9 9 0 1 0 22 17.500z')],
    AllLightsOff: [P('M9 15a5 5 0 1 1 10 0c0 2-1.500 3-2 4.500h-6C10.500 18 9 17 9 15z'), L(4, 4, 24, 24)],
    CoolingMode: [L(14, 3, 14, 25), L(4.500, 8.500, 23.500, 19.500), L(4.500, 19.500, 23.500, 8.500), P('M11 5l3 3 3-3M11 23l3-3 3 3')],
    WatchTV: [R(3, 5, 22, 15, 3), P('M12 9.500v6l5-3z'), L(10, 24, 18, 24)],
    on: [P('M14 4v9'), P('M8.500 8.500a8.500 8.500 0 1 0 11 0')],
    off: [P('M14 4v9'), P('M8.500 8.500a8.500 8.500 0 1 0 11 0'), L(5, 23, 23, 5)],
    brightness: [C(14, 14, 4.500), L(14, 3, 14, 6), L(14, 22, 14, 25), L(3, 14, 6, 14), L(22, 14, 25, 14), L(6.200, 6.200, 8.300, 8.300), L(19.700, 19.700, 21.800, 21.800), L(21.800, 6.200, 19.700, 8.300), L(8.300, 19.700, 6.200, 21.800)],
    back: [P('M11 7L5 13l6 6'), P('M5 13h11a6 6 0 0 1 6 6v1')],
    retry: [P('M22 14a8 8 0 1 1-2.500-5.800'), P('M22 4v5h-5')],
    home: [P('M4 13L14 4l10 9'), P('M7 11v12h14V11'), P('M12 23v-6h4v6')],
    power: [P('M14 4v9'), P('M8.500 8.500a8.500 8.500 0 1 0 11 0')],
    tempUp: [L(14, 6, 14, 22), L(6, 14, 22, 14)],
    tempDown: [L(6, 14, 22, 14)],
    chUp: [P('M7 17l7-7 7 7')],
    chDown: [P('M7 11l7 7 7-7')],
    volUp: [P('M5 11h4l6-5v16l-6-5H5z'), P('M19 10a5.500 5.500 0 0 1 0 8M22 7a9.500 9.500 0 0 1 0 14')],
    volDown: [P('M5 11h4l6-5v16l-6-5H5z'), P('M19 10a5.500 5.500 0 0 1 0 8')],
    low: [C(14, 14, 2), P('M14 12c-1-3-1-5 1-6')], medium: [C(14, 14, 2), P('M14 12c-1-4-1-7 2-8'), P('M16 14c4-1 7-1 8 2')],
    high: [C(14, 14, 2), P('M14 12c-1-4-1-7 2-8'), P('M16 14c4-1 7-1 8 2'), P('M13 15.500c-3 3-5.500 4-7.500 2')],
    modeCool: [L(14, 3, 14, 25), L(4.500, 8.500, 23.500, 19.500), L(4.500, 19.500, 23.500, 8.500)],
    modeFan: [C(14, 14, 2), P('M14 12c-1-4-1-7 2-8'), P('M16 14c4-1 7-1 8 2'), P('M13 15.500c-3 3-5.500 4-7.500 2')],
    modeDry: [P('M14 4c4 5 7 8.500 7 12a7 7 0 0 1-14 0c0-3.500 3-7 7-12z')],
    ring: [C(14, 14, 9)]
  };
  /* aliases for fixture / level ids */
  var ALIAS = { BedroomCeilingLight: 'lights', BedsideLamp: 'lights', LivingRoomLight: 'lights',
    CeilingFan: 'fans', AirConditioner: 'ac', SmartTV: 'tv', b25: 'brightness', b50: 'brightness', b75: 'brightness', b100: 'brightness' };

  function resolveKey(key) { return SHAPES[key] ? key : (SHAPES[ALIAS[key]] ? ALIAS[key] : 'ring'); }

  function render(doc, key, state) {
    var k = resolveKey(key), svg = doc.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '0 0 28 28');
    svg.setAttribute('width', '28'); svg.setAttribute('height', '28');
    svg.setAttribute('fill', 'none'); svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '1.75'); svg.setAttribute('stroke-linecap', 'round'); svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true'); svg.setAttribute('focusable', 'false');
    svg.setAttribute('class', 'sa-icon sa-icon-' + k + (state ? ' is-' + state : ''));
    SHAPES[k].forEach(function (s) {
      var e = doc.createElementNS(NS, s[0]);
      for (var a in s[1]) e.setAttribute(a, s[1][a]);
      svg.appendChild(e);
    });
    return svg;
  }

  SA.ui.icons = { render: render, keys: function () { return Object.keys(SHAPES); }, resolveKey: resolveKey };
})(typeof window !== 'undefined' ? window : globalThis);
