/* SilentAssist - SA.ui.railTabs: iOS-style segmented control for the right-rail inspector. Owner: UI.
 * Sets data-graph-tab on #sa-rail ('split' | 'brain' | 'kg' | 'scope'); CSS sizes the views. All views stay mounted in the DOM. */
(function (root) {
  'use strict';
  var SA = root.SA = root.SA || {};
  SA.ui = SA.ui || {};
  var TABS = [['split', 'Split'], ['brain', 'Brain'], ['kg', 'CogLign KG'], ['scope', 'EEG Scope']];
  var inited = false, rail = null, btns = [];

  function select(id, focus) {
    if (!rail) return;
    rail.setAttribute('data-graph-tab', id);
    btns.forEach(function (b) {
      var on = b.getAttribute('data-tab') === id;
      b.setAttribute('aria-selected', on ? 'true' : 'false'); b.setAttribute('tabindex', '-1');
      b.classList.toggle('is-on', on);
      if (on && focus) b.focus();
    });
    if (SA.brain && SA.brain.oscilloscope) SA.brain.oscilloscope.redraw();
  }

  function init() {
    if (inited || !root.document) return;
    var doc = root.document, graphs = doc.getElementById('sa-graphs');
    rail = doc.getElementById('sa-rail');
    if (!rail || !graphs) return;
    inited = true;
    var bar = doc.createElement('div');
    bar.id = 'sa-rail-tabs'; bar.className = 'sa-seg'; bar.setAttribute('role', 'tablist'); bar.setAttribute('aria-label', 'Inspector view');
    TABS.forEach(function (t) {
      var b = doc.createElement('button');
      b.type = 'button'; b.className = 'sa-seg-btn'; b.setAttribute('role', 'tab'); b.setAttribute('data-tab', t[0]);
      b.setAttribute('tabindex', '-1'); b.textContent = t[1];                 // never in the patient token tab order
      b.addEventListener('click', function () { select(t[0], false); });
      bar.appendChild(b); btns.push(b);
    });
    rail.insertBefore(bar, graphs);
    select('split', false);
  }

  SA.ui.railTabs = { init: init, select: select };
  if (root.document && SA.bus && SA.bus.on) SA.bus.on('app:ready', init);
})(typeof window !== 'undefined' ? window : globalThis);
