/* SilentAssist - SA.ui.railTabs: iOS-style segmented control for the right-rail inspector. Owner: UI.
 * Sets data-graph-tab on #sa-rail ('kg' | 'brain'); CSS sizes the views. All views stay mounted in the DOM. */
(function (root) {
  'use strict';
  var SA = root.SA = root.SA || {};
  SA.ui = SA.ui || {};
  var TABS = [['kg', 'Knowledge graph'], ['brain', 'Brain graph']];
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
    select('kg', false);
    initZoom(doc);
  }

  // Click a graph to inspect it large. The live view itself is lifted into a sheet (no copy), so it keeps updating.
  var zoomed = null, scrim = null;
  function zoom(view) {
    var doc = root.document;
    if (zoomed && zoomed !== view) zoomed.classList.remove('is-zoomed');
    zoomed = view;
    if (view) view.classList.add('is-zoomed');
    doc.documentElement.toggleAttribute('data-graph-zoom', !!view);
    if (scrim) scrim.hidden = !view;
    if (!view && SA.ui.render && SA.ui.render.refocus) SA.ui.render.refocus();
  }
  function initZoom(doc) {
    scrim = doc.createElement('div');
    scrim.id = 'sa-graph-scrim'; scrim.hidden = true; scrim.setAttribute('aria-hidden', 'true');
    scrim.addEventListener('click', function () { zoom(null); });
    doc.body.appendChild(scrim);
    ['sa-kg-view', 'sa-brain-view'].forEach(function (id) {
      var v = doc.getElementById(id);
      if (!v) return;
      v.classList.add('is-zoomable');
      v.addEventListener('click', function () { zoom(zoomed === v ? null : v); });
    });
    // Esc closes the sheet first; capture phase so it is not also read as the patient Back token
    root.addEventListener('keydown', function (e) {
      if (zoomed && e.key === 'Escape') { e.preventDefault(); e.stopImmediatePropagation(); zoom(null); }
    }, true);
    if (SA.bus && SA.bus.on) {
      SA.bus.on('ui:dashboardToggled', function () { zoom(null); });
      SA.bus.on('demo:reset', function () { zoom(null); });
    }
  }

  SA.ui.railTabs = { init: init, select: select, zoom: zoom };
  if (root.document && SA.bus && SA.bus.on) SA.bus.on('app:ready', init);
})(typeof window !== 'undefined' ? window : globalThis);
