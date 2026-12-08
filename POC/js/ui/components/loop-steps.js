/* SilentAssist - SA.ui.loopSteps: the closed loop as six steps, intent -> context -> policy -> action -> ErrP -> result.
 * Reads the current episode from SA.store and renders into #sa-loop (right rail, examiner-facing). Owner: UI. */
(function (root) {
  'use strict';
  var SA = root.SA = root.SA || {};
  SA.ui = SA.ui || {};
  var STEPS = ['Intent', 'Context', 'Policy', 'Action', 'ErrP', 'Result'];
  var inited = false, el = null, items = [], fill = null, msg = null, last = '';

  // [current step index, tone, sentence, key hint]
  function state(ep) {
    var ph = ep && ep.id ? ep.phase : 'none', out = ep && ep.outcome;
    switch (ph) {
      case 'resolving': return [1, 'live', 'Finding the device in the knowledge graph'];
      case 'deciding': return [2, 'live', 'Checking confidence and risk'];
      case 'confirm': return [2, 'live', 'Waiting for the patient to confirm'];
      case 'pendingCaregiver': return [2, 'care', 'High risk: waiting for caregiver approval', 'C'];
      case 'executing': return [3, 'live', 'Carrying out the action'];
      case 'observing': return [4, 'live', 'Listening for an error signal', 'N none · E error'];
      case 'outcome':
        if (out === 'confirmed') return [5, 'ok', 'No error signal: action kept'];
        if (out === 'rolledBack' || out === 'rolledBackHome') return [5, 'danger', 'Error signal: action undone'];
        if (out === 'flagged') return [5, 'warn', 'Error signal: flagged, not undone'];
        return [5, 'muted', 'Error signal logged'];
      case 'idle':
        if (out === 'rejected' && ep.approvalId) return [2, 'danger', 'Caregiver declined the action'];
        if (out === 'rejected') return [2, 'danger', 'Confidence too low: action refused'];
        if (out === 'failed') return [3, 'danger', 'Action failed'];
        if (out === 'cancelled') return [2, 'muted', 'Cancelled by the patient'];
        if (out === 'confirmed') return [5, 'ok', 'No error signal: action kept'];
        if (out === 'rolledBack' || out === 'rolledBackHome') return [5, 'danger', 'Error signal: action undone'];
        if (out === 'flagged') return [5, 'warn', 'Error signal: flagged, not undone'];
        if (out) return [2, 'muted', 'Caregiver: ' + out];
        return [0, 'idle', 'Choose an action', 'D / A move · Space select'];
      default: return [0, 'idle', 'Choose an action', 'D / A move · Space select'];
    }
  }

  function render() {
    if (!el) return;
    var ep = null;
    try { ep = SA.store.get('episode'); } catch (e) { ep = null; }
    var s = state(ep), sig = s.join('|');
    if (sig === last) return;
    last = sig;
    var at = s[0], tone = s[1], finished = at === 5 || tone === 'danger' || tone === 'muted';
    el.setAttribute('data-tone', tone);
    items.forEach(function (li, i) {
      li.setAttribute('data-s', i < at || (i === at && finished && tone !== 'idle') ? 'done' : i === at ? 'now' : 'todo');
      li.toggleAttribute('data-end', i === at && tone !== 'idle' && tone !== 'live');
    });
    fill.style.width = (at / (STEPS.length - 1) * 100) + '%';
    msg.textContent = s[2];
    if (s[3]) { var k = el.ownerDocument.createElement('span'); k.className = 'lp-keys'; k.textContent = s[3]; msg.appendChild(k); }
  }

  function init() {
    if (inited || !root.document) return;
    var doc = root.document;
    el = doc.getElementById('sa-loop');
    if (!el) return;
    inited = true;
    el.setAttribute('aria-label', 'Closed-loop progress');
    var track = doc.createElement('div'); track.className = 'lp-track';
    fill = doc.createElement('span'); fill.className = 'lp-fill'; track.appendChild(fill);
    var ol = doc.createElement('ol'); ol.className = 'lp-steps';
    STEPS.forEach(function (t) {
      var li = doc.createElement('li'); li.className = 'lp-step';
      var dot = doc.createElement('span'); dot.className = 'lp-dot';
      var lab = doc.createElement('span'); lab.className = 'lp-label'; lab.textContent = t;
      li.appendChild(dot); li.appendChild(lab); ol.appendChild(li); items.push(li);
    });
    msg = doc.createElement('p'); msg.className = 'lp-msg'; msg.setAttribute('aria-live', 'polite');
    el.appendChild(track); el.appendChild(ol); el.appendChild(msg);
    SA.bus.on('store:changed', function (p) { if (!p || !p.path || /^episode/.test(p.path) || p.path === '*') render(); });
    SA.bus.on('demo:reset', function () { last = ''; render(); });
    render();
  }

  SA.ui.loopSteps = { init: init, render: render, _state: state };
  if (root.document && SA.bus && SA.bus.on) SA.bus.on('app:ready', init);
})(typeof window !== 'undefined' ? window : globalThis);
