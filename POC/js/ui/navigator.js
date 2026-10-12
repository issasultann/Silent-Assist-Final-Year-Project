/* SilentAssist — SA.ui.navigator (owner: UI). Sole writer of store.ui. DOM-free (runs headless in Node).
 * Consumes only eeg:decoded as tokens; follows episode/approval/outcome events (docs/architecture.md §2.6, ADR 0005 B/C). */
(function (root) {
  'use strict';
  var SA = root.SA = root.SA || {};
  SA.ui = SA.ui || {};

  var BY = 'ui';
  var subs = [];
  var st = fresh();
  function fresh() {
    return { episodeId: null, origin: null, steps: null, obs: null, inject: null, decision: null, approvalByEp: {},
      waitCaptioned: false, actionInFlight: false };
  }

  function S() { return (SA.config && SA.config.ui && SA.config.ui.strings) || {}; }
  function F() { return SA.ui.format; }
  function ui() { return SA.store.get('ui'); }
  function setUi(p) { SA.store.patch('ui', p, BY); }
  function state() { return { ui: SA.store.get('ui'), devices: SA.store.get('devices'), episode: SA.store.get('episode') }; }
  function scr(id) { return SA.ui.screens[id]; }
  function say(display, priority, speech) {
    var p = { display: display, priority: priority || 'nav' };
    if (speech) p.speech = speech;
    SA.bus.emit('voice:say', p);
  }
  function caption(text) { setUi({ caption: text }); say(text, 'nav'); }
  function alertMsg(text) { setUi({ alert: text }); say(text, 'safety'); }
  function audit(type, data, actor) { SA.bus.emit('audit:request', { type: type, data: data, actor: actor || 'patient' }); }

  function items(screenId, s) { var d = scr(screenId); return d ? d.items(s || state()) : []; }
  function focusOf(u, screenId) { var f = u.focus && u.focus[screenId]; return typeof f === 'number' ? f : 0; }

  function announceFocus(screenId, idx, list, prefix) {
    var it = list[idx];
    if (!it) return;
    SA.bus.emit('ui:focusChanged', { screen: screenId, index: idx, itemId: it.id });
    var text = (prefix || '') + it.title + (it.subtitle ? ', ' + it.subtitle : '') + ', ' + (idx + 1) + ' of ' + list.length;
    setUi({ caption: text });
    say(text, 'nav');
  }

  function setFocus(screenId, idx, prefix) {
    var u = ui(), list = items(screenId);
    if (!list.length) return;
    idx = Math.max(0, Math.min(list.length - 1, idx | 0));
    var f = Object.assign({}, u.focus); f[screenId] = idx;
    setUi({ focus: f });
    announceFocus(screenId, idx, list, prefix);
  }

  function go(to, focus, extra) {
    var u = ui(), from = u.screen, def = scr(to);
    if (!def) return;
    var mem = Object.assign({}, u.focusMemory); mem[from] = focusOf(u, from);
    var patch = Object.assign({ screen: to, focusMemory: mem }, extra || {});
    setUi(patch);
    var idx = typeof focus === 'number' ? focus : def.entryFocus(state());
    var f = Object.assign({}, ui().focus); f[to] = idx;
    setUi({ focus: f });
    if (from !== to) SA.bus.emit('ui:screenChanged', { from: from, to: to });
    var list = items(to);
    if (list.length) announceFocus(to, Math.min(idx, list.length - 1), list, def.title + '. ');
  }

  function move(delta) {
    var u = ui(), list = items(u.screen);
    if (!list.length) return;
    var i = focusOf(u, u.screen), n = list.length, j = i + delta, prefix = '';
    if (j >= n) { j = (SA.config.ui.wrap && n >= 2) ? 0 : n - 1; if (j === 0) prefix = 'Wrapped to first. '; }
    if (j < 0) { j = (SA.config.ui.wrap && n >= 2) ? n - 1 : 0; if (j === n - 1) prefix = 'Wrapped to last. '; }
    setFocus(u.screen, j, prefix);
  }

  /* ---------- token dispatch ---------- */
  function onDecoded(p) {
    if (!p || !p.token) return;
    var u = ui();
    if (u.dashboardOpen) return;
    if (u.subState === 'decoding') { setUi({ subState: 'list', lockout: false }); u = ui(); }
    audit('TOKEN', { token: p.token, cls: p.cls, screen: u.screen, decoded: !!p.decoded, conf: p.conf, source: p.source || null },
      p.source === 'operator' ? 'operator' : 'patient');
    if (u.lockout) {
      if (!st.waitCaptioned) { st.waitCaptioned = true; caption(S().observingWait || 'Observing — please wait'); }
      return;
    }
    var clear = {};
    if (u.alert) clear.alert = null;
    if (u.band) clear.band = null;
    if (Object.keys(clear).length) setUi(clear);
    if (u.subState === 'confirm') return confirmToken(p);
    if (u.subState === 'pending') return pendingToken(p);
    switch (p.token) {
      case 'NEXT': return move(1);
      case 'PREV': return move(-1);
      case 'SELECT': return doSelect();
      case 'BACK': return doBack();
    }
  }

  function gateC(p) {   // ADR 0005 D12 gate C: only for decoded (Replay/Synthetic) tokens
    var min = SA.config.policy && SA.config.policy.confirmTokenMinConf;
    return !(p.decoded && typeof min === 'number' && typeof p.conf === 'number' && p.conf < min);
  }

  function confirmToken(p) {
    var u = ui();
    if (p.token === 'SELECT' && gateC(p)) {
      setUi({ subState: 'list', dialog: null, lockout: true, repromptCount: 0 });
      st.waitCaptioned = false;
      SA.bus.emit('ui:confirmAccepted', { episodeId: st.episodeId });
    } else if (p.token === 'BACK' && gateC(p)) {
      setUi({ subState: 'list', dialog: null, lockout: false });
      audit('CONFIRM_CANCELLED', { episodeId: st.episodeId, reprompts: u.repromptCount || 0 }, 'patient');
      SA.bus.emit('ui:confirmCancelled', { episodeId: st.episodeId });
      st.actionInFlight = false;
      caption('Cancelled');
      restorePrev();
      setUi({ repromptCount: 0 });
    } else {
      var n = (u.repromptCount || 0) + 1;
      setUi({ repromptCount: n });
      var d = u.dialog || {};
      caption('Re-prompt ' + n + '. ' + (d.title || '') + '. ' + (S().confirmHint || ''));
    }
  }

  function pendingToken(p) {
    var u = ui();
    if (p.token === 'BACK') {
      var apId = st.approvalByEp[st.episodeId] || findApproval(st.episodeId);
      setUi({ subState: 'list', dialog: null, lockout: false, repromptCount: 0 });
      SA.bus.emit('ui:requestWithdrawn', { episodeId: st.episodeId, approvalId: apId });
      st.actionInFlight = false;
      alertMsg('Request withdrawn');
    } else {
      var n = (u.repromptCount || 0) + 1;
      setUi({ repromptCount: n });
      caption('Re-prompt ' + n + '. ' + (S().waitingCaregiver || '') + '. ' + (S().withdrawHint || ''));
    }
  }

  function findApproval(epId) {
    var aps = SA.store.get('approvals') || [];
    for (var i = 0; i < aps.length; i++) if (aps[i].episodeId === epId && aps[i].status === 'pending') return aps[i].id;
    return null;
  }

  function doSelect() {
    var u = ui(), def = scr(u.screen), list = items(u.screen);
    var it = list[focusOf(u, u.screen)];
    if (!def || !it) return;
    if (it.disabled) return caption(it.title + ' is unavailable');
    var r = def.select(it, state()) || {};
    if (r.navMode) {
      setUi({ navMode: r.navMode });
      if (r.navMode === 'audio') { try { SA.store.set('prefs.voice', true, BY); } catch (e) { /* owner table may forbid */ } }
    }
    if (r.goto) return go(r.goto, r.focus, r.fixture ? { fixture: r.fixture } : null);
    if (r.back) return doBack();
    if (r.noop) return alertMsg(r.noop);
    if (r.action) return requestAction(r.action, u.screen, focusOf(u, u.screen));
    if (r.outcome) return outcomeChoice(r.outcome);
  }

  function doBack() {
    var u = ui(), def = scr(u.screen);
    if (!def) return;
    var r = def.back(state()) || {};
    if (r.noop) return caption(r.noop);
    if (r.outcome) return outcomeChoice(r.outcome);
    if (r.goto) return go(r.goto, r.focus);
  }

  function requestAction(action, screenId, index) {
    st.origin = { screen: screenId, index: index };
    st.steps = null; st.obs = null; st.decision = null; st.actionInFlight = true; st.waitCaptioned = false;
    setUi({ lockout: true });
    SA.bus.emit('ui:actionRequested', { target: action.target, command: action.command, args: action.args || {}, origin: { screen: screenId, index: index } });
  }

  function outcomeChoice(choice) {
    var u = ui(), r = u.result || {};
    SA.bus.emit('ui:outcomeChoice', { episodeId: st.episodeId, choice: choice });
    if (choice === 'retry') {
      var alt = r.alt;
      st.steps = null; st.obs = null; st.actionInFlight = true; st.waitCaptioned = false;
      st.pendingOutcome = null; st.alt = null; st.rbSteps = null; st.flagReason = null;
      st.prevResult = r;
      var patch = { lockout: true, result: Object.assign({}, r, { cards: null }) };
      if (alt && alt.id && SA.store.get('devices.' + alt.id)) patch.fixture = alt.id;
      setUi(patch);
      return;
    }
    setUi({ result: null, subState: 'list' });
    st.actionInFlight = false;
    if (choice === 'continue' && st.origin && st.origin.screen) return go(st.origin.screen, st.origin.index);
    return go('S2', 0);
  }

  /* ---------- episode / outcome rendering models ---------- */
  function usesS5() {
    var eo = epField('origin'), o = eo && eo.screen;
    if (ui().screen === 'S5') return true;
    var d = o && scr(o);
    return !!(d && d.resultScreen);
  }
  function stepsText(steps, reverse) {
    if (!steps || !steps.length) return '';
    var f = F();
    return steps.map(function (s) { return reverse ? f.reverseTransition(s) : f.transition(s); }).join('\n');
  }
  function epField(k) { var e = SA.store.get('episode') || {}; return e[k]; }

  function onPhase(p) {
    if (!p) return;
    var ph = p.phase;
    if (p.episodeId) st.episodeId = p.episodeId;
    if (ph === 'confirm') {
      var action = epField('action') || {};
      var steps = epField('steps') || st.steps;
      var dec = epField('decision') || st.decision || {};
      var trace = (dec.trace && dec.trace.length) ? dec.trace[dec.trace.length - 1] : (dec.reason || '');
      var title = '✓ Confirm: ' + F().actionLabel(action, SA.store.get('devices'));
      setUi({ subState: 'confirm', lockout: false, repromptCount: 0,
        dialog: { kind: 'confirm', title: title, diff: stepsText(steps), reason: trace, hint: S().confirmHint } });
      say(title + '. ' + (S().confirmHint || ''), 'nav');
    } else if (ph === 'pendingCaregiver') {
      var d2 = epField('decision') || st.decision || {};
      var rule = (d2.rule && d2.rule.text) || d2.reason || '';
      setUi({ subState: 'pending', lockout: false, repromptCount: 0,
        dialog: { kind: 'pending', title: S().waitingCaregiver, reason: rule, hint: S().withdrawHint } });
      say(S().waitingCaregiver + '. ' + rule, 'safety');
    } else if (ph === 'observing') {
      st.waitCaptioned = false;
      var steps2 = epField('steps') || st.steps;
      var obsText = S().observing;
