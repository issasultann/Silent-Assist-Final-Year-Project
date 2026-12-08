# SilentAssist Frontend Upgrade - Handoff for Claude Code

> Read this whole file first. It gives you the project context, the hard rules that keep CI green, the current half-finished state, and an ordered job list. The design vision is in the master plan (see section 12).

- Repo root: `d:\grind fyp\SilentAssist-fyp1-final\SilentAssist-fyp1-final`
- Frontend under work: `POC/` (offline, `file://`, classic scripts, no build step)
- Remote: https://github.com/issasultann/Silent-Assist-Final-Year-Project.git (branch `main`, last pushed commit `152b906`)
- Shell: Windows PowerShell 5.1 (use `;`, no `&&` / `||`, no `grep`/`head`)
- Goal: turn the skeleton POC UI into an Apple.com-grade, iOS "Liquid Glass" interface. It must be very interactive and must not look like AI slop. Every pixel should encode real runtime state.

---

## 1. What SilentAssist is

A final-year project (FYP-1): a brain-computer-interface (BCI) smart-home assistive system for paralysed patients.

- The patient imagines motor movements. A decoder maps them to 4 tokens:
  - Left hand = PREV
  - Right hand = NEXT
  - Feet = SELECT
  - Tongue = BACK
- The patient navigates a switch-scanning UI (a horizontal listbox of big cards) to control Lights, Fans, AC, TV and Presets in two rooms, Master Bedroom and Living Room.
- **CogLign** is the context layer. A knowledge graph (KG) plus SPARQL resolves the intent.
  - Neural confidence `n` times semantic confidence `s` gives combined confidence `c = n x s`.
  - `c` is compared with policy thresholds: reject below 0.50, execute low-risk at 0.75 or more, execute medium-risk at 0.85 or more.
  - Some actions need caregiver approval, for example AC below 18 C or above 30 C.
- **ErrP** (error-related potential) is read after an action runs.
  - An FCz/Cz negative deflection in the 200-700 ms window is classified.
  - If the posterior `q` is above `t* = 0.5507`, the action is rolled back.
- A **Caregiver Dashboard** shows an approval queue, gauges, an appliance shadow table, the live brain graph, and a SHA-256 hash-chained audit log with tamper simulation.
- An **Operator Harness** footer is for demos only. It is not patient-facing.
- The POC runs two decoder modes:
  - Scripted/simulation.
  - Replay of real BCI IV-2a (motor imagery) and BNCI 013-2015 (ErrP) data embedded in `POC/js/data/*.js`.

The screens are S1 (mode select), S2 (hub), S3 (lights), S4 (CogLign canonical), S5 (ErrP rollback outcome), S6 (presets), plus device sub-screens for fan, AC and TV.

---

## 2. Repository map (only what matters for the frontend)

```
POC/
  index.html            fixed DOM contract + ordered classic <script> list
  css/ tokens.css base.css layout.css components.css screens.css harness.css caregiver.css
  js/core/              namespace bus store clock b64 reset      (SA.bus, SA.store, SA.clock)
  js/config/            initial-state ui(strings) policy kg ...  (frozen at boot)
  js/data/              GENERATED replay + weights (never edit)
  js/ui/                format screens render navigator harness  + components/ + caregiver/
  js/brain/             montage brain-graph-view + oscilloscope (new)
  js/kg/                kg-view (UI), sparql.js (448 lines - DO NOT TOUCH)
  js/selftest/          in-page selftest (71 cases) cases/*.js
  js/app.js             boot: BROWSER_INIT list, emits app:ready
research/tests/js/      run_node.js (lint + unit runner), ui/ viz/ tests
research/tests/test_export.py   Python parity tests
.github/workflows/ci.yml        5-gate CI
docs/verification/*.png         reference screenshots (1366x768)
```

---

## 3. HARD RULES (breaking any turns CI red)

1. **Classic scripts only.**
   - No `type="module"`, `import()`, `fetch(`, `XMLHttpRequest`.
   - No remote `http(s)://` in `<script>` or `<link>`. No web fonts, no CDN.
   - Every JS file is an IIFE: `(function (root) { 'use strict'; var SA = root.SA = root.SA || {}; ... })(typeof window !== 'undefined' ? window : globalThis);`
2. **No DOM access at script load time.**
   - `run_node.js` loads every script in a Node `vm` with no `document`.
   - Touch `document` only inside `init()` or functions run after boot.
   - Self-register with `SA.bus.on('app:ready', init)`, guarded by `root.document && SA.bus`.
3. **450-line cap per non-generated JS file** (lint enforces it).
   - `js/kg/sparql.js` is 448 lines and `js/ui/navigator.js` is 431 lines. **Do not edit either.**
   - Keep new files at 320 lines or fewer.
4. **No raw `setTimeout` / `setInterval`.** They are allowed only in `js/core/clock.js` and `js/voice/speech.js`.
   - Use `SA.clock.after(ms, fn)`, CSS transitions, or guarded `requestAnimationFrame`.
   - Freeze motion when `html[data-reduced-motion="true"]` or `prefers-reduced-motion`.
5. **UI / domain isolation.**
   - Files under `js/ui/`, `js/input/`, `js/voice/`, `js/brain/` and `js/kg/kg-view.js` must NOT reference `SA.eeg.*`, `SA.errp.*`, `SA.policy.*`, `SA.safety.*`, `SA.kg.resolver` or `SA.kg.mirror`.
   - Allowed sources: `SA.store`, `SA.bus` events, `SA.config.*`, `SA.data.*` and `SA.core.b64`.
   - Useful events: `eeg:decoded`, `errp:observed` (payload: `epochId, q, tStar, decision, label`), `kg:resolved`, `policy:decided`, `action:executed`, `action:rolledBack`, `action:confirmed`, `audit:appended`, `ui:rendered`, `store:changed {path}`, `app:ready`.
6. **`ui/contrast-tokens` selftest** (`POC/js/selftest/cases/ui.js` around lines 219-237).
   - It parses `--bg-page --bg-surface --bg-raised --surface-focus --text --text-muted --border --focus-ring --focus-width` as 6-digit `#RRGGBB` via `getComputedStyle`.
   - They must stay solid hex.
   - Required values: `--focus-ring: #FFC94D`, `--focus-width: 6px`, text and muted text at 7:1 or more, border and focus at 3:1 or more.
   - Add translucency only through NEW `--glass-*` tokens, `background-image` and `backdrop-filter`.
7. **DOM and string locks.**
   - The 26 root IDs in `index.html`:
     `sa-app sa-topbar sa-title pill-eeg pill-env pill-decoder pill-voice btn-caregiver sa-main sa-stage sa-screen-title sa-alert sa-observation sa-listbox sa-position sa-result sa-dialog sa-status sa-rail sa-coglign sa-graphs sa-kg-view sa-brain-view sa-caregiver sa-harness selftest-report`.
   - The `#cl-*` values: `cl-intent cl-space cl-entity cl-sparql-score cl-neural cl-semantic cl-risk cl-decision`.
   - The `#cv-*` caregiver IDs, including `cv-banner` with its exact text.
   - The harness buttons `hz-next hz-prev hz-select hz-back hz-noerrp hz-simerrp`, in that order, each with a `.sa-bracketed` child and `tabindex="-1"`. For example `#hz-next` text is exactly `Right Hand ► Next`.
   - `#sa-brain-view` contains 22 `.bv-electrode` nodes (`FCz` and `Cz` have `.bv-key`) and 4 `.bv-chip`.
   - `.sa-card`, `.sa-card-title`, `.sa-card-sub`, `.sa-bracketed`, `role="option"`, `aria-selected` and `.is-focused` are all relied on.
   - Keep all strings in `SA.config.ui.strings` and `SA.ui.format` unchanged.
   - Only ADD sibling elements. Never change `textContent` of existing leaf nodes.
8. **Anti-AI-slop.**
   - No emojis anywhere.
   - No purple/pink SaaS gradients or neon glows.
   - No stacked glass on glass.
   - No decorative fake charts.
   - Glass is for containers. Controls and cards on top of glass are opaque and AAA-contrast.
   - Typography: SF Pro-style system stack, tight display tracking, tabular numerals, uppercase micro-eyebrows.
9. **Patient token tab order.** New interactive controls (for example the rail tabs) must use `tabindex="-1"`. The patient navigates only by 4 tokens.

---

## 4. How to verify (run after EVERY phase)

```powershell
cd 'd:\grind fyp\SilentAssist-fyp1-final\SilentAssist-fyp1-final'
python "C:\Users\USER\.gemini\antigravity\brain\bbbe93d1-8885-4764-bc99-f530bf0acbf5\scratch\frontend_analyser.py"
```

- It runs Gates A-E: lint and 450-line cap, 182 JS/KG/selftest checks, WCAG contrast of the base tokens, anti-slop scan, and the DOM contract.
- It also prints a **Craft Maturity Score**. The baseline was 1/8. The target is **8/8** with every gate PASS.
- Also run directly: `node research/tests/js/run_node.js lint` and `node research/tests/js/run_node.js` (see `ci.yml` for the exact commands).
- For the Python gate, run `python -m pytest research/tests -q` (see `ci.yml`).
- The in-page selftest is `POC/index.html?selftest=1`. It must report `pass=71 fail=0`, with no console errors (`SA.consoleErrors` must be 0).

---

## 5. CURRENT STATE - partly implemented and UNTESTED

An earlier session (not Claude) started Phase 1-5 and was stopped by the user. `git status` shows:

```
 M POC/css/layout.css                       REWRITTEN (glass topbar/rail, segmented-tab collapse rules)
 M POC/css/tokens.css                       REWRITTEN (AAA hex base + --glass-* + --rim-* + type/radius/ease tokens)
 M POC/index.html                           + #sa-home-twin, #sa-errp-scope, #sa-scope-view + 4 new <script> tags
 M POC/js/ui/components/coglign-panel.js    + c = n x s fusion meter (#cl-fusion, .cl-fu-*)
 M POC/js/ui/components/listbox.js          + icon tile (.sa-card-icon), micro-meter (.sa-card-meter), meta() reads SA.store
?? POC/js/ui/components/icons.js            NEW SA.ui.icons.render(doc, key, state)
?? POC/js/ui/components/home-twin.js        NEW SA.ui.homeTwin (SVG floor plan, mounts #sa-home-twin)
?? POC/js/brain/oscilloscope.js             NEW SA.brain.oscilloscope (HiDPI canvas MI + ErrP)
?? POC/js/ui/components/rail-tabs.js        NEW SA.ui.railTabs (segmented control, sets data-graph-tab on #sa-rail)
```

**Nothing has been run or visually checked. It is not committed.** Treat it as a draft:

1. Run the analyser and the node tests first.
2. If it is badly broken, either repair it or `git checkout -- POC; git clean -fd POC` (keeps `main` clean) and rebuild from this file.
3. Known gaps and risks in the draft:
   - **CSS is missing for the new elements.** You must add it to `components.css`, `screens.css`, `base.css`, `harness.css` and `caregiver.css`. The classes needing styles are:
     - `.sa-card-icon`
     - `.sa-card-meter`, `.sa-card-meter-fill`
     - `.sa-card[data-state=on|off|idle]`
     - `.sa-icon`
     - `.sa-seg`, `.sa-seg-btn`, `.sa-seg-btn.is-on`
     - `.cl-fusion`, `.cl-fu-row`, `.cl-fu-k`, `.cl-fu-track`, `.cl-fu-fill`, `.cl-fu-tick`
     - `#sa-home-twin`, `.ht-svg`, `.ht-room`, `.ht-wall`, `.ht-furn`, `.ht-lamp`, `.ht-glow`, `.ht-rotor`, `.ht-blade`, `.ht-ac`, `.ht-tv`, `.ht-temp`, `.ht-label`, `.ht-here`
     - `.ht-rotor[data-spin=true]` needs a CSS rotate animation. Its `animation-duration` is set inline by JS.
     - `.sa-scope`, `.sa-scope-canvas` (the canvas needs `width:100%; height:100%; display:block`), and `#sa-errp-scope` (visible only when `#sa-app[data-screen="S5"]`, sensible height about 180px, `order:3` in the stage)
   - `layout.css` references `--ambient-warm`. Make `home-twin.js update()` set `#sa-app[data-glow="warm"|"cool"|"neutral"]`. It does not do this yet.
   - `icons.js` SVG path data was hand-written and not rendered. Check every icon visually. Fix any that are malformed or ugly, with a consistent 28x28 grid and 1.75 stroke.
   - `listbox.js sig()` now includes `meta()` JSON. Confirm cards rebuild when device state changes and that `scrollIntoView` and focus still work.
   - **Verify the `SA.bus.clear()` interaction.** Selftests may call `bus.clear()`, which would drop the `app:ready` / `store:changed` listeners the new modules self-register. If so, add the modules to `BROWSER_INIT` in `js/app.js` instead, and check whether a test asserts the exact `BROWSER_INIT` list.
   - The existing glyph-based `content:` in `components.css` and `screens.css` is still there (`"⚠ "`, `"✓ "`, `"●"`, `"↺ "`, `"⚑ "`). Tests may assert the DOM text, not the CSS `content`. Replace these with SVG or mask icons where it looks better.
   - Verify `oscilloscope.js` against the real data. Run a Node/browser check that decoding does not throw.
     - ErrP: `SA.data.errpReplay.epochs[i].dataB64` is an array with one base64 string. The layout is float32 LE, channel-major 64 x 922. Event sample is 512 and fs is 512. FCz index is 46 and Cz index is 47. The decision window is samples 614-870. `tStarLightSelect` is 0.5507.
     - MI: `SA.data.miReplay.records[i].b64` is 22 x 1000 float32 at fs 250, with channel order from `manifest.channels` (C3=7, Cz=9, C4=11). The class order is `left,right,feet,tongue`.
   - Reference sizes: `listbox.js` is 126 lines, the other new files are 80-250 lines. All are under the cap, but re-check with the lint.

---

## 6. The visual problems we are fixing (from `docs/verification/*.png`)

1. Cards were bare grey-bordered rectangles with no icons or state. Fix: Apple-Home-style tiles with an icon squircle, state dot, micro-meter and a luminous focus halo.
2. The focused card was flat brown (`#2A2410`) with a clunky `[• Focused]` sticker. Fix: warm obsidian surface, specular top rim, `#FFC94D` 6px halo, spring lift, and a refined capsule marker. Keep the `.sa-focus-marker` DOM text.
3. No spatial view of the home. Fix: the Home Twin floor plan.
4. S4: `.cl-trace` was clipped above `#sa-graphs`, and the KG and brain views were crushed side by side at 232x220 with truncated captions and 7.5px scalp labels. Fix: the segmented rail, the fusion meter, and the trace moved into a `<details>` or scroll container.
5. S5: raw monospace debug text (`SYN-error-seed509...`) instead of the real waveform. Fix: the ErrP oscilloscope card (`#sa-errp-scope`). Keep `.sa-result-note` in the DOM, but visually demote it into a quiet disclosure.
6. Caregiver and Harness look like 2014 admin UI (dashed borders, raw selects). Fix: see section 8.

---

## 7. Design system

**Materials, in 4 layers:**
- L0: obsidian canvas `#0B0F14` with a subtle ambient tint (warm when lights are on, cool when AC is on).
- L1: regular glass containers (top bar, rail, bento tiles) using `--glass-regular`, `--glass-blur` and `--rim-specular`.
- L2: opaque AAA controls and cards (`--glass-card`, not translucent).
- L3: thick glass overlays (confirm and caregiver dialogs, `--glass-thick`).

**Rules:**
- `@media (prefers-reduced-transparency: reduce)` falls back to opaque surfaces. This is already in `tokens.css`.
- Radii: cards 22px, panels 18px, inner 12px, pills 999px.
- Type: `--font-ui` (SF Pro, then Segoe UI Variable), display tracking `-0.028em`, titles `-0.018em`, eyebrows 11px uppercase `+0.065em`, `font-variant-numeric: tabular-nums` for all numbers. Patient-facing text stays at or above the README sizes (card title 28px, subtitle 20px, caption 22px).
- Motion: `--ease-spring: cubic-bezier(0.22,1,0.36,1)`, `--dur-focus: 210ms`. Everything is disabled under `[data-reduced-motion="true"]` (`base.css` already zeroes durations).
- Semantic colours always pair with a shape or text label. Never rely on colour alone.
- Accessibility: focus ring `#FFC94D` 6px must remain obvious. Contrast is AAA for text.

---

## 8. Ordered job list

Run the analyser after each phase and fix before moving on.

**Phase 1 - Foundation (CSS).**
- Finish `base.css`: antialiasing, `-webkit-font-smoothing`, thin scrollbars, `h1-h3` tracking, `::selection`.
- Rewrite `harness.css` as a macOS-style instrument dock:
  - Keep the DOM order of `#hz-next #hz-prev #hz-select #hz-back`.
  - Style them as tactile pads with keycap hints via `::after` on the buttons or `data-key`.
  - Separate the ErrP group from the decoder select.
  - Custom select and range styling.
  - Replace the dashed brown border with a glass hairline.
- Confirm `ui/contrast-tokens` passes.

**Phase 2 - Icons and tactile cards.**
- Review and fix `icons.js` visually.
- Write `components.css` rules for the card anatomy:
  - Use flex with `order` so the icon tile appears first. DOM order of existing children must not change.
  - Tinted icon squircle with `data-state` colours: on is warm or green, off is muted.
  - `.sa-card-meter` fill uses `--focus-ring` or `--info`, with a width transition.
  - Focused state: `--glass-card-focus`, `--rim-focus-glow`, `scale(var(--focus-scale))` with `--ease-spring`, and the 6px `#FFC94D` outline. A halo alone is not enough, because the outline is what selftests and users rely on.
  - Restyle `.sa-focus-marker`, `.sa-badge`, `#sa-alert`, `#sa-status`, `#sa-observation`, the dialog (thick glass), and the radar dots.
- Verify selftests `ui/readme-strings`, `ui/canonical-journey` and `ui/rollback-journey` pass.

**Phase 3 - Home Twin.**
- Style the SVG classes. Set `#sa-app[data-glow]` from `update()`.
- Layout: a glass strip of about 108-128px at the top of `#sa-stage`, compact on viewports under 720px high.
- Behaviours:
  - Light cones scale with brightness.
  - Fan rotor spins at 4s, 2.2s or 1.1s for low, medium and high, and is static when off or reduced-motion.
  - The AC shows a cool aura and temperature. It turns amber when the setpoint is under 18 or over 30.
  - The TV glows when on.
  - The active room is outlined with "YOU ARE HERE".
- S5 is the money shot. The light turns on, then snaps off when the rollback fires.
- Hide or shrink it on S1 if it adds no value, or keep it consistent across screens. Choose whichever looks better and note the choice in the commit message.

**Phase 4 - Oscilloscope.**
- Style `.sa-scope` and `#sa-errp-scope` (S5 only).
- Test both modes in a real browser, scripted and replay.
- Check all of these:
  - HiDPI sharpness.
  - Resize handling.
  - `reduced-motion` shows the full trace immediately.
  - Axis labels are legible (at least 11px).
  - The q gauge versus the `t*` tick.
  - The trough label reads about -8.4 uV for the exemplar error epoch.

**Phase 5 - Rail, graphs, caregiver.**
- Style `.sa-seg`: an iOS segmented control with a sliding or filled selected pill. The buttons stay `tabindex="-1"`.
- Style the fusion meter with ticks at 0.50, 0.75 and 0.85. Label them, for example with a small caption under the ticks via CSS.
- Wrap or contain `#cl-trace` and `#cl-decode` so they never clip (`max-height` plus `overflow:auto`).
- Polish `brain-graph-view.js` (307 lines) and `kg/kg-view.js` (206 lines):
  - Larger legible electrode labels, 10px or more, with the `.bv-key` rings glowing for FCz and Cz.
  - Curved Bezier KG edges and pill-shaped nodes.
  - Both files stay under 450 lines. Do not remove any `.bv-*` nodes.
- Caregiver (`caregiver.css`, `audit-view.js`, plus `queue.js` and the other caregiver files):
  - Replace the dashed banner with a glass supervision bar. Keep the exact `#cv-banner` text.
  - Style the approval card with a visual thermometer delta (24 C to 16 C against the 18 C line) and tactile Approve and Reject capsules. Keep `button.cv-approve[data-approval-id]`, `.sa-bracketed` and the exact button text.
  - Add a hash-chain ribbon above `#cv-audit-list` (linked pills). `#cv-tamper` visibly breaks a link. Keep `#cv-audit-badge`, `#cv-verify` and the `.is-broken` row behaviour.
- Analyser target: Craft Maturity 8/8.

**Phase 6 - Visual QA.**
- Capture 1366x768 and 1920x1080 screenshots of S1, S2, S4 (canonical), S5 (observing and rollback) and the Caregiver dashboard. Use `research/scripts/screenshots.py` if present, or headless Edge or Chrome.
- Look at every screenshot.
- Check all of these:
  - Nothing clipped.
  - No overlapping text.
  - Focus ring clearly visible.
  - Glass never sits on glass.
  - Overall finish at Apple level.
- Also test at 1280x720, and check that the narrow tier (under 1280 wide) still works.
- Replace the old PNGs in `docs/verification/` only if the user wants that.

---

## 9. Definition of done

- The analyser shows Gates A-E PASS and a Craft score of 8/8.
- `node research/tests/js/run_node.js` passes (57 unit and 54 KG tests), lint is clean, and the in-page selftest reports 71/71 with 0 console errors.
- `python -m pytest research/tests -q` passes.
- Fresh screenshots have been visually reviewed with zero clipping.
- Work is committed in small, logical commits on `main`, then pushed so CI (5 gates) is green.
  - The commit author config is already set on this repo. Do not rewrite history.
  - Do not push without telling the user.

---

## 10. Things NOT to do

- Do not touch `navigator.js`, `sparql.js`, `POC/js/data/*.js`, `js/eeg`, `js/errp`, `js/policy`, `js/safety` or `js/kg/{resolver,mirror}.js`.
- Do not edit the generated replay data.
- Do not add dependencies, a bundler, web fonts or images fetched from the network.
- Do not change any user-visible string that a test asserts.
- Do not make decorative widgets. If it moves or changes colour, it reflects real state.

---

## 11. Handy facts

- Device state: `SA.store.get('devices')` gives:
  - `BedroomCeilingLight`, `BedsideLamp`, `LivingRoomLight`: `{power, brightness 25|50|75|100}`.
  - `CeilingFan`: `{power, speed low|medium|high|null}`.
  - `AirConditioner`: `{power, setpoint 16..32, mode}`.
  - `SmartTV`: `{power on|off|standby, channel, volume}`.
- Context: `context.activeRoom` is `MasterBedroom` or `LivingRoom`.
- Screen item ids: S1 `visual|audio`; S2 `lights|fans|ac|tv|presets`; light fixtures use device ids; level ids `b25 b50 b75 b100`; fan `off|low|medium|high|back`; AC `power tempUp tempDown modeCool modeFan modeDry`; TV `power chUp chDown volUp volDown`; presets `NightMode AllLightsOff CoolingMode WatchTV`.
- `render.js` re-renders on `store:changed`, batched with rAF.
- The listbox is rebuilt only when its signature changes, so decorate cards in `buildCard`.
- Keyboard and tokens come from `js/input/*`. The harness buttons feed tokens.

---

## 12. Reference

- Design master plan, with rationale and diagrams: `C:\Users\USER\.gemini\antigravity\brain\bbbe93d1-8885-4764-bc99-f530bf0acbf5\silentassist_frontend_master_plan.md`
- Analyser: `C:\Users\USER\.gemini\antigravity\brain\bbbe93d1-8885-4764-bc99-f530bf0acbf5\scratch\frontend_analyser.py`
- Reference screenshots: `docs/verification/` (`s2-hub-1366x768.png`, `s4-coglign-canonical-1366x768.png`, `s5-rollback-1366x768.png`, `dashboard-pending-1366x768.png`)
