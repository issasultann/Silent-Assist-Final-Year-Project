# SilentAssist: Interactive FYP-I Web Prototype (POC)

**Project:** SilentAssist — Adaptive EEG-Based Assistive Home & Cognitive Support System  
**Institution:** FAST-NUCES Islamabad, Department of AI & Data Science  
**Supervisor:** Dr. Adil Majeed  
**Team:** Ali Farqaleet, Abdul Haseeb, Issa Sultan  

**Live demo:** https://silentassist-production-0447147b.up.railway.app  
Runs entirely in the browser (models included); press `H` for keys. Offline: open `POC/index.html` directly.

---

## 1. Prototype Overview

This is a proposal-stage, functional interactive prototype demonstrating how a patient with severe motor impairment (ALS, tetraplegia, SCI) can navigate a simulated smart-home environment using **four discrete motor-imagery (MI) EEG tokens**, backed by **CogLign Knowledge Graph disambiguation** and **closed-loop Error-Related Potential (ErrP) rollback**.

> [!NOTE]
> All EEG signals and classification confidences in this prototype are **simulated** via the embedded operator harness and keyboard shortcuts. The interface intentionally does not require mouse clicks for assistive navigation.

---

## 2. Fixed 4-Token Motor-Imagery Command Vocabulary

| Motor Imagery Class | Navigation Role | Keyboard Shortcuts | Operator Simulation Button |
| :--- | :--- | :--- | :--- |
| **Right Hand** | **NEXT** (Cycle forward through cards) | `→` / `D` | `[Right Hand ► Next]` |
| **Left Hand** | **PREVIOUS** (Cycle backward through cards) | `←` / `A` | `[Left Hand ◄ Previous]` |
| **Both Feet** | **SELECT / CONFIRM** (Commit action or enter menu) | `Enter` / `Space` / `S` | `[Both Feet ✓ Select]` |
| **Tongue** | **BACK / CANCEL** (Ascend menu hierarchy / abort) | `Esc` / `Backspace` / `W` | `[Tongue ✕ Back]` |

---

## 3. Screen Walkthrough & Evaluation Script

### Screen 1 — Mode Selection
- **Visual Navigation:** Large accessible cards, high-contrast active focus outlines, zero ocular strain.
- **Audio-Assisted Navigation:** Spoken auditory announcements (Web Speech API) for focused devices and action verifications.
- **Status Pills:** `EEG: Simulation Mode` • `Environment: Smart-Home Simulator`.

### Screen 2 — Assistive Home Hub
- 5 large selectable category cards:
  1. **Lights** (1 Active of 3)
  2. **Fans** (Ceiling Fan: OFF)
  3. **Air Conditioner** (24°C • Cool Mode)
  4. **TV & Media** (Smart TV: Standby)
  5. **Presets** (4 Multi-Device Semantic Routines)

### Screen 3 — Lights Fixtures
- Fixtures:
  1. **Bedroom Ceiling Light** (OFF)
  2. **Bedside Lamp** (OFF)
  3. **Living Room Light** (ON)

### Screen 4 — Action Selection & Context Reasoning Panel
- Actions: **Turn On**, **Turn Off**, **Adjust Brightness**, **Back**.
- **CogLign Context-Resolution Panel:**
  - *Decoded Intent:* `Turn On Light`
  - *Spatial Context:* `Master Bedroom (Active User Room)`
  - *Resolved Entity:* `:BedroomCeilingLight`
  - *SPARQL Match:* Score 0.94
  - *Confidence Telemetry:* Neural MI (92%), Semantic Context (89%), Risk Tier (Low: Autonomic).
  - *Policy Decision:* **EXECUTE** (or **CONFIRM** if medium confidence, **REJECT** if low, **CAREGIVER APPROVAL** if high-risk).

### Screen 5 — Action Result & Post-Action EEG Observation
- Animated state transition: `Bedroom Ceiling Light: OFF ➔ ON`.
- Enters `“Observing post-action EEG...”` with radar monitoring on electrodes `FCz` and `Cz`.
- **Success Path:** Click `[No ErrP]` in the operator panel:
  - Displays `No Error Detected • Action Confirmed`.
  - State remains `ON`.
  - Adds verified event to Caregiver Audit Log.
- **Correction Path (Rollback):** Click `[Simulate ErrP]` in the operator panel:
  - Displays `Possible Error Detected • ErrP Deflection at FCz (-8.4 µV)`.
  - Automatically restores previous state: `ON ➔ OFF`.
  - Displays `Action Rolled Back`.
  - Presents semantic disambiguation alternative: **Bedside Lamp** with `[Retry]` or `[Return to Home]` options!

### Screen 6 — Semantic Presets
- Pre-configured multi-device routines navigated with the standard 4 tokens:
  - **Night Mode**
  - **All Lights Off**
  - **Cooling Mode**
  - **Watch TV**

### Caregiver Supervision Dashboard
- Accessible via the top bar switch (`Caregiver Dashboard`) or `C` key.
- Live-synchronized appliance shadow table.
- Telemetry gauges (Neural confidence, semantic score, ErrP health).
- **High-Risk Action Approval Queue:** Interactive example of Caregiver Authorization for thermal hazard with `[Approve]` and `[Reject]` controls.
- Tamper-evident chronological audit log.

---

## 4. How to Run

1. Open `POC/index.html` in Google Chrome, Microsoft Edge, or any modern web browser.
2. No installation or Node.js server required (pure static web technologies).
3. Use the keyboard shortcuts (`A`/`D` to navigate, `Space`/`Enter` to select, `Esc` to go back) to test the hands-free navigation experience.
