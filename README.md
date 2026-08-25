5# SilentAssist: Interactive FYP-I Web Prototype (POC)

**Project:** SilentAssist — Adaptive EEG-Based Assistive Home & Cognitive Support System  
**Institution:** FAST-NUCES Islamabad, Department of AI & Data Science  
**Supervisor:** Dr. Adil Majeed  
**Team:** Ali Farqaleet, Abdul Haseeb, Issa Sultan  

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
