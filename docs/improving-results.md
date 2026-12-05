# Improving the MI decoder: every alternative, what we built, and what came out

**Status:** 2026-12-05. The authors of the base paper have not answered our email, so the replication gap (35.68 % vs the paper's 77.70 % SD) stays unexplained by them. This document lists every route to better results, says which ones we tried and why, and reports the **SFE-GAT+ v2** results exactly as they came out.

**Labels used everywhere:**
- **P0 (paper-literal):** the method as written (docs/replication.md).
- **SFE-GAT+ (ours):** NOT the paper's method. Every deviation is listed in §3.
- **Baseline:** not a graph model; it is reported only as a reference point.

**Rules kept:**
- No selection on session E. Variants are chosen on session-T CV (StratifiedKFold(4, shuffle, rs = 0), fold 0, 72 held-out trials per subject). The rule was fixed in `research/scripts/improve_pipeline.sh` before stage 1 ran.
- Last epoch, fixed budgets, no early stopping.

---

## 1. Why the paper-faithful model is stuck (evidence already on disk)

| Finding | Evidence |
|---|---|
| The data pipeline is sound | TS+LR 66.98 %, FBCSP 62–65 % T→E on our loader (`runs/20261122-040005-sanity-classic`); published FBCSP κ 0.569 ≈ 67.7 % (Ang et al. 2012, doi:10.3389/fnins.2012.00039) |
| The paper's node features cap the result | Its PSD features + shrinkage LDA reach only 51–52 % T→E. Per-channel band power throws away cross-channel covariance, which CSP and Riemannian methods rely on |
| A GNN on those features overfits | Train accuracy 91–100 %, held-out T 28–35 % for every paper-faithful variant (Plan A stage 1/2, `runs/20261118-*`, `runs/20261119-*`) |
| The evolution blocks are inert | The GAE gets no gradient under CE-only loss; eval keep fraction is 1.0 (replication.md §4 iv) |
| No alternative protocol reproduces 77.70 % | `runs/20261122-063600-protocol-*` (pooled CV, oracle epoch on E: 39.66 %) |

**Conclusion:** no hyperparameter tuning of the paper-literal model will close a 42 pp gap. The node features have to change.

---

## 2. All the alternatives (status per route)

| # | Route | What it is | Status | Expected effect / evidence |
|---|---|---|---|---|
| A | Paper-faithful variants | log10, z-score, residual, momentum, V6 recon loss, V7 straight-through, node identity, crops, flatten readout, root weight | **Done (Plan A).** All 28–35 % on T-CV | Hit the ~52 % feature ceiling |
| **B** | **SFE-GAT+ v2: learned graph-filtered band power** | Replace the fixed PSD (Eqs. 6–8) with a learned FIR filter bank → signed graph spatial filter on the PLV graph → log power. The whole SFE-GAT body stays | **Built and running tonight** (§3, §4) | T-CV quick check: A03 80.6 %, A08 76.38 % (old GNN: 47 % / 24 %) |
| C | Euclidean Alignment (EA) | Whiten each session so its mean covariance is I; no labels needed (He & Wu, IEEE TBME 2020, doi:10.1109/TBME.2019.2913914, arXiv:1808.05464) | **Built** (`sfegat/align.py`) and on by default in SFE-GAT+; ablation `plus_noea` | Main tool against session shift and subject shift (LOSO) |
| D | Cropped training + test-crop averaging | Random 4 s crops from 1.5–6 s; test = mean of 3 crops (Schirrmeister et al., Hum. Brain Mapp. 2017, doi:10.1002/hbm.23730) | **Built** | Data augmentation; fights overfitting on 288 trials |
| E | Covariance / tangent-space node features | Node i = row i of the tangent-space covariance per band (puts the TS+LR information into the graph) | Not built (fallback if B fails) | Upper bound ≈ TS+LR (~67 %) unless the GNN adds something |
| F | Differential-entropy node features | DE per band, the common GNN-EEG input (e.g. DGCNN, Song et al., IEEE TAFFC 2018, doi:10.1109/TAFFC.2018.2817622) | Not built | For Gaussian signals DE = ½ log(2πe σ²), so it is just log band power: same ceiling as P0 + log10 (≈ 52 %) |
| G | Pretrain on other subjects, then fine-tune per subject | Start from the LOSO model, fine-tune on the target's session T | **Possible next step** (cheap: about 10 min after LOSO) | Usually the strongest single trick for small per-subject data [not tested here yet] |
| H | Test-time BN adaptation (AdaBN) | Re-estimate BN statistics on unlabeled E (Li et al., Pattern Recognit. 2018, doi:10.1016/j.patcog.2018.03.005) | Not built | Overlaps with EA |
| I | Ensemble with TS+LR | Average the SFE-GAT+ and TS+LR probabilities | Not built; would be labelled "hybrid" | Typically +1–3 pp [unverified here] |
| J | Mixup, segment-recombination, multi-seed ensembles, SWA | Extra regularisers and augmentation | Not built | Small gains; costly on CPU |
| K | Stronger non-graph references | EEGNet (built, as a baseline), EEG-TCNet, ATCNet, EEG-Conformer | EEGNet built; the others are cited only | See the table below |

**Published IV-2a, 4-class, subject-dependent references.** These are reported numbers under each paper's own protocol, not reruns by us.

| Model | Accuracy | Source |
|---|---|---|
| SFE-GAT (base paper) | 77.70 % | Gao, Cao & Ma, *Sensors* 26:1730 (2026), doi:10.3390/s26051730 |
| ATCNet | 85.38 % SD, 70.97 % subject-independent | Altaheri et al., IEEE TII 2022, doi:10.1109/TII.2022.3197419 |
| EEG Conformer | 78.66 % (hold-out) | Song et al., IEEE TNSRE 31:710–719 (2023); https://github.com/eeyhsong/EEG-Conformer |
| PLV-CNNM (graph CNN on PLV) | 75.10 % | Frontiers in Neuroscience 2023, doi:10.3389/fnins.2023.1288433 |
| EEG-TCNet | 77.35 % | Ingolfsson et al., IEEE SMC 2020, arXiv:2006.00622 [not re-verified this session] |
| FBCNet | 76.20 % | Mane et al. 2021, arXiv:2104.01233 [not re-verified this session] |
| FBCSP | κ 0.569 (≈ 67.7 %) | Ang et al. 2012, doi:10.3389/fnins.2012.00039 |

**Caveat:** split choices alone can move IV-2a numbers by more than the gaps between methods (EEG Conformer re-evaluation preprint: https://www.researchsquare.com/article/rs-11264727/v1).

---

## 3. SFE-GAT+ v2: exact definition and every deviation from the paper

Code: `research/sfegat/plus_nets.py`, `plus_train.py`, `align.py`. Config: `research/configs/improve.yaml`. Tests: `research/tests/test_plus.py` (6 pass; 256,780 parameters, hand-checked).

```
raw EEG (22 ch, 1.5–6 s) ─ 4–40 Hz Butterworth(4), zero phase ─ ↓2 (125 Hz) ─ EA (per session)
   │                                                        random 4 s crop (train)
   ▼
TemporalBank   8 learned FIR filters (31 taps), shared by all channels, BN
GraphSpatial   y_i = Σ_{j ∈ N_PLV(i) ∪ {i}} W[f,s,i,j] · x_j     (signed, 2 maps per band, BN)
LogPower       log mean power in 4 one-second segments → node features [22 × 64], LayerNorm, dropout .25
   ▼
── unchanged SFE-GAT body (dense engine, sfegat/dense.py) ──
stem GATv2 → 3 × [GATv2 → ReLU → BN → GAE(GCN enc, inner-product dec) → MC edge mask] → GATv2 → BN → readout → dropout .5 → FC
```

| # | Deviation | Paper | SFE-GAT+ | Why |
|---|---|---|---|---|
| D-1 | Node features | Fixed Butterworth bank + Welch PSD (µV²) | Learned FIR bank + graph spatial filter + log power | Removes the ~52 % feature ceiling (§1) |
| D-2 | Euclidean Alignment | none | per session, unlabeled | Session shift. Transductive on E but label-free; `online:N` variant available |
| D-3 | Window / rate | 2–6 s @ 250 Hz | load 1.5–6 s, 4 s crops @ 125 Hz | Augmentation; CPU budget. MI information is < 40 Hz |
| D-4 | Optimiser | SGD, lr 0.01, wd 1e-3, 500 epochs | AdamW, lr 1e-3, wd 1e-2, cosine, label smoothing 0.1, 100 epochs | Standard for conv front ends |
| D-5 | Readout | mean pool | flatten (keeps electrode identity); mean-pool ablation `plus_mean` | Plan A finding: mean pool cannot tell C3 from C4 |
| D-6 | GATv2 root weight | none | PyG `residual=True` (self term) | Plan A finding: over-smoothing |
| D-7 | GAE recon loss | none (CE only) | variant `plus_recon` (λ = 0.1); chosen only if it wins T-CV | Makes the evolution trainable (V6) |

**Kept exactly as the paper:** the PLV graph (Hilbert, broadband, whole-matrix z-score, τ = 0.3), GATv2 heads 4 × 32, L = 3 evolution blocks with GCN encoder (32-d) + BN + inner-product decoder + Monte Carlo masking (η = 0.5 at eval), and the classifier GATv2 + BN + dropout 0.5 + FC.

---

## 4. Results

(Filled in from `research/runs/*-improve-*` when the overnight pipeline finishes. Every number is copied from those files.)

### 4.1 Classic baselines with and without EA (`runs/20261205-143254-improve-classic`)

**Setup:** 2.5–4.5 s window, OAS covariance, Riemannian tangent space, logistic regression. Fixed in advance: TS uses 8–30 Hz with C = 1; FB-TS uses 8 bands from 4–40 Hz, standardised, C = 0.1. Accuracy in %, floored to 2 decimals.

| Pipeline (SD, T→E) | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| TS+LR | 84.72 | 46.18 | 85.06 | 59.37 | 42.36 | 47.56 | 77.77 | 76.38 | 81.59 | **66.78** (1731/2592) |
| TS+LR + EA | 83.68 | 46.18 | 85.76 | 60.76 | 42.01 | 46.87 | 80.20 | 83.33 | 84.37 | **68.13** (1766/2592) |
| FB-TS+LR | 79.51 | 43.05 | 76.73 | 63.54 | 53.47 | 48.26 | 79.86 | 79.86 | 79.51 | **67.09** (1739/2592) |
| FB-TS+LR + EA | 76.73 | 48.26 | 84.72 | 59.72 | 57.63 | 48.61 | 79.16 | 83.68 | 79.51 | **68.67** (1780/2592) |

Session-T CV fold 0 (72 trials per subject), for comparison with §4.2: TS+LR 66.35 %, TS+LR+EA 66.82 %, FB-TS 66.97 %, FB-TS+EA 65.74 %.

**Reading:**
- Across sessions, EA adds **+1.35 pp** (TS) and **+1.58 pp** (FB-TS). Within one session it changes little, as expected: EA corrects shift *between* sessions.
- The best classic pipeline reaches 68.67 %, still 9 pp below the paper's 77.70 %.

### 4.2 Stage 1: session-T CV selection (`runs/20261205-144050-improve-cv-select`)

**Setup:** fold 0 of StratifiedKFold(4, shuffle, rs = 0), 216 training / 72 held-out trials per subject, seed 0, last epoch. Accuracy in %, floored.

| Variant | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean | Train acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SFE-GAT+ `plus` | 63.88 | 59.72 | 80.55 | 52.77 | 51.38 | 34.72 | 73.61 | 79.16 | 72.22 | **63.11** (409/648) | 100 % |
| SFE-GAT+ `plus_recon` (GAE loss λ = 0.1) | 68.05 | 65.27 | 88.88 | 45.83 | 61.11 | 45.83 | 84.72 | 83.33 | 75.00 | **68.67** (445/648) | 100 % |
| EEGNet + EA (baseline, not a GNN) | 84.72 | 73.61 | 87.50 | 52.77 | 59.72 | 44.44 | 94.44 | 86.11 | 86.11 | **74.38** (482/648) | 97.0 % |
| *ref: TS+LR+EA (§4.1)* | | | | | | | | | | *66.82* | |
| *ref: best paper-faithful GNN (Plan A)* | | | | | | | | | | *≈ 33* | |

**Selected by the pre-registered rule:** `plus_recon`, 68.67 % > 63.11 %.

**Reading:**
- Making the evolution trainable (the GAE reconstruction loss, V6) **adds 5.5 pp**. The graph-evolution machinery helps once it actually receives a gradient.
- Both SFE-GAT+ variants still reach 100 % train accuracy, so the GNN body overfits 216 trials.
- EEGNet (2.2 k parameters vs 257 k) generalises better.
- The next GNN-side lever is to shrink or regularise the body (fewer heads, smaller hidden size, stronger dropout). This is not yet tested.

**Pre-registration, 2026-12-05 15:10, written before any subject-dependent (T → E) SFE-GAT+ result existed (only a 1-epoch LOSO smoke test had touched session E).**

- **Hybrid.** A free check on T-CV fold 0 used the stage-1 `plus` logits (`runs/20261205-144050-improve-cv-select`) and the classic T-CV probabilities (`runs/20261205-143254-improve-classic`).
  - plus alone: 63.11 % (409/648).
  - FB-TS+LR+EA alone: 65.74 % (426/648).
  - **Mean of their class probabilities: 71.75 % (465/648).**
  - plus + TS+LR+EA: 70.52 % (457/648).
- **Fixed rule for the reported hybrid**, labelled *"SFE-GAT+ ⊕ FB-TS (hybrid, ours)"* and never called SFE-GAT+:
  `p = ½ · softmax(SFE-GAT+ logits, averaged over the 3 SD seeds) + ½ · p(FB-TS+LR+EA)`
  - Equal weights, no tuning.
  - SFE-GAT+ here is the variant chosen by the stage-1 rule.
  - The hybrid is reported alongside the pure GNN numbers, never instead of them.
- **Seed ensemble.** For SFE-GAT+ we report both the mean of the 3 seeds and the 3-seed logit-average ensemble, each labelled.
- **Stage 5: LOSO-pretrain + fine-tune** (`scripts/improve_stage5.sh`).
  - Each subject starts from its own LOSO model, trained on the other 8 subjects only. It is then fine-tuned on its own session T: 50 epochs, lr 3e-4, cosine.
  - Headline rule: the SFE-GAT+ SD number is from-scratch or pretrain+FT, whichever has the higher session-T CV fold-0 mean. Both are reported.
  - If pretrain+FT wins, the hybrid rule above uses its 3 seeds.

### 4.3 Stage 2: SD, T → E (reported numbers)

Filled 2026-12-06 from `runs/improve_report.md`, generated by `scripts/improve_report.py --classic runs/20261205-143254-improve-classic`. Accuracy in %, floored.

| Model | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| SFE-GAT paper (reported) | 80.21 | 61.46 | 89.24 | 70.49 | 72.92 | 71.88 | 86.11 | 85.07 | 81.94 | **77.70** |
| `plus_recon` scratch, mean of 3 seeds | 80.90 | 52.19 | 88.65 | 55.09 | 34.25 | 45.60 | 67.70 | 80.20 | 77.43 | 64.67 |
| `plus_recon` scratch, 3-seed ensemble | 84.02 | 51.38 | 91.66 | 58.33 | 40.97 | 48.95 | 68.40 | 81.59 | 78.81 | 67.12 (1740/2592) |
| **`plus_recon` LOSO-pretrain + FT (HEADLINE by the stage-5 rule: ftcv 70.98 > 68.67), mean of 3 seeds** | 84.83 | 52.31 | 89.58 | 53.00 | 29.74 | 51.85 | 79.28 | 79.16 | 78.00 | **66.42** |
| `plus_recon` pretrain+FT, 3-seed ensemble | 85.41 | 52.08 | 88.88 | 52.43 | 29.51 | 51.38 | 79.16 | 80.20 | 77.77 | 66.31 (1719/2592) |
| **SFE-GAT+ ⊕ FB-TS (hybrid, ours; pre-registered, uses the FT seeds)** | 88.19 | 53.47 | 93.40 | 62.50 | 35.41 | 55.20 | 89.23 | 84.02 | 84.37 | **71.75** (1860/2592) |
| scratch ⊕ FB-TS (NOT the pre-registered variant) | 87.84 | 56.94 | 91.31 | 67.01 | 56.59 | 52.77 | 83.33 | 87.50 | 82.29 | 73.95 (1917/2592) |
| EEGNet + EA (baseline, 1 seed) | 84.37 | 59.02 | 92.01 | 65.97 | 57.63 | 52.43 | 87.84 | 86.45 | 86.11 | 74.65 |

- The FT jobs for A07 s2, A08 and A09 were stopped when the laptop slept. They were resumed on 2026-12-06 into `runs/20261206-115649-improve-ft-ftrest7` and `-ftrest89`, with the same config and pretrained LOSO models.
- **Reading.** SFE-GAT+ lifts our pipeline from 35.68 % (P0) to 66.42 %. That is still 11.28 pp below the paper. The pre-registered hybrid reaches 71.75 % and EEGNet+EA 74.65 %, above the paper's own EEGNet row (72.22 %).
- A05 collapses under pretrain+FT (29.74 %).

### 4.4 Stage 3: LOSO (subject-independent)

| Model | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| SFE-GAT paper (reported) | 70.14 | 52.08 | 77.43 | 67.71 | 55.21 | 56.94 | 74.31 | 79.17 | 66.32 | **66.59** |
| `plus_recon` (seed 0, 30 epochs) | 65.62 | 32.29 | 72.56 | 36.45 | 25.34 | 37.15 | 36.80 | 61.80 | 64.58 | 48.07 (1246/2592) |
| EEGNet + EA (seed 0, 60 epochs) | 72.22 | 33.68 | 72.22 | 42.01 | 32.29 | 40.62 | 45.83 | 70.48 | 67.36 | 52.97 (1373/2592) |

### 4.5 Stage 4: ablations

SD, seed 0. These are ablations of `plus`, which has no recon loss; `plus`'s own SD number was not run, so compare with care.

| Variant | Mean |
|---|---|
| `plus_recon` reference (seed 0) | 64.31 |
| `plus_mean` (paper readout) | 63.69 |
| `plus_noea` (no Euclidean Alignment) | **43.05** |

EA is the most important single change, worth about 20 pp. The full set of six ablations on the selected model, with 3 seeds, is in the cloud pipeline (R5), and its results are pending.

### 4.6 Closed loop with KG + ErrP (SilentAssist-CL), 2026-12-06

See **`docs/report/SilentAssist-CL-report.md`** §4.2-4.3 and §6.5-6.6. Code is in `research/closedloop/`, the pre-registered config in `research/configs/closedloop.yaml`, and the runs are `20261206-120900-closedloop-main`, `-121304-closedloop-diagnostics` and `-122132-closedloop-adapt-baselines`. Headline (SIMULATION driven by real posteriors and real ErrP rates; hybrid decoder, λ = 0.5):

| Metric | Open loop | Full closed loop |
|---|---|---|
| Goal success | 85.02 % | 95.80 % |
| Committed token errors | 32.87 % | 13.84 % |
| Wrong home actions per 100 goals | 18.33 | 13.47 |

- With the S01/S03 ErrP detectors the closed loop reaches 98.61 / 98.00 % success.
- ErrP-gated bias adaptation takes the hybrid from 71.75 % to 73.92 % single-trial accuracy (simulated ErrP outcomes).

### 4.7 Calibration-free (LOSO) analyses, 2026-12-06

Pre-registered in `research/configs/loso_boost.yaml` before the run; run `20261206-133528-loso-boost`.

| LOSO decoder | Single-trial accuracy | + ErrP-gated adaptation |
|---|---|---|
| SFE-GAT+ | 48.07 % | 49.65 % |
| EEGNet+EA | 52.97 % | 53.26 % |
| TS+LR+EA (new) | 51.85 % | 52.23 % |
| FB-TS+LR+EA (new) | 44.09 % | 43.85 % |
| Hybrid rule (new) | 46.64 % | 48.11 % |

- None of the three new fixes improves single-trial LOSO accuracy.
- Closed loop (simulation, λ = 0.5): across the five decoders, goal success rises from 33.77-58.37 % (C0) to 78.10-90.41 % (C5).
- Details are in report §6.7. To repeat this on the Kaggle LOSO outputs, run `scripts/loso_boost.py --loso-run <folder> --gnn <BEST> --baselines eegnet atcnet --tag loso-boost-gpu`.

---

## 5. Cloud GPU run (approved by the user 2026-12-05; pre-registered before it ran)

The laptop has an i7-10510U and 16 GB RAM, and its integrated GPU cannot be used by PyTorch. Claude Code stopped the background shells on low RAM at about 15:35. So the user approved a free cloud GPU (Kaggle or Colab) for training only. The bundle and instructions are in `cloud/` (`README-CLOUD.md`); the pipeline is `research/scripts/cloud_pipeline.sh`.

**Rules (copied from the script header, fixed about 16:10 before any of these runs existed):**
- **R1:** select on session T only, StratifiedKFold(4), all 4 folds. Candidates: `plus_recon`, `small_recon` (body 16 × 2 heads), `small_recon_mix` (+ mixup α = 0.2) and `dual_recon` (small graph branch + EEGNet branch, one fused head). EEGNet is a baseline only.
- **R2:** SD T → E, 5 seeds. Report the per-seed mean and the 5-seed ensemble.
- **R3:** LOSO, seed 0.
- **R4:** LOSO-pretrain + fine-tune. The headline number is from-scratch or FT, whichever wins on T-CV.
- **R5:** ablations of the selected model (seeds 0–2), the analogues of the paper's Fig. 4: no evolution (≈ FE-GAT), no recon loss, no EA, mean readout, node-permuted PLV graph (≈ R-GAT), no edges.

**Model sizes** (`tests/test_plus.py`): `plus*` 256,780; `small*` 33,676; `dual_recon` 35,836 parameters. The paper's model has 149,796.

**Smoke checks (CPU, not results):** A03 and A08, fold 0, 40 epochs: `small_recon` 77.08 %, `dual_recon` 78.47 % (2 subjects only).

**Interim local SD (T → E) for `plus_recon`, 4 of 9 subjects, run `20261205-153322-improve-sd-final`** (still running when this was written; the final table comes from `scripts/improve_report.py`):

| Subject | Seeds 0 / 1 / 2 | Paper |
|---|---|---|
| A01 | 80.90 / 78.81 / 82.98 | 80.21 |
| A02 | 52.77 / 51.38 / 52.43 | 61.46 |
| A03 | 90.62 / 87.84 / 87.50 | 89.24 |
| A04 | 56.59 / 52.77 / 55.90 | 70.49 |

- The **evolution blocks now prune edges.** The eval-mode keep fraction goes from about 0.97 to 0.91 over the three blocks, where P0 kept 1.0. These keep fractions came from the earlier code that used the wrong crop (fixed 2026-12-05). They show pruning happens but are not exact.

### 5.1 Version 2 GPU run: calibration-free and few-shot (pre-registered 2026-12-06; script saved 13:57, before any v2 result. Its header says "~14:30", which is wrong; the 1-epoch smoke tests ran at 13:59 and 14:03)

The rules are in `research/scripts/cloud_pipeline_v2.sh`.

| Rule | Content |
|---|---|
| V1 | LOSO with plus_recon (30 epochs), small_recon_mix_long (60), eegnet_long (200) and atcnet_long (200); seeds 0-2; per-seed, mean and 3-seed ensemble all reported |
| V2 | Label-free AdaBN (BatchNorm statistics re-estimated on the held-out subject's unlabelled E) |
| V3 | Few-shot calibration: each LOSO model fine-tuned on k = 5 / 10 / 20 / 72 trials per class of the subject's own T (seeded draw; 50 epochs, lr 3e-4), then tested on E |
| V4 | No selection on E; everything is reported |

- Bundle: `cloud/silentassist_cloud_v2.zip`. Code: `sfegat/plus_train.py` (`few_shot_idx`, `adabn`) and `scripts/improve_results.py` (kind `fs`, flag `--adabn`). Tests: `tests/test_v2.py`.
- Why these models: in v1, EEGNet under-fitted in LOSO (train 69.1 %), while the GNN memorised its training subjects (train 97.3 % at 30 epochs). So v2 trains EEGNet and ATCNet longer and gives the GNN a regularised partner instead.

### 5.2 GPU run (v1 pipeline) results, 2026-12-07 (`research/runs/cloud-v1/runs/`)

- **Run.** Kaggle, 2 × Tesla T4, PyTorch 2.11.0+cu130, Python 3.13.16. 6 Dec 23:40 → 7 Dec 09:04 UTC (9 h 24 min). Every stage finished; `cloud_pipeline.log` ends with `ALL DONE`.
- **Verification before use.** `scripts/verify_cloud_runs.py runs/cloud-v1/runs --expect v1` re-scored all 657 jobs from their saved logits with the local labels: 0 problems, and the job counts match rules R1-R5.
- **R1 selection (4-fold session-T CV, 2592 trials):** `atc_dual_recon` 76.58 % (selected), `small_recon_mix` 70.02, `dual_recon` 68.13, `plus_recon` 68.01, `small_recon` 64.85; baselines ATCNet 76.31, EEGNet 72.26.
- **R4:** from scratch 76.58 % vs LOSO-pretrain + FT 75.50 % on T-CV, so the headline is from scratch.

**R2, SD T → E (floored; `runs/cloud-v1/improve_report_gpu.md`):**

| Model | Mean | vs paper 77.70 |
|---|---|---|
| `atc_dual_recon`, mean of 5 seeds | 75.24 | below |
| `atc_dual_recon`, 5-seed ensemble | **79.89** (2071/2592) | above |
| **`atc_dual_recon` ⊕ FB-TS+EA hybrid (the 2026-12-05 rule; not in the GPU pre-registration)** | **79.97** (2073/2592) | above |
| `atc_dual_recon` pretrain+FT, mean of 5 seeds / hybrid | 74.91 / 77.19 | below |
| ATCNet, mean of 5 seeds / 5-seed ensemble | 76.46 / 79.89 | below / above |
| EEGNet, mean of 5 seeds / 5-seed ensemble | 74.33 / 78.54 | below / above |
| ATCNet ⊕ FB-TS / EEGNet ⊕ FB-TS (same rule, for comparison; not pre-registered) | 80.28 (2081/2592) / 78.35 (2031/2592) | above / above |

- **Statistics vs the paper (post-hoc, `scripts/compare_paper.py` → `runs/cloud-v1/compare_paper.md`):** hybrid +2.27 pp, above on 6/9 subjects, exact Wilcoxon p = 0.250; ensemble +2.19 pp, 6/9, p = 0.301; single model −2.46 pp, 4/9, p = 0.497 (p rounded up). Not significant with 9 subjects.
- **R3 LOSO (seed 0):** `atc_dual_recon` 53.51 %, ATCNet 52.77 %, EEGNet 51.96 % (paper 66.59 %; deficit significant, p = 0.008).
- **R5 ablations (3 seeds; full model seeds 0-2 = 75.30 %):** no evolution 75.02, no recon 74.58, **no EA 66.03**, mean readout 76.01, **permuted graph 72.44**, no graph 76.08. EA matters (−9.27 pp) and a wrong graph hurts (−2.86 pp), but no graph is as good as the right graph: in the dual model the ATCNet branch carries the accuracy.
- **Closed loop with the GPU decoders** (protocol unchanged; `configs/closedloop_gpu.yaml` differs from `closedloop.yaml` only in the decoder list): run `20261207-044120-closedloop-gpu`, diagnostics `20261207-044322-closedloop-diagnostics-gpu`. GPU hybrid, λ = 0.5: C0 96.52 % success / 6.84 wrong actions per 100 goals / 1.61 goals/min; C5 with ErrP detectors S01 and S03: 99.33-99.55 % / 2.22-3.38 / 1.63-1.67.
- **Calibration-free analyses with the GPU LOSO models** (rules L1-L4 unchanged): run `20261207-044410-loso-boost-gpu`. ATC-dual 53.51 % → 55.27 % with ErrP-gated adaptation; closed-loop goal success 44.70-48.21 % (C0) → 85.47-89.34 % (C5).
- **Code changed after the results arrived (no rule or analysis setting changed):** `closedloop/posteriors.py` (GPU decoder names), `configs/closedloop_gpu.yaml` (decoder list only), `scripts/closedloop_diagnostics.py` (`--config`, `--tag`), `scripts/loso_boost.py` (reads nested run folders; names the model), `scripts/make_report_figures.py` (GPU series). New: `scripts/verify_cloud_runs.py`, `scripts/compare_paper.py`.
- **Fact-check corrections (2026-12-07, independent re-computation of every GPU number):** the GPU hybrid is the 2026-12-05 rule applied after the fact, not part of the GPU pre-registration; the same rule gives ATCNet 80.28 %; p-values are now rounded up; Table 1b now shows the unequal budgets (100 vs 300 epochs); with the GPU hybrid the six-detector C5 raises wrong actions for 7 of 9 subjects (the mean falls because A02 and A06 improve a lot); `configs/loso_boost.yaml` was saved at 13:35:24 (its header says ~13:50 by mistake); `scripts/cloud_pipeline_v2.sh` at 13:57:38 (header ~14:30 by mistake). Laptop times are UTC−5; the Kaggle log is UTC.

### 5.3 Second GPU run (v2 pipeline) results, 2026-12-08 (`research/runs/cloud-v2/runs/`)

- **Run.** Kaggle, 2 × Tesla T4, same environment as v1. 7 Dec 20:47 → 8 Dec 04:07 UTC (7 h 19 min; LOSO 6 h 56 min, few-shot 20 min). Every stage finished; `cloud_pipeline_v2.log` ends with `ALL DONE (v2)`. After the notebook finished, Kaggle took about 3 h to save the output; that is Kaggle's own step, not our code.
- **Verification before use.** `scripts/verify_cloud_runs.py runs/cloud-v2/runs --expect v2`: all 540 jobs re-scored from their logits with the local labels (and the AdaBN logits), 0 problems. The checker's expectation for the few-shot folder was corrected from (4 variants, 12 jobs per subject) to (16, 3): the runner stores each (model, k) as its own variant `<model>_k<k>`; the design (432 jobs) is unchanged.
- **Analysis:** `scripts/calibration_v2.py` → run `20261208-023433-calibration-v2` (tables, post-hoc tests, L3 adaptation, L4 closed loop). An independent re-computation (scratchpad script, not in the repo) matched every accuracy and test.

**Session-E accuracy, single model (mean of 3 seeds) / 3-seed ensemble (floored):**

| Calibration | SFE-GAT+ (30 ep.) | small SFE-GAT+ (60 ep., mixup) | EEGNet (200 ep.) | ATCNet (200 ep.) |
|---|---|---|---|---|
| LOSO | 47.94 / 50.11 | 49.47 / 51.81 | 53.06 / 53.20 | 50.97 / 51.54 |
| LOSO + AdaBN | 51.17 / 53.54 | 52.94 / 54.59 | 56.01 / 56.79 | 54.48 / 55.86 |
| k = 5 | 55.96 / 60.37 | 58.10 / 61.34 | 56.44 / 57.79 | 57.36 / 61.57 |
| k = 10 | 59.15 / 63.73 | 59.86 / 63.58 | 58.05 / 58.95 | 61.85 / 65.43 |
| k = 20 | 61.61 / 65.66 | 63.85 / 67.16 | 60.66 / 62.03 | 66.31 / 70.13 |
| k = 72 (all of T) | 68.33 / 70.94 | 70.46 / 73.14 | 67.52 / 68.71 | 75.37 / 77.70 (2014/2592) |

- **Caveats found while analysing (all disclosed in the report, §6.8):** (1) each seed drew its own k trials, so the ensembles at k = 5, 10 and 20 saw 13.94, 25.89 and 43.81 distinct trials per class on average; the single-model rows are the clean k-trial numbers; (2) session T was EA-aligned on all 288 of its trials before the k trials were drawn (`load_session` aligns the whole session, then `few_shot_idx` subsets it); (3) EEGNet under-fits during fine-tuning (training accuracy 74.49 % at k = 72, 62.96 % at k = 5; the others 92-100 %).
- **Against the paper (post-hoc, exact Wilcoxon, p rounded up):** best calibration-free = EEGNet + AdaBN ensemble 56.79 %, −9.80 pp, 3/9 subjects above, p = 0.055. ATCNet k = 20 single 66.31 %: −0.28 pp vs the paper's LOSO (4/9, p = 1.000; not like for like: 80 labelled trials of the new user). ATCNet k = 72 ensemble 77.70 % vs the paper's SD 77.70 %: floored difference −0.01 pp (2014/2592 = 77.7006 % against the paper's per-subject mean 77.7022 %), 6/9, p = 0.653.
- **L3-L4 on the second-run decoders** (`20261208-023433-calibration-v2`; single models, mean over 3 seeds, temperature 1; pre-registered for the no-calibration rows, post-hoc for few-shot; SIMULATION): closed-loop goal success C0 → C5: no calibration 33.41-50.83 % → 79.38-88.60 %; AdaBN 48.45-53.56 → 87.86-91.21; k = 20 71.00-77.89 → 91.36-94.82; k = 72 83.22-89.65 → 93.43-97.81. C5 beats C0 in success and wrong actions for all 24 decoders; C2 (KG without ErrP) raises wrong actions above C0 for all 24. ErrP-gated adaptation: +1.16 to +2.71 pp on plain LOSO, −0.31 to +1.24 pp after AdaBN or calibration.
- **Code changed after the results arrived (no rule or analysis setting changed):** `scripts/verify_cloud_runs.py` (fs-v2 expectation (16, 3)); new `scripts/calibration_v2.py` (with `--report-only`); `scripts/make_report_figures.py` (`--calibration`, Fig. 5); `scripts/build_report.py` (absolute `--src`; reports a PDF that was not rewritten); `tests/test_v2.py` (+1 test; suite: 138 passed, 1 xfailed).
