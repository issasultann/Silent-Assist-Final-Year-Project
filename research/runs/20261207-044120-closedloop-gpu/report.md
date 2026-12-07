# SilentAssist-CL closed-loop evaluation (SIMULATION)

Run `20261207-044120-closedloop-gpu`. Config: `configs/closedloop.yaml` (pre-registered). Values are floored.
Decoder posteriors are real BCI IV-2a session-E outputs; ErrP TPR/FPR are real BNCI 013-2015 cross-session rates; the user, goals and the MI-ErrP subject pairing are simulated.

## Decoders (session E, single trial, argmax; temperature fitted on session-T CV fold 0)

| Decoder | T | T-CV acc | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ATC-dual SFE-GAT+ (GPU) | 0.904 | 76.85 | 90.62 | 61.11 | 92.36 | 76.04 | 69.79 | 62.84 | 93.05 | 86.11 | 87.15 | **79.89** |
| ATCNet (GPU) | 1.225 | 75.77 | 89.93 | 60.06 | 91.66 | 78.12 | 68.40 | 61.80 | 93.75 | 88.88 | 86.45 | **79.89** |
| Hybrid GPU (ATC-dual + FB-TS) | 0.586 | 78.85 | 89.58 | 60.06 | 92.36 | 73.26 | 71.52 | 61.80 | 94.44 | 89.23 | 87.50 | **79.97** |

## ErrP operating points (BNCI 013-2015, S1-fitted threshold, scored on S2)

| ErrP subject | TPR | FPR | S2 AUC |
|---|---|---|---|
| S01 | 0.761 | 0.114 | 0.890 |
| S02 | 0.744 | 0.211 | 0.847 |
| S03 | 0.685 | 0.109 | 0.868 |
| S04 | 0.509 | 0.262 | 0.669 |
| S05 | 0.533 | 0.303 | 0.693 |
| S06 | 0.761 | 0.469 | 0.714 |

## 1. Prequential ErrP-gated bias adaptation on session E (eta = 0.05; mean over 6 ErrP pairings)

Single-trial accuracy, scored before each update, in the recorded trial order.

| Decoder | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | none | ErrP-gated | oracle labels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ATC-dual SFE-GAT+ (GPU) | 91.20 | 59.83 | 92.36 | 75.40 | 71.23 | 64.23 | 94.73 | 86.16 | 87.67 | 79.89 | **80.31** | 80.13 |
| ATCNet (GPU) | 90.39 | 61.22 | 91.43 | 79.80 | 72.39 | 61.92 | 93.75 | 89.00 | 86.92 | 79.89 | **80.76** | 81.09 |
| Hybrid GPU (ATC-dual + FB-TS) | 90.33 | 59.72 | 92.12 | 73.32 | 72.39 | 61.34 | 94.15 | 88.94 | 87.44 | 79.97 | **79.97** | 79.70 |

Sensitivity to eta (ErrP-gated mean accuracy):

| Decoder | eta=0.05 | eta=0.02 | eta=0.1 |
|---|---|---|---|
| ATC-dual SFE-GAT+ (GPU) | 80.31 | 80.07 | 80.45 |
| ATCNet (GPU) | 80.76 | 80.58 | 80.90 |
| Hybrid GPU (ATC-dual + FB-TS) | 79.97 | 79.86 | 79.75 |

## 2. Closed-loop simulation, lambda = 0.0 (share of goals the KG habit model cannot predict)

### ATC-dual SFE-GAT+ (GPU)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 80.90 | 19.09 | 97.18 | 8.62 | 38.79 | 1.66 | 5.63 | 94.86 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 86.90 | 13.09 | 99.19 | 6.56 | 29.55 | 2.08 | 6.00 | 94.64 | 0.00 |
| C2 + KG goal prior | 89.08 | 10.91 | 99.33 | 6.16 | 27.76 | 2.19 | 7.39 | 93.71 | 0.00 |
| C3 Decoder + ErrP rollback | 61.19 | 6.44 | 97.52 | 9.91 | 54.50 | 1.17 | 1.92 | 98.09 | 34.93 |
| C4 Decoder + ErrP rollback + 2nd-best | 68.36 | 14.06 | 96.60 | 9.79 | 57.29 | 1.12 | 6.07 | 94.25 | 33.82 |
| C5 Full SilentAssist-CL (KG + ErrP) | 72.91 | 10.56 | 98.39 | 8.22 | 47.74 | 1.33 | 6.04 | 94.41 | 34.76 |

### ATCNet (GPU)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 81.44 | 18.55 | 96.87 | 8.59 | 38.66 | 1.72 | 6.37 | 94.30 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 86.98 | 13.01 | 99.49 | 6.73 | 30.32 | 2.08 | 5.62 | 95.02 | 0.00 |
| C2 + KG goal prior | 88.93 | 11.06 | 99.13 | 6.33 | 28.50 | 2.17 | 6.38 | 94.47 | 0.00 |
| C3 Decoder + ErrP rollback | 61.29 | 6.37 | 97.10 | 10.06 | 55.37 | 1.18 | 2.43 | 97.62 | 34.04 |
| C4 Decoder + ErrP rollback + 2nd-best | 68.11 | 14.03 | 96.00 | 9.94 | 58.21 | 1.13 | 5.26 | 94.87 | 32.81 |
| C5 Full SilentAssist-CL (KG + ErrP) | 72.61 | 10.76 | 98.68 | 8.31 | 48.26 | 1.32 | 6.33 | 94.12 | 34.37 |

### Hybrid GPU (ATC-dual + FB-TS)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 80.43 | 19.56 | 96.74 | 8.75 | 39.41 | 1.64 | 6.48 | 94.17 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 86.69 | 13.30 | 99.29 | 6.66 | 30.00 | 2.06 | 6.46 | 94.37 | 0.00 |
| C2 + KG goal prior | 89.19 | 10.80 | 99.14 | 6.23 | 28.05 | 2.17 | 7.27 | 93.70 | 0.00 |
| C3 Decoder + ErrP rollback | 60.83 | 6.64 | 97.20 | 10.04 | 55.26 | 1.16 | 2.34 | 97.68 | 33.50 |
| C4 Decoder + ErrP rollback + 2nd-best | 67.78 | 14.37 | 96.07 | 9.95 | 58.25 | 1.10 | 5.96 | 94.28 | 32.82 |
| C5 Full SilentAssist-CL (KG + ErrP) | 72.91 | 10.54 | 98.34 | 8.32 | 48.29 | 1.31 | 6.18 | 94.27 | 33.87 |


## 2. Closed-loop simulation, lambda = 0.5 (share of goals the KG habit model cannot predict)

### ATC-dual SFE-GAT+ (GPU)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 80.77 | 19.22 | 96.94 | 8.86 | 39.88 | 1.64 | 6.08 | 94.54 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 87.01 | 12.98 | 99.20 | 6.70 | 30.19 | 2.04 | 5.95 | 94.73 | 0.00 |
| C2 + KG goal prior | 88.58 | 11.41 | 98.96 | 6.37 | 28.69 | 2.12 | 8.67 | 92.72 | 0.00 |
| C3 Decoder + ErrP rollback | 60.97 | 6.58 | 97.24 | 10.12 | 55.71 | 1.14 | 2.31 | 97.72 | 34.77 |
| C4 Decoder + ErrP rollback + 2nd-best | 68.39 | 14.20 | 96.39 | 9.77 | 57.18 | 1.11 | 6.62 | 93.71 | 33.05 |
| C5 Full SilentAssist-CL (KG + ErrP) | 72.80 | 10.84 | 98.46 | 8.40 | 48.78 | 1.30 | 6.33 | 94.16 | 34.75 |

### ATCNet (GPU)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 81.27 | 18.72 | 96.51 | 8.85 | 39.85 | 1.68 | 6.56 | 94.13 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 87.02 | 12.97 | 99.19 | 6.85 | 30.82 | 2.04 | 5.92 | 94.84 | 0.00 |
| C2 + KG goal prior | 88.32 | 11.67 | 99.00 | 6.59 | 29.66 | 2.09 | 6.98 | 94.05 | 0.00 |
| C3 Decoder + ErrP rollback | 61.06 | 6.44 | 96.51 | 10.30 | 56.66 | 1.15 | 2.39 | 97.60 | 34.40 |
| C4 Decoder + ErrP rollback + 2nd-best | 67.94 | 14.38 | 96.16 | 10.14 | 59.38 | 1.10 | 5.85 | 94.36 | 31.42 |
| C5 Full SilentAssist-CL (KG + ErrP) | 72.54 | 10.97 | 98.56 | 8.45 | 49.11 | 1.29 | 6.28 | 94.14 | 33.99 |

### Hybrid GPU (ATC-dual + FB-TS)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 80.25 | 19.74 | 96.52 | 8.97 | 40.39 | 1.61 | 6.84 | 93.88 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 86.80 | 13.19 | 99.23 | 6.79 | 30.58 | 2.03 | 6.83 | 94.15 | 0.00 |
| C2 + KG goal prior | 88.35 | 11.64 | 98.93 | 6.50 | 29.26 | 2.09 | 8.86 | 92.67 | 0.00 |
| C3 Decoder + ErrP rollback | 60.65 | 6.61 | 97.22 | 10.24 | 56.34 | 1.14 | 2.50 | 97.54 | 34.38 |
| C4 Decoder + ErrP rollback + 2nd-best | 67.73 | 14.55 | 96.04 | 10.15 | 59.41 | 1.07 | 6.66 | 93.61 | 32.49 |
| C5 Full SilentAssist-CL (KG + ErrP) | 72.69 | 10.93 | 98.35 | 8.53 | 49.53 | 1.28 | 5.91 | 94.46 | 34.09 |


## 2. Closed-loop simulation, lambda = 1.0 (share of goals the KG habit model cannot predict)

### ATC-dual SFE-GAT+ (GPU)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 80.63 | 19.36 | 96.68 | 9.00 | 40.54 | 1.61 | 6.57 | 94.07 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 86.96 | 13.03 | 99.25 | 6.79 | 30.56 | 2.02 | 6.12 | 94.59 | 0.00 |
| C2 + KG goal prior | 88.16 | 11.83 | 99.00 | 6.51 | 29.33 | 2.08 | 9.44 | 92.27 | 0.00 |
| C3 Decoder + ErrP rollback | 61.00 | 6.59 | 97.17 | 10.27 | 56.50 | 1.13 | 2.45 | 97.59 | 33.37 |
| C4 Decoder + ErrP rollback + 2nd-best | 68.31 | 14.14 | 96.39 | 10.07 | 58.94 | 1.08 | 6.34 | 94.00 | 32.91 |
| C5 Full SilentAssist-CL (KG + ErrP) | 72.53 | 10.94 | 98.13 | 8.61 | 50.04 | 1.27 | 7.02 | 93.54 | 33.53 |

### ATCNet (GPU)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 81.13 | 18.86 | 96.62 | 8.97 | 40.40 | 1.66 | 6.73 | 94.05 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 86.91 | 13.08 | 99.40 | 6.98 | 31.41 | 2.01 | 5.99 | 94.84 | 0.00 |
| C2 + KG goal prior | 88.12 | 11.87 | 99.02 | 6.68 | 30.06 | 2.06 | 7.16 | 93.93 | 0.00 |
| C3 Decoder + ErrP rollback | 61.01 | 6.52 | 96.51 | 10.37 | 57.07 | 1.14 | 2.55 | 97.48 | 33.79 |
| C4 Decoder + ErrP rollback + 2nd-best | 67.73 | 14.40 | 95.63 | 10.29 | 60.26 | 1.08 | 5.80 | 94.33 | 33.45 |
| C5 Full SilentAssist-CL (KG + ErrP) | 72.27 | 11.23 | 98.28 | 8.64 | 50.21 | 1.26 | 6.70 | 93.78 | 33.12 |

### Hybrid GPU (ATC-dual + FB-TS)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 80.12 | 19.87 | 96.41 | 9.18 | 41.34 | 1.59 | 7.12 | 93.65 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 86.75 | 13.24 | 99.30 | 6.91 | 31.11 | 2.00 | 6.97 | 94.05 | 0.00 |
| C2 + KG goal prior | 88.11 | 11.88 | 98.81 | 6.56 | 29.54 | 2.07 | 9.25 | 92.41 | 0.00 |
| C3 Decoder + ErrP rollback | 60.56 | 6.67 | 97.12 | 10.45 | 57.48 | 1.12 | 2.77 | 97.33 | 34.50 |
| C4 Decoder + ErrP rollback + 2nd-best | 67.46 | 14.72 | 95.67 | 10.35 | 60.64 | 1.05 | 6.80 | 93.42 | 32.59 |
| C5 Full SilentAssist-CL (KG + ErrP) | 72.32 | 11.11 | 98.12 | 8.74 | 50.80 | 1.24 | 6.49 | 93.97 | 35.75 |
