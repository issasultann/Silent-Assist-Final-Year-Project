# SilentAssist-CL closed-loop evaluation (SIMULATION)

Run `20261206-120900-closedloop-main`. Config: `configs/closedloop.yaml` (pre-registered). Values are floored.
Decoder posteriors are real BCI IV-2a session-E outputs; ErrP TPR/FPR are real BNCI 013-2015 cross-session rates; the user, goals and the MI-ErrP subject pairing are simulated.

## Decoders (session E, single trial, argmax; temperature fitted on session-T CV fold 0)

| Decoder | T | T-CV acc | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FB-TS+LR+EA | 0.808 | 65.74 | 76.73 | 48.26 | 84.72 | 59.72 | 57.63 | 48.61 | 79.16 | 83.68 | 79.51 | **68.67** |
| EEGNet+EA | 0.822 | 74.38 | 84.37 | 59.02 | 92.01 | 65.97 | 57.63 | 52.43 | 87.84 | 86.45 | 86.11 | **74.65** |
| SFE-GAT+ (scratch) | 1.012 | 68.67 | 84.02 | 51.38 | 91.66 | 58.33 | 40.97 | 48.95 | 68.40 | 81.59 | 78.81 | **67.12** |
| SFE-GAT+ (pretrain+FT) | 1.104 | 70.98 | 85.41 | 52.08 | 88.88 | 52.43 | 29.51 | 51.38 | 79.16 | 80.20 | 77.77 | **66.31** |
| Hybrid (SFE-GAT+ FT + FB-TS) | 0.650 | 74.84 | 88.19 | 53.47 | 93.40 | 62.50 | 35.41 | 55.20 | 89.23 | 84.02 | 84.37 | **71.75** |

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
| FB-TS+LR+EA | 77.08 | 48.32 | 84.43 | 59.78 | 56.30 | 47.62 | 78.93 | 82.92 | 79.28 | 68.67 | **68.29** | 68.40 |
| EEGNet+EA | 84.37 | 59.66 | 92.36 | 67.18 | 57.81 | 52.54 | 87.55 | 85.41 | 88.13 | 74.65 | **75.00** | 75.11 |
| SFE-GAT+ (scratch) | 83.96 | 53.87 | 91.43 | 61.57 | 40.50 | 49.65 | 76.04 | 80.84 | 79.28 | 67.12 | **68.57** | 68.71 |
| SFE-GAT+ (pretrain+FT) | 84.83 | 55.09 | 89.75 | 53.93 | 37.32 | 51.33 | 84.02 | 79.97 | 79.05 | 66.31 | **68.37** | 68.90 |
| Hybrid (SFE-GAT+ FT + FB-TS) | 88.25 | 55.09 | 92.47 | 62.61 | 52.60 | 56.01 | 90.56 | 84.31 | 83.39 | 71.75 | **73.92** | 73.95 |

Sensitivity to eta (ErrP-gated mean accuracy):

| Decoder | eta=0.05 | eta=0.02 | eta=0.1 |
|---|---|---|---|
| FB-TS+LR+EA | 68.29 | 68.40 | 68.11 |
| EEGNet+EA | 75.00 | 75.02 | 74.74 |
| SFE-GAT+ (scratch) | 68.57 | 67.86 | 68.69 |
| SFE-GAT+ (pretrain+FT) | 68.37 | 67.51 | 68.82 |
| Hybrid (SFE-GAT+ FT + FB-TS) | 73.92 | 73.32 | 73.82 |

## 2. Closed-loop simulation, lambda = 0.0 (share of goals the KG habit model cannot predict)

### FB-TS+LR+EA

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 67.84 | 32.15 | 87.36 | 12.79 | 57.58 | 1.04 | 18.54 | 82.86 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 76.10 | 23.89 | 96.00 | 8.90 | 40.05 | 1.63 | 20.38 | 84.20 | 0.00 |
| C2 + KG goal prior | 79.47 | 20.52 | 96.00 | 7.83 | 35.24 | 1.78 | 26.31 | 81.83 | 0.00 |
| C3 Decoder + ErrP rollback | 51.31 | 10.85 | 91.22 | 12.93 | 71.15 | 0.86 | 6.25 | 93.41 | 30.96 |
| C4 Decoder + ErrP rollback + 2nd-best | 62.10 | 18.62 | 91.29 | 11.87 | 70.06 | 0.90 | 10.15 | 89.86 | 30.50 |
| C5 Full SilentAssist-CL (KG + ErrP) | 69.77 | 13.02 | 97.00 | 8.98 | 52.39 | 1.21 | 10.25 | 90.89 | 33.87 |

### EEGNet+EA

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 72.94 | 27.05 | 85.77 | 11.60 | 52.23 | 1.37 | 6.28 | 92.97 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 82.00 | 17.99 | 98.20 | 8.04 | 36.21 | 1.84 | 11.50 | 91.02 | 0.00 |
| C2 + KG goal prior | 84.21 | 15.78 | 98.31 | 7.35 | 33.08 | 1.95 | 14.90 | 89.41 | 0.00 |
| C3 Decoder + ErrP rollback | 54.87 | 9.23 | 88.30 | 12.30 | 67.65 | 0.99 | 2.20 | 97.61 | 31.80 |
| C4 Decoder + ErrP rollback + 2nd-best | 64.35 | 16.84 | 91.46 | 11.46 | 67.55 | 0.99 | 5.25 | 94.45 | 31.14 |
| C5 Full SilentAssist-CL (KG + ErrP) | 70.99 | 11.92 | 98.20 | 8.82 | 51.40 | 1.25 | 6.08 | 94.41 | 34.28 |

### SFE-GAT+ (scratch)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 64.28 | 35.71 | 75.87 | 14.99 | 67.48 | 0.96 | 16.17 | 81.31 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 72.51 | 27.48 | 89.03 | 10.81 | 48.66 | 1.45 | 28.89 | 79.53 | 0.00 |
| C2 + KG goal prior | 75.15 | 24.84 | 89.89 | 9.21 | 41.44 | 1.60 | 55.92 | 74.79 | 0.00 |
| C3 Decoder + ErrP rollback | 48.03 | 12.16 | 82.24 | 14.74 | 81.09 | 0.78 | 6.03 | 92.02 | 26.21 |
| C4 Decoder + ErrP rollback + 2nd-best | 59.50 | 20.24 | 85.65 | 13.01 | 77.12 | 0.83 | 10.35 | 88.50 | 30.17 |
| C5 Full SilentAssist-CL (KG + ErrP) | 67.04 | 14.75 | 93.98 | 9.84 | 57.68 | 1.14 | 15.80 | 86.89 | 31.30 |

### SFE-GAT+ (pretrain+FT)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 61.28 | 38.71 | 77.96 | 14.20 | 63.90 | 0.98 | 24.57 | 76.07 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 68.30 | 31.69 | 85.64 | 10.98 | 49.41 | 1.47 | 21.48 | 77.65 | 0.00 |
| C2 + KG goal prior | 71.03 | 28.96 | 86.86 | 9.79 | 44.07 | 1.61 | 33.81 | 74.82 | 0.00 |
| C3 Decoder + ErrP rollback | 46.70 | 12.81 | 82.65 | 14.24 | 78.34 | 0.80 | 11.59 | 85.76 | 26.71 |
| C4 Decoder + ErrP rollback + 2nd-best | 57.95 | 21.13 | 87.07 | 12.60 | 74.80 | 0.85 | 21.72 | 83.78 | 29.32 |
| C5 Full SilentAssist-CL (KG + ErrP) | 63.97 | 16.55 | 91.13 | 10.19 | 60.07 | 1.11 | 24.77 | 83.39 | 30.86 |

### Hybrid (SFE-GAT+ FT + FB-TS)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 67.30 | 32.69 | 85.09 | 12.08 | 54.36 | 1.20 | 18.47 | 82.14 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 74.20 | 25.79 | 89.60 | 9.48 | 42.67 | 1.71 | 14.74 | 83.94 | 0.00 |
| C2 + KG goal prior | 76.96 | 23.03 | 90.82 | 8.36 | 37.63 | 1.83 | 27.79 | 81.20 | 0.00 |
| C3 Decoder + ErrP rollback | 51.33 | 10.80 | 87.68 | 12.60 | 69.31 | 0.92 | 8.75 | 89.78 | 30.37 |
| C4 Decoder + ErrP rollback + 2nd-best | 63.67 | 17.76 | 92.83 | 10.96 | 64.65 | 0.98 | 13.69 | 88.44 | 31.50 |
| C5 Full SilentAssist-CL (KG + ErrP) | 69.41 | 13.28 | 95.72 | 8.95 | 52.29 | 1.22 | 13.17 | 89.34 | 32.77 |


## 2. Closed-loop simulation, lambda = 0.5 (share of goals the KG habit model cannot predict)

### FB-TS+LR+EA

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 67.75 | 32.24 | 86.65 | 12.93 | 58.20 | 1.04 | 19.06 | 82.39 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 76.07 | 23.92 | 95.81 | 9.07 | 40.82 | 1.60 | 21.09 | 84.04 | 0.00 |
| C2 + KG goal prior | 78.41 | 21.58 | 95.66 | 8.19 | 36.89 | 1.70 | 29.46 | 80.21 | 0.00 |
| C3 Decoder + ErrP rollback | 51.11 | 10.79 | 90.96 | 13.09 | 72.01 | 0.85 | 6.45 | 93.20 | 30.23 |
| C4 Decoder + ErrP rollback + 2nd-best | 62.02 | 18.78 | 91.42 | 12.02 | 70.94 | 0.88 | 10.86 | 89.38 | 29.87 |
| C5 Full SilentAssist-CL (KG + ErrP) | 69.11 | 13.58 | 97.05 | 9.24 | 53.95 | 1.17 | 11.24 | 90.16 | 32.57 |

### EEGNet+EA

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 72.72 | 27.27 | 85.00 | 11.85 | 53.36 | 1.34 | 6.37 | 92.86 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 82.29 | 17.70 | 98.11 | 8.15 | 36.71 | 1.82 | 11.35 | 91.07 | 0.00 |
| C2 + KG goal prior | 83.52 | 16.47 | 97.75 | 7.66 | 34.47 | 1.89 | 16.32 | 89.06 | 0.00 |
| C3 Decoder + ErrP rollback | 54.73 | 9.23 | 87.70 | 12.65 | 69.58 | 0.97 | 2.48 | 97.04 | 29.54 |
| C4 Decoder + ErrP rollback + 2nd-best | 64.16 | 17.07 | 91.55 | 11.62 | 68.46 | 0.97 | 5.33 | 94.39 | 32.37 |
| C5 Full SilentAssist-CL (KG + ErrP) | 70.65 | 12.45 | 98.08 | 9.10 | 53.07 | 1.21 | 6.18 | 94.29 | 34.49 |

### SFE-GAT+ (scratch)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 64.17 | 35.82 | 75.12 | 15.14 | 68.16 | 0.95 | 16.55 | 81.20 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 72.58 | 27.41 | 88.43 | 10.91 | 49.12 | 1.44 | 29.00 | 79.14 | 0.00 |
| C2 + KG goal prior | 74.19 | 25.80 | 89.57 | 9.64 | 43.39 | 1.54 | 62.34 | 73.21 | 0.00 |
| C3 Decoder + ErrP rollback | 48.09 | 12.20 | 81.60 | 14.89 | 81.90 | 0.77 | 6.87 | 91.30 | 27.34 |
| C4 Decoder + ErrP rollback + 2nd-best | 59.38 | 20.26 | 85.99 | 13.29 | 78.80 | 0.82 | 10.64 | 88.38 | 29.15 |
| C5 Full SilentAssist-CL (KG + ErrP) | 66.20 | 15.51 | 93.52 | 10.24 | 60.06 | 1.08 | 17.76 | 85.67 | 32.26 |

### SFE-GAT+ (pretrain+FT)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 61.15 | 38.84 | 76.92 | 14.36 | 64.66 | 0.97 | 26.13 | 75.01 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 68.21 | 31.78 | 85.37 | 11.13 | 50.12 | 1.45 | 23.91 | 77.00 | 0.00 |
| C2 + KG goal prior | 70.36 | 29.63 | 86.21 | 10.14 | 45.64 | 1.56 | 34.34 | 74.16 | 0.00 |
| C3 Decoder + ErrP rollback | 46.67 | 12.92 | 82.44 | 14.44 | 79.43 | 0.78 | 11.33 | 85.86 | 27.62 |
| C4 Decoder + ErrP rollback + 2nd-best | 58.02 | 21.28 | 86.38 | 12.75 | 75.72 | 0.83 | 22.23 | 83.01 | 26.84 |
| C5 Full SilentAssist-CL (KG + ErrP) | 63.32 | 17.25 | 90.82 | 10.46 | 61.69 | 1.07 | 26.37 | 82.54 | 29.47 |

### Hybrid (SFE-GAT+ FT + FB-TS)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 67.12 | 32.87 | 85.02 | 12.24 | 55.11 | 1.19 | 18.33 | 82.17 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 74.10 | 25.89 | 89.08 | 9.64 | 43.41 | 1.67 | 16.39 | 83.01 | 0.00 |
| C2 + KG goal prior | 76.14 | 23.85 | 89.78 | 8.80 | 39.61 | 1.77 | 25.58 | 80.31 | 0.00 |
| C3 Decoder + ErrP rollback | 51.22 | 10.82 | 88.11 | 12.72 | 69.98 | 0.91 | 9.41 | 89.57 | 29.93 |
| C4 Decoder + ErrP rollback + 2nd-best | 63.60 | 17.82 | 92.58 | 11.16 | 65.84 | 0.96 | 14.21 | 87.87 | 30.45 |
| C5 Full SilentAssist-CL (KG + ErrP) | 69.06 | 13.84 | 95.80 | 9.26 | 54.12 | 1.18 | 13.47 | 88.88 | 33.19 |


## 2. Closed-loop simulation, lambda = 1.0 (share of goals the KG habit model cannot predict)

### FB-TS+LR+EA

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 67.58 | 32.41 | 86.06 | 13.27 | 59.73 | 1.01 | 19.16 | 82.03 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 75.95 | 24.04 | 95.97 | 9.24 | 41.61 | 1.58 | 21.02 | 84.06 | 0.00 |
| C2 + KG goal prior | 77.97 | 22.02 | 95.95 | 8.50 | 38.28 | 1.67 | 30.37 | 80.26 | 0.00 |
| C3 Decoder + ErrP rollback | 51.12 | 10.86 | 90.26 | 13.43 | 73.91 | 0.82 | 6.87 | 92.70 | 31.18 |
| C4 Decoder + ErrP rollback + 2nd-best | 61.91 | 18.80 | 90.89 | 12.13 | 71.66 | 0.88 | 10.67 | 89.33 | 29.97 |
| C5 Full SilentAssist-CL (KG + ErrP) | 68.89 | 13.68 | 97.00 | 9.49 | 55.51 | 1.15 | 11.84 | 89.63 | 35.22 |

### EEGNet+EA

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 72.74 | 27.25 | 84.89 | 12.02 | 54.09 | 1.33 | 6.25 | 93.33 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 81.97 | 18.02 | 97.84 | 8.28 | 37.27 | 1.81 | 10.03 | 91.78 | 0.00 |
| C2 + KG goal prior | 83.04 | 16.95 | 97.83 | 7.86 | 35.38 | 1.86 | 16.43 | 88.54 | 0.00 |
| C3 Decoder + ErrP rollback | 54.62 | 9.36 | 87.48 | 12.77 | 70.28 | 0.96 | 2.41 | 97.41 | 30.88 |
| C4 Decoder + ErrP rollback + 2nd-best | 64.32 | 16.92 | 90.91 | 11.81 | 69.61 | 0.95 | 5.75 | 93.85 | 31.25 |
| C5 Full SilentAssist-CL (KG + ErrP) | 70.47 | 12.46 | 97.87 | 9.34 | 54.46 | 1.18 | 6.79 | 93.81 | 34.38 |

### SFE-GAT+ (scratch)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 64.15 | 35.84 | 74.27 | 15.29 | 68.83 | 0.94 | 17.22 | 80.19 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 72.55 | 27.44 | 88.10 | 11.08 | 49.87 | 1.42 | 29.53 | 78.86 | 0.00 |
| C2 + KG goal prior | 73.77 | 26.22 | 89.04 | 10.02 | 45.12 | 1.50 | 63.87 | 72.75 | 0.00 |
| C3 Decoder + ErrP rollback | 47.74 | 12.30 | 80.42 | 15.29 | 84.10 | 0.74 | 6.88 | 90.92 | 28.09 |
| C4 Decoder + ErrP rollback + 2nd-best | 59.41 | 20.29 | 85.67 | 13.41 | 79.51 | 0.81 | 10.88 | 88.22 | 27.91 |
| C5 Full SilentAssist-CL (KG + ErrP) | 65.90 | 15.57 | 93.00 | 10.41 | 61.12 | 1.07 | 18.55 | 84.96 | 32.02 |

### SFE-GAT+ (pretrain+FT)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 61.17 | 38.82 | 76.53 | 14.50 | 65.28 | 0.96 | 25.05 | 75.40 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 68.12 | 31.87 | 84.99 | 11.24 | 50.58 | 1.44 | 22.75 | 76.81 | 0.00 |
| C2 + KG goal prior | 69.76 | 30.23 | 86.16 | 10.34 | 46.56 | 1.51 | 37.34 | 73.13 | 0.00 |
| C3 Decoder + ErrP rollback | 46.33 | 13.01 | 80.99 | 14.79 | 81.34 | 0.76 | 10.98 | 85.10 | 27.89 |
| C4 Decoder + ErrP rollback + 2nd-best | 57.99 | 21.10 | 86.34 | 12.85 | 76.29 | 0.83 | 22.47 | 83.22 | 28.03 |
| C5 Full SilentAssist-CL (KG + ErrP) | 63.33 | 17.01 | 91.09 | 10.68 | 63.00 | 1.05 | 26.27 | 82.42 | 31.36 |

### Hybrid (SFE-GAT+ FT + FB-TS)

| Condition | Token acc % | Committed token errors % | Goal success % | MI trials / goal | s / goal | Goals / min | Wrong actions / 100 goals | Action precision % | False rollbacks / 100 |
|---|---|---|---|---|---|---|---|---|---|
| C0 Decoder only (open loop; paper setting) | 67.03 | 32.96 | 84.51 | 12.44 | 56.01 | 1.17 | 19.12 | 81.73 | 0.00 |
| C1 + Bayesian intent inference (no KG) | 74.13 | 25.86 | 89.19 | 9.69 | 43.61 | 1.65 | 17.62 | 82.63 | 0.00 |
| C2 + KG goal prior | 75.75 | 24.24 | 90.16 | 8.85 | 39.83 | 1.72 | 32.46 | 79.52 | 0.00 |
| C3 Decoder + ErrP rollback | 51.01 | 10.96 | 87.15 | 13.14 | 72.31 | 0.88 | 8.39 | 89.98 | 30.93 |
| C4 Decoder + ErrP rollback + 2nd-best | 63.46 | 17.88 | 92.35 | 11.34 | 66.88 | 0.95 | 14.69 | 87.66 | 31.50 |
| C5 Full SilentAssist-CL (KG + ErrP) | 69.02 | 13.71 | 96.11 | 9.33 | 54.58 | 1.17 | 13.37 | 89.07 | 31.53 |
