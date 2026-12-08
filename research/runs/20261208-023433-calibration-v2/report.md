# v2 GPU run: a new user with no or a few labelled calibration trials (scripts/calibration_v2.py)

Runs: `runs/cloud-v2/runs/20261207-204957-improve-loso-v2` and `runs/cloud-v2/runs/20261208-034639-improve-fs-v2`. Accuracies in %, floored to 2 dp; differences are floored signed differences. Single = mean over the 3 seeds (pooled correct / 3 x 2592); ensemble = 3-seed logit mean.

Caveats: (1) each seed drew its own k trials per class, so an ensemble at k < 72 has seen up to 3k distinct trials per class (row 'distinct'); (2) session T was aligned (EA) on all 288 of its trials, unlabelled; (3) AdaBN and the alignment of session E use all of the user's unlabelled E trials.

## Accuracy on session E (single / ensemble)

| Calibration | Minutes of cued trials | Distinct trials per class in the ensemble | SFE-GAT+ (30 ep.) | small SFE-GAT+ (60 ep., mixup) | EEGNet (200 ep.) | ATCNet (200 ep.) |
|---|---|---|---|---|---|---|
| LOSO, no calibration | 0 | 0 | 47.94 / 50.11 | 49.47 / 51.81 | 53.06 / 53.20 | 50.97 / 51.54 |
| LOSO + AdaBN (label-free) | 0 | 0 | 51.17 / 53.54 | 52.94 / 54.59 | 56.01 / 56.79 | 54.48 / 55.86 |
| k = 5 per class | 2.5-2.7 | 13.9 (13.0-14.8) | 55.96 / 60.37 | 58.10 / 61.34 | 56.44 / 57.79 | 57.36 / 61.57 |
| k = 10 per class | 5.0-5.4 | 25.9 (24.0-27.0) | 59.15 / 63.73 | 59.86 / 63.58 | 58.05 / 58.95 | 61.85 / 65.43 |
| k = 20 per class | 10.0-10.7 | 43.8 (41.5-45.0) | 61.61 / 65.66 | 63.85 / 67.16 | 60.66 / 62.03 | 66.31 / 70.13 |
| k = 72 per class (all of T) | 36.0-38.4 | 72.0 (72.0-72.0) | 68.33 / 70.94 | 70.46 / 73.14 | 67.52 / 68.71 | 75.37 / 77.70 |

Per-seed pooled accuracy (single models):

- SFE-GAT+ (30 ep.): loso 48.26/47.26/48.30; adabn 51.85/50.81/50.84; k5 56.28/54.05/57.56; k10 60.33/58.25/58.87; k20 63.38/60.95/60.49; k72 70.48/66.89/67.63
- small SFE-GAT+ (60 ep., mixup): loso 49.34/49.65/49.42; adabn 52.31/51.89/54.62; k5 57.40/57.87/59.02; k10 59.10/60.18/60.30; k20 64.31/64.12/63.11; k72 70.56/71.25/69.56
- EEGNet (200 ep.): loso 51.42/53.85/53.89; adabn 54.39/56.94/56.71; k5 55.05/56.40/57.87; k10 56.98/58.21/58.95; k20 59.99/61.14/60.84; k72 66.97/67.16/68.44
- ATCNet (200 ep.): loso 51.85/50.30/50.77; adabn 55.20/54.20/54.05; k5 57.21/56.05/58.83; k10 60.95/61.84/62.77; k20 65.08/67.36/66.51; k72 75.46/76.00/74.65

## Against the paper (post-hoc tests; LOSO 66.59 for k = 0, SD 77.70 for k = 72; k = 5-20 vs LOSO is context only)

| Model | Form | Reference | Pooled acc. (correct/n) | Wilson 95 % CI | Mean diff. (pp) | Subjects above | Wilcoxon p (exact, n = 9) |
|---|---|---|---|---|---|---|---|
| SFE-GAT+ (30 ep.) | LOSO, no calibration, single | LOSO 66.59 | 47.94 (3728/7776) | 46.02-49.86 | -18.65 | 0/9 | 0.004 |
| SFE-GAT+ (30 ep.) | LOSO, no calibration, ensemble | LOSO 66.59 | 50.11 (1299/2592) | 48.19-52.03 | -16.48 | 1/9 | 0.012 |
| small SFE-GAT+ (60 ep., mixup) | LOSO, no calibration, single | LOSO 66.59 | 49.47 (3847/7776) | 47.55-51.39 | -17.12 | 1/9 | 0.012 |
| small SFE-GAT+ (60 ep., mixup) | LOSO, no calibration, ensemble | LOSO 66.59 | 51.81 (1343/2592) | 49.88-53.73 | -14.78 | 1/9 | 0.012 |
| EEGNet (200 ep.) | LOSO, no calibration, single | LOSO 66.59 | 53.06 (4126/7776) | 51.13-54.97 | -13.53 | 1/9 | 0.012 |
| EEGNet (200 ep.) | LOSO, no calibration, ensemble | LOSO 66.59 | 53.20 (1379/2592) | 51.27-55.11 | -13.39 | 2/9 | 0.020 |
| ATCNet (200 ep.) | LOSO, no calibration, single | LOSO 66.59 | 50.97 (3964/7776) | 49.05-52.89 | -15.62 | 2/9 | 0.020 |
| ATCNet (200 ep.) | LOSO, no calibration, ensemble | LOSO 66.59 | 51.54 (1336/2592) | 49.61-53.46 | -15.05 | 2/9 | 0.028 |
| SFE-GAT+ (30 ep.) | LOSO + AdaBN (label-free), single | LOSO 66.59 | 51.17 (3979/7776) | 49.24-53.09 | -15.42 | 0/9 | 0.004 |
| SFE-GAT+ (30 ep.) | LOSO + AdaBN (label-free), ensemble | LOSO 66.59 | 53.54 (1388/2592) | 51.62-55.46 | -13.05 | 0/9 | 0.004 |
| small SFE-GAT+ (60 ep., mixup) | LOSO + AdaBN (label-free), single | LOSO 66.59 | 52.94 (4117/7776) | 51.02-54.86 | -13.65 | 2/9 | 0.020 |
| small SFE-GAT+ (60 ep., mixup) | LOSO + AdaBN (label-free), ensemble | LOSO 66.59 | 54.59 (1415/2592) | 52.66-56.49 | -12.00 | 2/9 | 0.020 |
| EEGNet (200 ep.) | LOSO + AdaBN (label-free), single | LOSO 66.59 | 56.01 (4356/7776) | 54.10-57.91 | -10.58 | 3/9 | 0.055 |
| EEGNet (200 ep.) | LOSO + AdaBN (label-free), ensemble | LOSO 66.59 | 56.79 (1472/2592) | 54.87-58.68 | -9.80 | 3/9 | 0.055 |
| ATCNet (200 ep.) | LOSO + AdaBN (label-free), single | LOSO 66.59 | 54.48 (4237/7776) | 52.56-56.39 | -12.11 | 2/9 | 0.028 |
| ATCNet (200 ep.) | LOSO + AdaBN (label-free), ensemble | LOSO 66.59 | 55.86 (1448/2592) | 53.94-57.76 | -10.73 | 3/9 | 0.055 |
| SFE-GAT+ (30 ep.) | k = 5 per class, single | LOSO 66.59 | 55.96 (4352/7776) | 54.04-57.86 | -10.63 | 2/9 | 0.040 |
| SFE-GAT+ (30 ep.) | k = 5 per class, ensemble | LOSO 66.59 | 60.37 (1565/2592) | 58.48-62.24 | -6.22 | 3/9 | 0.055 |
| small SFE-GAT+ (60 ep., mixup) | k = 5 per class, single | LOSO 66.59 | 58.10 (4518/7776) | 56.19-59.98 | -8.49 | 3/9 | 0.055 |
| small SFE-GAT+ (60 ep., mixup) | k = 5 per class, ensemble | LOSO 66.59 | 61.34 (1590/2592) | 59.45-63.19 | -5.25 | 3/9 | 0.360 |
| EEGNet (200 ep.) | k = 5 per class, single | LOSO 66.59 | 56.44 (4389/7776) | 54.52-58.34 | -10.15 | 2/9 | 0.040 |
| EEGNet (200 ep.) | k = 5 per class, ensemble | LOSO 66.59 | 57.79 (1498/2592) | 55.88-59.68 | -8.80 | 3/9 | 0.075 |
| ATCNet (200 ep.) | k = 5 per class, single | LOSO 66.59 | 57.36 (4461/7776) | 55.45-59.26 | -9.23 | 2/9 | 0.040 |
| ATCNet (200 ep.) | k = 5 per class, ensemble | LOSO 66.59 | 61.57 (1596/2592) | 59.68-63.42 | -5.02 | 3/9 | 0.204 |
| SFE-GAT+ (30 ep.) | k = 10 per class, single | LOSO 66.59 | 59.15 (4600/7776) | 57.25-61.03 | -7.44 | 3/9 | 0.055 |
| SFE-GAT+ (30 ep.) | k = 10 per class, ensemble | LOSO 66.59 | 63.73 (1652/2592) | 61.86-65.56 | -2.86 | 3/9 | 0.653 |
| small SFE-GAT+ (60 ep., mixup) | k = 10 per class, single | LOSO 66.59 | 59.86 (4655/7776) | 57.96-61.73 | -6.73 | 3/9 | 0.165 |
| small SFE-GAT+ (60 ep., mixup) | k = 10 per class, ensemble | LOSO 66.59 | 63.58 (1648/2592) | 61.70-65.41 | -3.01 | 3/9 | 0.497 |
| EEGNet (200 ep.) | k = 10 per class, single | LOSO 66.59 | 58.05 (4514/7776) | 56.14-59.93 | -8.54 | 3/9 | 0.055 |
| EEGNet (200 ep.) | k = 10 per class, ensemble | LOSO 66.59 | 58.95 (1528/2592) | 57.04-60.82 | -7.64 | 3/9 | 0.075 |
| ATCNet (200 ep.) | k = 10 per class, single | LOSO 66.59 | 61.85 (4810/7776) | 59.97-63.70 | -4.74 | 3/9 | 0.250 |
| ATCNet (200 ep.) | k = 10 per class, ensemble | LOSO 66.59 | 65.43 (1696/2592) | 63.57-67.23 | -1.16 | 4/9 | 0.821 |
| SFE-GAT+ (30 ep.) | k = 20 per class, single | LOSO 66.59 | 61.61 (4791/7776) | 59.72-63.46 | -4.98 | 3/9 | 0.360 |
| SFE-GAT+ (30 ep.) | k = 20 per class, ensemble | LOSO 66.59 | 65.66 (1702/2592) | 63.81-67.46 | -0.93 | 5/9 | 0.911 |
| small SFE-GAT+ (60 ep., mixup) | k = 20 per class, single | LOSO 66.59 | 63.85 (4965/7776) | 61.98-65.67 | -2.74 | 3/9 | 0.426 |
| small SFE-GAT+ (60 ep., mixup) | k = 20 per class, ensemble | LOSO 66.59 | 67.16 (1741/2592) | 65.33-68.94 | 0.57 | 4/9 | 0.911 |
| EEGNet (200 ep.) | k = 20 per class, single | LOSO 66.59 | 60.66 (4717/7776) | 58.76-62.52 | -5.93 | 3/9 | 0.129 |
| EEGNet (200 ep.) | k = 20 per class, ensemble | LOSO 66.59 | 62.03 (1608/2592) | 60.15-63.88 | -4.56 | 3/9 | 0.165 |
| ATCNet (200 ep.) | k = 20 per class, single | LOSO 66.59 | 66.31 (5157/7776) | 64.47-68.11 | -0.28 | 4/9 | 1.000 |
| ATCNet (200 ep.) | k = 20 per class, ensemble | LOSO 66.59 | 70.13 (1818/2592) | 68.34-71.86 | 3.54 | 5/9 | 0.360 |
| SFE-GAT+ (30 ep.) | k = 72 per class (all of T), single | SD 77.70 | 68.33 (5314/7776) | 66.52-70.10 | -9.37 | 2/9 | 0.028 |
| SFE-GAT+ (30 ep.) | k = 72 per class (all of T), ensemble | SD 77.70 | 70.94 (1839/2592) | 69.17-72.66 | -6.76 | 3/9 | 0.165 |
| small SFE-GAT+ (60 ep., mixup) | k = 72 per class (all of T), single | SD 77.70 | 70.46 (5479/7776) | 68.67-72.18 | -7.25 | 3/9 | 0.075 |
| small SFE-GAT+ (60 ep., mixup) | k = 72 per class (all of T), ensemble | SD 77.70 | 73.14 (1896/2592) | 71.40-74.81 | -4.56 | 3/9 | 0.360 |
| EEGNet (200 ep.) | k = 72 per class (all of T), single | SD 77.70 | 67.52 (5251/7776) | 65.70-69.30 | -10.18 | 2/9 | 0.028 |
| EEGNet (200 ep.) | k = 72 per class (all of T), ensemble | SD 77.70 | 68.71 (1781/2592) | 66.89-70.46 | -9.00 | 2/9 | 0.055 |
| ATCNet (200 ep.) | k = 72 per class (all of T), single | SD 77.70 | 75.37 (5861/7776) | 73.67-76.99 | -2.33 | 5/9 | 0.571 |
| ATCNet (200 ep.) | k = 72 per class (all of T), ensemble | SD 77.70 | 77.70 (2014/2592) | 76.05-79.26 | -0.01 | 6/9 | 0.653 |

## Per subject (%)

| Model | Form | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SFE-GAT paper, LOSO | reported | 70.14 | 52.08 | 77.43 | 67.71 | 55.21 | 56.94 | 74.31 | 79.17 | 66.32 | 66.59 |
| SFE-GAT paper, SD | reported | 80.21 | 61.46 | 89.24 | 70.49 | 72.92 | 71.88 | 86.11 | 85.07 | 81.94 | 77.70 |
| SFE-GAT+ (30 ep.) | LOSO, no calibration, single | 65.50 | 30.55 | 75.92 | 37.15 | 29.86 | 36.45 | 37.03 | 62.50 | 56.48 | 47.94 |
| SFE-GAT+ (30 ep.) | LOSO, no calibration, ensemble | 68.75 | 32.63 | 80.20 | 38.19 | 27.43 | 38.54 | 39.93 | 66.66 | 58.68 | 50.11 |
| small SFE-GAT+ (60 ep., mixup) | LOSO, no calibration, single | 68.05 | 30.67 | 80.43 | 39.69 | 33.56 | 36.34 | 37.38 | 65.97 | 53.12 | 49.47 |
| small SFE-GAT+ (60 ep., mixup) | LOSO, no calibration, ensemble | 69.79 | 32.63 | 86.11 | 40.27 | 38.54 | 35.41 | 38.54 | 70.13 | 54.86 | 51.81 |
| EEGNet (200 ep.) | LOSO, no calibration, single | 72.45 | 32.52 | 77.08 | 42.70 | 36.92 | 42.24 | 45.25 | 70.37 | 57.98 | 53.06 |
| EEGNet (200 ep.) | LOSO, no calibration, ensemble | 74.65 | 31.59 | 77.43 | 44.09 | 37.84 | 41.31 | 43.05 | 70.48 | 58.33 | 53.20 |
| ATCNet (200 ep.) | LOSO, no calibration, single | 71.18 | 32.17 | 74.30 | 31.13 | 36.45 | 40.85 | 35.41 | 68.17 | 69.09 | 50.97 |
| ATCNet (200 ep.) | LOSO, no calibration, ensemble | 70.83 | 32.29 | 76.38 | 30.20 | 38.54 | 39.93 | 35.06 | 70.83 | 69.79 | 51.54 |
| SFE-GAT+ (30 ep.) | LOSO + AdaBN (label-free), single | 67.01 | 35.41 | 73.72 | 44.21 | 37.84 | 41.43 | 40.27 | 62.03 | 58.56 | 51.17 |
| SFE-GAT+ (30 ep.) | LOSO + AdaBN (label-free), ensemble | 69.44 | 37.15 | 76.38 | 45.48 | 42.01 | 41.66 | 41.66 | 65.27 | 62.84 | 53.54 |
| small SFE-GAT+ (60 ep., mixup) | LOSO + AdaBN (label-free), single | 70.71 | 37.61 | 79.05 | 45.94 | 38.88 | 38.65 | 42.82 | 66.43 | 56.36 | 52.94 |
| small SFE-GAT+ (60 ep., mixup) | LOSO + AdaBN (label-free), ensemble | 72.22 | 36.11 | 82.98 | 44.44 | 43.05 | 39.93 | 47.56 | 67.70 | 57.29 | 54.59 |
| EEGNet (200 ep.) | LOSO + AdaBN (label-free), single | 76.27 | 32.75 | 79.28 | 46.52 | 40.16 | 42.93 | 49.07 | 70.25 | 66.89 | 56.01 |
| EEGNet (200 ep.) | LOSO + AdaBN (label-free), ensemble | 76.04 | 33.68 | 81.25 | 45.48 | 42.01 | 43.05 | 50.00 | 72.22 | 67.36 | 56.79 |
| ATCNet (200 ep.) | LOSO + AdaBN (label-free), single | 76.73 | 32.52 | 75.00 | 42.01 | 42.12 | 42.36 | 44.67 | 67.93 | 67.01 | 54.48 |
| ATCNet (200 ep.) | LOSO + AdaBN (label-free), ensemble | 79.51 | 32.63 | 77.43 | 43.75 | 45.13 | 42.01 | 47.56 | 67.70 | 67.01 | 55.86 |
| SFE-GAT+ (30 ep.) | k = 5 per class, single | 73.03 | 41.08 | 79.05 | 40.74 | 35.64 | 41.89 | 58.44 | 67.47 | 66.31 | 55.96 |
| SFE-GAT+ (30 ep.) | k = 5 per class, ensemble | 74.65 | 43.40 | 81.59 | 49.30 | 34.72 | 51.04 | 63.88 | 73.61 | 71.18 | 60.37 |
| small SFE-GAT+ (60 ep., mixup) | k = 5 per class, single | 74.07 | 40.04 | 84.49 | 45.13 | 34.25 | 43.75 | 64.00 | 70.37 | 66.78 | 58.10 |
| small SFE-GAT+ (60 ep., mixup) | k = 5 per class, ensemble | 79.86 | 42.36 | 87.84 | 49.30 | 33.33 | 45.48 | 67.01 | 72.91 | 73.95 | 61.34 |
| EEGNet (200 ep.) | k = 5 per class, single | 75.92 | 33.21 | 78.12 | 43.40 | 40.50 | 44.79 | 53.81 | 71.99 | 66.20 | 56.44 |
| EEGNet (200 ep.) | k = 5 per class, ensemble | 77.43 | 34.02 | 82.29 | 45.48 | 40.62 | 45.13 | 54.51 | 72.91 | 67.70 | 57.79 |
| ATCNet (200 ep.) | k = 5 per class, single | 77.08 | 39.81 | 74.18 | 40.27 | 39.12 | 45.71 | 57.06 | 69.44 | 73.61 | 57.36 |
| ATCNet (200 ep.) | k = 5 per class, ensemble | 80.55 | 39.93 | 80.90 | 41.31 | 41.66 | 55.20 | 62.15 | 75.00 | 77.43 | 61.57 |
| SFE-GAT+ (30 ep.) | k = 10 per class, single | 75.11 | 43.75 | 80.90 | 45.02 | 35.64 | 45.13 | 66.55 | 69.32 | 70.94 | 59.15 |
| SFE-GAT+ (30 ep.) | k = 10 per class, ensemble | 78.12 | 46.87 | 87.84 | 49.30 | 39.93 | 50.69 | 71.87 | 73.26 | 75.69 | 63.73 |
| small SFE-GAT+ (60 ep., mixup) | k = 10 per class, single | 77.43 | 41.08 | 85.06 | 50.69 | 33.33 | 41.78 | 68.05 | 72.56 | 68.75 | 59.86 |
| small SFE-GAT+ (60 ep., mixup) | k = 10 per class, ensemble | 81.25 | 44.09 | 90.27 | 51.04 | 38.19 | 45.83 | 71.52 | 76.04 | 73.95 | 63.58 |
| EEGNet (200 ep.) | k = 10 per class, single | 76.04 | 33.56 | 81.25 | 48.95 | 40.62 | 44.90 | 56.94 | 70.37 | 69.79 | 58.05 |
| EEGNet (200 ep.) | k = 10 per class, ensemble | 78.81 | 32.98 | 82.63 | 48.61 | 40.62 | 45.13 | 59.37 | 72.56 | 69.79 | 58.95 |
| ATCNet (200 ep.) | k = 10 per class, single | 79.86 | 41.89 | 80.55 | 47.68 | 39.93 | 45.60 | 70.94 | 70.83 | 79.39 | 61.85 |
| ATCNet (200 ep.) | k = 10 per class, ensemble | 81.94 | 46.18 | 84.72 | 49.30 | 41.66 | 51.38 | 76.73 | 74.65 | 82.29 | 65.43 |
| SFE-GAT+ (30 ep.) | k = 20 per class, single | 77.77 | 45.13 | 83.91 | 49.76 | 35.76 | 43.75 | 70.48 | 73.14 | 74.76 | 61.61 |
| SFE-GAT+ (30 ep.) | k = 20 per class, ensemble | 81.59 | 53.47 | 87.84 | 54.16 | 34.37 | 47.56 | 76.04 | 77.08 | 78.81 | 65.66 |
| small SFE-GAT+ (60 ep., mixup) | k = 20 per class, single | 78.58 | 48.95 | 87.03 | 50.69 | 41.08 | 46.06 | 72.80 | 74.53 | 74.88 | 63.85 |
| small SFE-GAT+ (60 ep., mixup) | k = 20 per class, ensemble | 82.63 | 51.04 | 88.54 | 54.86 | 44.79 | 48.61 | 78.81 | 77.77 | 77.43 | 67.16 |
| EEGNet (200 ep.) | k = 20 per class, single | 78.24 | 35.53 | 84.25 | 51.96 | 41.20 | 46.06 | 62.73 | 73.61 | 72.33 | 60.66 |
| EEGNet (200 ep.) | k = 20 per class, ensemble | 80.20 | 36.11 | 86.80 | 53.12 | 42.70 | 46.52 | 64.58 | 75.34 | 72.91 | 62.03 |
| ATCNet (200 ep.) | k = 20 per class, single | 82.75 | 48.84 | 85.64 | 56.25 | 44.32 | 51.04 | 77.77 | 75.69 | 74.53 | 66.31 |
| ATCNet (200 ep.) | k = 20 per class, ensemble | 86.80 | 53.12 | 88.88 | 58.33 | 48.61 | 55.55 | 82.63 | 78.47 | 78.81 | 70.13 |
| SFE-GAT+ (30 ep.) | k = 72 per class (all of T), single | 83.44 | 55.09 | 89.46 | 59.95 | 35.87 | 53.47 | 79.16 | 79.86 | 78.70 | 68.33 |
| SFE-GAT+ (30 ep.) | k = 72 per class (all of T), ensemble | 84.72 | 55.20 | 91.66 | 63.54 | 35.76 | 57.98 | 82.63 | 83.68 | 83.33 | 70.94 |
| small SFE-GAT+ (60 ep., mixup) | k = 72 per class (all of T), single | 85.18 | 53.93 | 91.20 | 64.23 | 42.70 | 53.58 | 80.78 | 80.43 | 82.06 | 70.46 |
| small SFE-GAT+ (60 ep., mixup) | k = 72 per class (all of T), ensemble | 87.15 | 56.94 | 92.01 | 68.40 | 47.91 | 55.20 | 84.72 | 82.63 | 83.33 | 73.14 |
| EEGNet (200 ep.) | k = 72 per class (all of T), single | 83.33 | 40.85 | 89.58 | 59.83 | 46.52 | 51.73 | 74.42 | 81.71 | 79.74 | 67.52 |
| EEGNet (200 ep.) | k = 72 per class (all of T), ensemble | 86.80 | 40.62 | 91.31 | 60.06 | 47.91 | 53.12 | 76.04 | 81.94 | 80.55 | 68.71 |
| ATCNet (200 ep.) | k = 72 per class (all of T), single | 87.84 | 59.49 | 89.93 | 66.89 | 57.75 | 59.49 | 88.07 | 85.76 | 83.10 | 75.37 |
| ATCNet (200 ep.) | k = 72 per class (all of T), ensemble | 90.27 | 62.15 | 91.66 | 69.79 | 60.06 | 62.50 | 89.23 | 87.50 | 86.11 | 77.70 |

## ErrP-gated bias adaptation (L3; eta = 0.05, simulated ErrP outcomes, temperature 1), single models, mean over 3 seeds: none / ErrP-gated / true labels

| Calibration | SFE-GAT+ (30 ep.) | small SFE-GAT+ (60 ep., mixup) | EEGNet (200 ep.) | ATCNet (200 ep.) |
|---|---|---|---|---|
| LOSO, no calibration | 47.94 / 50.65 / 51.00 | 49.47 / 51.02 / 51.18 | 53.06 / 54.22 / 55.07 | 50.97 / 52.17 / 52.48 |
| LOSO + AdaBN (label-free) | 51.17 / 51.63 / 51.63 | 52.94 / 53.55 / 53.48 | 56.01 / 55.76 / 55.65 | 54.48 / 54.77 / 54.71 |
| k = 5 per class | 55.96 / 56.48 / 56.45 | 58.10 / 59.07 / 59.19 | 56.44 / 56.46 / 56.94 | 57.36 / 58.59 / 58.70 |
| k = 10 per class | 59.15 / 59.74 / 59.92 | 59.86 / 61.10 / 61.39 | 58.05 / 58.06 / 58.25 | 61.85 / 62.38 / 62.48 |
| k = 20 per class | 61.61 / 62.58 / 62.44 | 63.85 / 64.47 / 64.53 | 60.66 / 60.35 / 60.55 | 66.31 / 66.66 / 66.78 |
| k = 72 per class (all of T) | 68.33 / 68.93 / 69.03 | 70.46 / 71.00 / 71.21 | 67.52 / 67.33 / 67.59 | 75.37 / 75.46 / 75.45 |

## Closed loop (L4; SIMULATION, lambda = 0.5, temperature 1), single models, mean over 3 seeds

Each cell: goal success % / wrong actions per 100 goals / goals per min / committed token errors %

### SFE-GAT+ (30 ep.)

| Calibration | C0 | C1 | C2 | C5 |
|---|---|---|---|---|
| LOSO, no calibration | 41.15 / 56.53 / 0.36 / 57.05 | 58.62 / 77.75 / 0.71 / 52.91 | 63.38 / 276.50 / 0.79 / 51.36 | 81.14 / 38.73 / 0.75 / 24.20 |
| LOSO + AdaBN (label-free) | 51.02 / 52.52 / 0.41 / 50.98 | 69.37 / 89.08 / 0.80 / 48.38 | 72.12 / 207.09 / 0.88 / 46.71 | 87.86 / 29.73 / 0.84 / 21.55 |
| k = 5 per class | 63.27 / 44.33 / 0.60 / 48.24 | 74.41 / 58.31 / 0.97 / 43.74 | 76.95 / 149.52 / 1.06 / 41.87 | 88.58 / 29.22 / 0.91 / 20.42 |
| k = 10 per class | 67.83 / 40.90 / 0.69 / 44.36 | 78.17 / 52.52 / 1.12 / 39.27 | 80.58 / 123.83 / 1.21 / 37.45 | 90.70 / 26.75 / 0.98 / 18.77 |
| k = 20 per class | 75.12 / 35.08 / 0.80 / 41.45 | 80.60 / 45.74 / 1.22 / 37.91 | 82.18 / 97.87 / 1.32 / 35.88 | 91.36 / 24.16 / 1.00 / 18.10 |
| k = 72 per class (all of T) | 85.08 / 27.26 / 1.13 / 33.05 | 86.55 / 29.83 / 1.48 / 30.69 | 87.71 / 106.40 / 1.57 / 28.51 | 93.43 / 17.42 / 1.10 / 15.71 |

### small SFE-GAT+ (60 ep., mixup)

| Calibration | C0 | C1 | C2 | C5 |
|---|---|---|---|---|
| LOSO, no calibration | 33.41 / 49.77 / 0.30 / 58.86 | 59.37 / 86.36 / 0.68 / 49.75 | 61.12 / 417.80 / 0.74 / 50.34 | 82.93 / 37.12 / 0.78 / 22.72 |
| LOSO + AdaBN (label-free) | 48.45 / 38.88 / 0.44 / 50.33 | 74.95 / 74.62 / 0.88 / 43.65 | 76.27 / 206.26 / 0.97 / 42.76 | 91.20 / 24.84 / 0.93 / 19.37 |
| k = 5 per class | 64.97 / 34.94 / 0.65 / 44.26 | 78.60 / 50.68 / 1.08 / 38.37 | 79.64 / 194.45 / 1.18 / 37.75 | 90.22 / 26.74 / 0.99 / 18.26 |
| k = 10 per class | 66.66 / 32.30 / 0.69 / 44.21 | 80.50 / 35.71 / 1.18 / 35.55 | 81.19 / 98.36 / 1.28 / 34.15 | 90.85 / 23.25 / 1.03 / 17.51 |
| k = 20 per class | 74.13 / 27.89 / 0.81 / 39.84 | 86.31 / 33.29 / 1.33 / 31.93 | 85.52 / 147.53 / 1.43 / 30.79 | 93.01 / 21.98 / 1.08 / 16.31 |
| k = 72 per class (all of T) | 85.90 / 20.29 / 1.14 / 30.52 | 91.29 / 31.44 / 1.62 / 24.93 | 89.90 / 135.44 / 1.71 / 23.84 | 94.74 / 17.82 / 1.16 / 14.15 |

### EEGNet (200 ep.)

| Calibration | C0 | C1 | C2 | C5 |
|---|---|---|---|---|
| LOSO, no calibration | 50.83 / 47.05 / 0.41 / 54.10 | 67.50 / 81.39 / 0.83 / 48.84 | 62.91 / 549.26 / 0.86 / 52.46 | 88.60 / 35.26 / 0.92 / 20.77 |
| LOSO + AdaBN (label-free) | 53.56 / 29.80 / 0.48 / 48.66 | 76.66 / 62.65 / 0.97 / 42.06 | 76.50 / 227.70 / 1.04 / 42.08 | 91.21 / 25.54 / 0.96 / 18.86 |
| k = 5 per class | 65.39 / 44.21 / 0.66 / 45.90 | 75.44 / 60.43 / 0.99 / 43.96 | 71.90 / 432.19 / 1.05 / 46.25 | 91.54 / 30.58 / 1.01 / 18.75 |
| k = 10 per class | 65.66 / 41.60 / 0.68 / 44.85 | 78.58 / 50.14 / 1.07 / 40.81 | 73.69 / 457.62 / 1.12 / 43.70 | 92.91 / 26.63 / 1.04 / 17.74 |
| k = 20 per class | 71.00 / 33.77 / 0.79 / 41.51 | 82.44 / 44.27 / 1.19 / 37.36 | 77.48 / 361.73 / 1.24 / 40.00 | 93.69 / 24.29 / 1.08 / 16.91 |
| k = 72 per class (all of T) | 83.22 / 25.62 / 1.10 / 33.48 | 89.41 / 24.73 / 1.48 / 28.44 | 83.49 / 293.24 / 1.52 / 31.41 | 95.86 / 17.85 / 1.17 / 14.62 |

### ATCNet (200 ep.)

| Calibration | C0 | C1 | C2 | C5 |
|---|---|---|---|---|
| LOSO, no calibration | 41.50 / 61.96 / 0.35 / 58.86 | 58.59 / 102.93 / 0.68 / 53.01 | 62.30 / 233.35 / 0.75 / 50.88 | 79.38 / 33.27 / 0.72 / 23.79 |
| LOSO + AdaBN (label-free) | 52.70 / 34.76 / 0.44 / 50.14 | 73.25 / 71.63 / 0.89 / 42.43 | 76.90 / 115.23 / 0.97 / 40.38 | 88.67 / 23.76 / 0.85 / 20.25 |
| k = 5 per class | 62.19 / 28.85 / 0.59 / 46.11 | 80.34 / 49.57 / 1.01 / 40.25 | 82.81 / 81.20 / 1.11 / 37.58 | 90.38 / 18.76 / 0.91 / 19.21 |
| k = 10 per class | 65.91 / 21.29 / 0.72 / 41.50 | 85.83 / 42.05 / 1.21 / 33.53 | 87.56 / 59.61 / 1.30 / 31.54 | 92.39 / 16.09 / 0.98 / 17.58 |
| k = 20 per class | 77.89 / 14.34 / 0.93 / 36.11 | 92.40 / 24.13 / 1.44 / 27.42 | 93.22 / 30.06 / 1.52 / 25.29 | 94.82 / 10.80 / 1.07 / 15.37 |
| k = 72 per class (all of T) | 89.65 / 10.61 / 1.38 / 24.95 | 98.32 / 12.03 / 1.85 / 17.35 | 98.08 / 14.31 / 1.93 / 15.69 | 97.81 / 7.94 / 1.22 / 12.20 |

