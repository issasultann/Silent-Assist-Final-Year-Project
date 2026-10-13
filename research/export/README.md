# research/export — browser data export (EXPORT builder)

Writes the GENERATED files the POC loads as classic scripts (docs/architecture.md §7):

| File | Namespace | Script |
|---|---|---|
| `POC/js/data/sfegat-weights.js` | `SA.data.sfegatWeights` | `sfegat_weights.py` (alias `export_sfegat.py`) |
| `POC/js/data/mi-replay.js` | `SA.data.miReplay` | `mi_replay.py` (alias `export_replay.py`) |
| `POC/js/data/montage-data.js` | `SA.data.montage` | `montage.py` |

All commands run from `research/` with the venv Python.

## The one command (real export, then tests)

```
cd C:/Users/AK/Documents/FYP/research
.venv/Scripts/python.exe -m export.run_all --run-dir runs/20261014-1549-planb-sd-p0 && .venv/Scripts/python.exe -m pytest -q tests/test_export.py tests/test_sfegat_parity.py
```

`--run-dir` may be omitted: the newest `runs/*-planb-sd-p0` holding `sd_A01/model.pt` is used
(preferring one that also has `calib_A01/result.json`). `--model` / `--calib` override the paths.

- Model: `sd_A01/model.pt` = the P0 SD A01 seed-0 model trained on all 288 A01T trials (ADR-0001 D21).
- Temperature: `calib_A01/result.json["temperature"]` — fold 0 of the D21 4-fold cross-fit on A01T
  (216 train / 72 held out). This is the D21 *fallback* (one fold), disclosed in the manifest.
- Replay: the first 5 A01E trials per class, in trial order, passing the D26 margin rule. Never
  filtered by correctness. Excluded trials are listed in `manifest.selection.excluded`.
- Run time: about 4–5 min while training jobs occupy the CPU (mostly the torch import and 288 forwards).

## Stubs

`.venv/Scripts/python.exe -m export.stubs` — untrained `SFEGAT()` (seed 0, `run.stub: true`,
temperature null) + 4 real A01E trials (1 per class) + the real montage. Only for wiring; the real
export overwrites them.

## Parity reference (ADR-0001 D23/D27)

Every replay export also writes `research/.cache/parity/`:
`mi_replay_f32.npy` (the exported float32 bytes), `sfegat_reference.npz` (float64 Python stages:
P, Z, H, h0..h3, z1..z3, p1..p3, cls, edge sets A0..A3, logits, probs, probsCal) and
`mi_replay_log.json` (margin log, full-E and subset accuracy, float32-vs-float64 disagreements).

`node research/export/node_runner.js sfegat <in.json> <out.json>` runs the browser modules
(`POC/js/core, config, data, dsp, eeg` via `research/tests/js/run_node.js`) on every record and
dumps the same stages; `tests/test_sfegat_parity.py` compares them.

## Honesty

The replay accuracy is the A01 replication number reported by the trainer, shown next to the
paper's 80.21 %. Plan B, 1 seed: PRELIMINARY. Licence of embedding IV-2a trials:
"BCI Competition IV 2a / BNCI Horizon 001-2014, Brunner et al. 2008 — CC BY-NC-ND 4.0 (pending
supervisor confirmation)".

## SFE-GAT+ (ours, NOT the paper's method) — `export_sfegat_plus.py`

| File | Namespace | Loaded in `index.html` as |
|---|---|---|
| `POC/js/data/sfegat-plus-weights.js` | `SA.data.sfegatPlusWeights` | `data-optional` (absent → P0) |
| `POC/js/data/mi-replay-plus.js` | `SA.data.miReplayPlus` | `data-optional` (absent → P0) |

Real export, once `runs/*-improve-sd-final/` exists (from `research/`):

```
.venv/Scripts/python.exe -m export.export_sfegat_plus --state-dict runs/<stamp>-improve-sd-final/plus_A01_s0_fE.pt
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/test_sfegat_plus_parity.py
```

then set `decoder: 'sfegat_plus'` in `POC/js/config/eeg.js`. The config (variant = file-name
prefix) is read from the run's `config.json`; `--config`/`--variant` are the fallback.

- Preprocessing is done OFFLINE here, exactly as `sfegat.plus_train.load_session`: band-pass
  4–40 Hz (order 4, `sosfiltfilt`), ×2 decimation (125 Hz), Euclidean Alignment fitted on all 288
  unlabeled A01E trials. The browser only runs the network. Each record stores the full
  1.5–6.0 s window (563 samples) and its PLV graph A0 (float32 weights, as the trainer feeds
  them); the browser averages logits over the 3 test crops (offsets `[0, 32, 63]`, crop 500), as
  `plus_train.predict` does. The brain view shows the graphs of the middle crop.
- Trials: the same A01E indices as `mi-replay.js` (a trial is swapped for the next of its class
  only if it fails the |z−τ|, |p−η| ≥ 1e-6 margin guard, on any crop/block). Never filtered by
  correctness.
- Sizes: weights ≈ 1.39 MB (cap 1.5 MB), 20-trial replay ≈ 1.44 MB (cap 2.0 MB). Together they
  take `POC/` from ≈ 6.3 MB to ≈ 9.1 MB, over the §7.1 8 MB budget — use `--per-class 3` if that
  budget must hold.
- Parity fixtures (RANDOM weights, never under `POC/`): `--fixtures` writes
  `research/.cache/parity/plus/` (tags `init`, `calib`, `mixsign`); `tests/test_sfegat_plus_parity.py`
  regenerates them if missing and compares `node export/node_runner.js sfegat_plus …` with
  PyTorch float64 (node features, edge lists per block and crop, per-crop and mean logits).
