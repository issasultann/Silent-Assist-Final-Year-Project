#!/usr/bin/env bash
# Resume the improving-results pipeline after improve_pipeline.sh was stopped (2026-12-05
# ~15:35, Claude Code reaped its background shell because system RAM was low).
# Stage 1 finished (selected: plus_recon). The stage-2 plus_recon SD job kept running on
# its own; this script waits for its summary.json, then runs the remaining stages.
# Same pre-registered rules as improve_pipeline.sh and improve_stage5.sh.
# Run from research/ in YOUR OWN terminal (not reaped):  bash scripts/improve_resume.sh
# LOSO_WORKERS (default 3) caps RAM: each LOSO worker holds 16 sessions (~0.8 GB).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
W=${WORKERS:-4}
LW=${LOSO_WORKERS:-3}
R="$PY scripts/improve_results.py"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
SEL=$(ls -d runs/*-improve-cv-select | tail -1)
BEST=$(cat "$SEL/selected.txt")
SD=$(ls -d runs/*-improve-sd-final | tail -1)
if [ ! -f "$SD/summary.json" ]; then
  if tasklist 2>/dev/null | grep -q python; then
    echo "[$(stamp)] waiting for $SD to finish"
    until [ -f "$SD/summary.json" ]; do sleep 60; done
  else
    echo "[$(stamp)] $SD incomplete and no python running: re-running SD $BEST"
    $R --workers "$W" --kind sd --variants "$BEST" --seeds 0 1 2 --tag final
  fi
fi
echo "[$(stamp)] stage 2b: SD EEGNet"
$R --workers "$W" --kind sd --variants eegnet --seeds 0 --tag eegnet
echo "[$(stamp)] stage 3: LOSO ($LW workers)"
$R --workers "$LW" --kind loso --variants "$BEST" eegnet --tag final
LOSO=$(ls -d runs/*-improve-loso-final | tail -1)
echo "[$(stamp)] stage 5: fine-tune $BEST from $LOSO"
$R --workers "$W" --kind ftcv --variants "$BEST" --pretrained-dir "$LOSO" --tag ft
$R --workers "$W" --kind ft --variants "$BEST" --seeds 0 1 2 --pretrained-dir "$LOSO" --tag ft
echo "[$(stamp)] stage 4: SD ablations"
$R --workers "$W" --kind sd --variants plus_noea plus_mean --seeds 0 --tag ablation
echo "[$(stamp)] ALL DONE"
