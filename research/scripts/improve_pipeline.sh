#!/usr/bin/env bash
# Overnight improving-results pipeline (approved by the user 2026-12-05).
# Pre-registered selection rule (written BEFORE stage 1 ran):
#   among {plus, plus_recon}, take the higher session-T CV (fold 0, 9 subjects) mean
#   accuracy; on a tie take "plus". Session E is never used to choose anything.
# Stages: 1 T-CV selection -> 2 SD (best x 3 seeds, EEGNet) -> 3 LOSO (best, EEGNet)
#         -> 4 SD ablations (no EA, mean readout).
# Run from research/:  bash scripts/improve_pipeline.sh > runs/improve_pipeline.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
R="$PY scripts/improve_results.py --workers 4"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }

echo "[$(stamp)] stage 1: T-CV selection"
$R --kind cv --variants plus plus_recon eegnet --tag select
SEL=$(ls -d runs/*-improve-cv-select | tail -1)
BEST=$($PY -c "
import json,sys; s=json.load(open('$SEL/summary.json'))
a,b=s['plus']['mean_acc'],s['plus_recon']['mean_acc']
print('plus_recon' if b>a else 'plus')")
echo "[$(stamp)] selected: $BEST  (from $SEL)"
echo "$BEST" > "$SEL/selected.txt"

echo "[$(stamp)] stage 2: SD (T->E), $BEST x 3 seeds + EEGNet"
$R --kind sd --variants "$BEST" --seeds 0 1 2 --tag final
$R --kind sd --variants eegnet --seeds 0 --tag eegnet

echo "[$(stamp)] stage 3: LOSO"
$R --kind loso --variants "$BEST" eegnet --tag final

echo "[$(stamp)] stage 4: SD ablations"
$R --kind sd --variants plus_noea plus_mean --seeds 0 --tag ablation
echo "[$(stamp)] ALL DONE"
