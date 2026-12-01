#!/usr/bin/env bash
# Stage 5 (added 2026-12-05 ~15:10, BEFORE any SFE-GAT+ session-E result existed):
# LOSO-pretrain -> per-subject fine-tune. Waits for improve_pipeline.sh to finish.
# Pre-registered rule: the headline SFE-GAT+ SD number is whichever of
#   {from scratch (stage 1 T-CV of the selected variant), LOSO-pretrain + FT (ftcv)}
# has the higher session-T CV fold-0 mean. Both are reported either way.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
R="$PY scripts/improve_results.py --workers 4"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
until grep -q "ALL DONE" runs/improve_pipeline.log 2>/dev/null; do sleep 60; done
SEL=$(ls -d runs/*-improve-cv-select | tail -1)
BEST=$(cat "$SEL/selected.txt")
LOSO=$(ls -d runs/*-improve-loso-final | tail -1)
echo "[$(stamp)] stage 5: fine-tune $BEST from $LOSO"
$R --kind ftcv --variants "$BEST" --pretrained-dir "$LOSO" --tag ft
$R --kind ft --variants "$BEST" --seeds 0 1 2 --pretrained-dir "$LOSO" --tag ft
echo "[$(stamp)] STAGE 5 DONE"
