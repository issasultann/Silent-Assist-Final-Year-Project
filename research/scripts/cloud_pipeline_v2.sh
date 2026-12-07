#!/usr/bin/env bash
# SilentAssist v2: calibration-free (LOSO) and few-shot decoding on a free cloud GPU.
# User-approved cloud GPU (2026-12-05); v2 requested by the user on 2026-12-06. Only this research
# code and the PUBLIC BCI IV-2a files (downloaded here from the BNCI mirror) are involved.
#
# PRE-REGISTERED RULES (fixed 2026-12-06 ~14:30, BEFORE any v2 result existed):
#  V1  LOSO: train on the other 8 subjects' T+E (each session EA-aligned on its own trials), test on
#      the held-out subject's E. Models: plus_recon (30 epochs, as v1), small_recon_mix_long (60),
#      eegnet_long (200), atcnet_long (200). Seeds 0-2. Reported per seed, as the 3-seed mean and as
#      the 3-seed logit ensemble.
#  V2  AdaBN: the same LOSO models with every BatchNorm re-estimated on the held-out subject's
#      UNLABELLED session-E inputs before testing (label-free; same assumption as per-session EA).
#  V3  Few-shot calibration: each LOSO model (same seed) is fine-tuned on k = 5, 10, 20 and 72 (= all)
#      trials per class of the held-out subject's OWN session T (seeded draw), ft_epochs 50 and
#      ft_lr 3e-4, then tested on its session E.
#  V4  Session E is never used to choose anything. Every model, seed and k is reported.
#
# Usage (from the unpacked research/ folder):  bash scripts/cloud_pipeline_v2.sh
# Resumable: a finished stage leaves runs/cloud_state_v2/<stage>.done and is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${WORKERS:-4}
R="$PY scripts/improve_results.py --workers $W ${SMOKE_ARGS:-}"   # SMOKE_ARGS: local test only
ST=runs/cloud_state_v2
mkdir -p "$ST" runs
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
done_() { [ -f "$ST/$1.done" ]; }
mark() { touch "$ST/$1.done"; echo "[$(stamp)] == $1 done"; }
latest() { ls -d runs/*-improve-"$1" 2>/dev/null | tail -1; }
MODELS="plus_recon small_recon_mix_long eegnet_long atcnet_long"

echo "[$(stamp)] environment"
$PY -c "import torch,sys,numpy,scipy,sklearn,yaml;print(sys.version);print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.device_count(),[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

if ! done_ data; then
  echo "[$(stamp)] stage 0: download BCI IV-2a (BNCI 001-2014, public) + verify SHA-256"
  mkdir -p data/bnci2014_001
  ( cd data/bnci2014_001
    for s in 01 02 03 04 05 06 07 08 09; do for k in T E; do f=A${s}${k}.mat
      [ -s "$f" ] || curl -fL --retry 5 --retry-delay 10 -o "$f" "https://lampx.tugraz.at/~bci/database/001-2014/$f"
    done; done
    sha256sum -c SHA256SUMS.txt )
  $PY -m sfegat.preprocess --variants paper
  mark data
fi

if ! done_ v1; then
  echo "[$(stamp)] V1+V2: LOSO, 4 models x 3 seeds, with label-free AdaBN logits"
  $R --kind loso --variants $MODELS --seeds 0 1 2 --adabn --tag v2
  mark v1
fi
if ! done_ v3; then
  echo "[$(stamp)] V3: few-shot calibration k = 5, 10, 20, 72 trials per class"
  LOSO=$(latest loso-v2)
  $R --kind fs --variants $MODELS --seeds 0 1 2 --shots 5 10 20 72 --pretrained-dir "$LOSO" --tag v2
  mark v3
fi
echo "[$(stamp)] ALL DONE (v2)"
