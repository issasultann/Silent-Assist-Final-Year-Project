#!/usr/bin/env bash
# SilentAssist SFE-GAT+ full pipeline for a free cloud GPU (Kaggle / Colab).
# User-approved 2026-12-05 ("we can use the free cloud gpu"). Only this research code
# and the PUBLIC BCI IV-2a files (downloaded here from the BNCI mirror) are involved.
#
# PRE-REGISTERED RULES (fixed 2026-12-05 ~16:10, before any of these runs existed):
#  2026-12-06 amendment (before any session-E result of atcnet/atc_dual_recon existed):
#      added atc_dual_recon as an R1 candidate and atcnet as a baseline.
#  R1  Selection uses session T only: StratifiedKFold(4, shuffle, rs=0), ALL 4 folds,
#      9 subjects, seed 0. Candidates (GNNs): plus_recon small_recon small_recon_mix
#      dual_recon atc_dual_recon. BEST = highest mean held-out accuracy (ties -> earlier
#      in that list). EEGNet and ATCNet are run alongside as baselines only and can never
#      be BEST.
#  R2  SD (T -> E, the paper's protocol): BEST, EEGNet and ATCNet, seeds 0-4, last epoch.
#      Reported: per-seed mean AND the 5-seed logit-average ensemble, both labelled.
#  R3  LOSO: train on the 8 other subjects (T+E, each EA-aligned on its own trials),
#      test on the held-out subject's E. BEST, EEGNet and ATCNet, seed 0.
#  R4  LOSO-pretrain + fine-tune on own T: ftcv (4 folds) and ft (T->E, seeds 0-4).
#      Headline SFE-GAT+ SD = from-scratch or pretrain+FT, whichever has the higher
#      T-CV (4-fold) mean. Both reported.
#  R5  Ablations of BEST (SD, seeds 0-2): no evolution, no recon loss, no EA, mean
#      readout, node-permuted PLV graph (cf. paper R-GAT), no graph edges.
#  Session E is never used to choose anything. Every number is reported.
#
# Usage (from the unpacked research/ folder):  bash scripts/cloud_pipeline.sh
# Resumable: a finished stage leaves runs/cloud_state/<stage>.done and is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
W=${WORKERS:-4}
R="$PY scripts/improve_results.py --workers $W ${SMOKE_ARGS:-}"   # SMOKE_ARGS: local test only
ST=runs/cloud_state
mkdir -p "$ST" runs
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
done_() { [ -f "$ST/$1.done" ]; }
mark() { touch "$ST/$1.done"; echo "[$(stamp)] == $1 done"; }
latest() { ls -d runs/*-improve-"$1" 2>/dev/null | tail -1; }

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

if ! done_ s1; then
  echo "[$(stamp)] stage 1: T-CV selection (4 folds)"
  $R --kind cv --variants plus_recon small_recon small_recon_mix dual_recon atc_dual_recon eegnet atcnet --folds 0 1 2 3 --tag select4
  $PY - "$(latest cv-select4)" <<'EOF'
import json, sys
d = sys.argv[1]; s = json.load(open(d + "/summary.json"))
cands = ["plus_recon", "small_recon", "small_recon_mix", "dual_recon", "atc_dual_recon"]
best = max(cands, key=lambda v: (s[v]["mean_acc"], -cands.index(v)))
open(d + "/selected.txt", "w").write(best + "\n")
for v in cands + ["eegnet", "atcnet"]:
    print(f"  {v:<18s} {100 * s[v]['mean_acc']:.2f}  ({s[v]['correct']}/{s[v]['total']})")
print("  SELECTED:", best)
EOF
  cp "$(latest cv-select4)/selected.txt" "$ST/best.txt"
  mark s1
fi
BEST=$(cat "$ST/best.txt")
echo "[$(stamp)] BEST = $BEST"

if ! done_ s2; then
  echo "[$(stamp)] stage 2: SD T->E, 5 seeds"
  $R --kind sd --variants "$BEST" eegnet atcnet --seeds 0 1 2 3 4 --tag final5
  mark s2
fi
if ! done_ s3; then
  echo "[$(stamp)] stage 3: LOSO"
  $R --kind loso --variants "$BEST" eegnet atcnet --seeds 0 --tag final
  mark s3
fi
if ! done_ s4; then
  echo "[$(stamp)] stage 4: LOSO-pretrain + fine-tune"
  LOSO=$(latest loso-final)
  $R --kind ftcv --variants "$BEST" --folds 0 1 2 3 --pretrained-dir "$LOSO" --tag ft4
  $R --kind ft --variants "$BEST" --seeds 0 1 2 3 4 --pretrained-dir "$LOSO" --tag ft5
  mark s4
fi
if ! done_ s5; then
  echo "[$(stamp)] stage 5: ablations of $BEST (SD, seeds 0-2)"
  A="$R --kind sd --variants $BEST --seeds 0 1 2"
  $A --override '{"model":{"body":{"evolve":false}}}' --suffix _noevo --tag abl-noevo
  $A --override '{"train":{"recon_weight":0.0}}' --suffix _norecon --tag abl-norecon
  $A --override '{"data":{"ea":"none"}}' --suffix _noea --tag abl-noea
  $A --override '{"model":{"body":{"readout":"mean"}}}' --suffix _mean --tag abl-mean
  $A --override '{"data":{"graph":"permuted"}}' --suffix _permgraph --tag abl-permgraph
  $A --override '{"data":{"graph":"none"},"model":{"body":{"evolve":false}}}' --suffix _nograph --tag abl-nograph
  mark s5
fi
echo "[$(stamp)] ALL DONE"
