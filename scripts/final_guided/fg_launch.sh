#!/bin/bash
## Final guided table, ImageNet16 targets on CLEAN images (Alon 2026-12-13: "rerun in16 on clean images"). Main pool only (no golden).
## 1. zero-cost baselines (synflow, grad_norm, snip) x 4 GA seeds (budget-free, ~10 min each)
## 2. nap2 + lc40i: sources c10 / c100 / in16 -> in16, 4 predictor seeds x 4 GA seeds = 48 searches (5 snapshots)
## Flags .state_fg/<name> hold the job id; a name that has a flag is skipped (rerun: delete the flag).
set -euo pipefail
H=/home/alonshn/newNSGA/sh_files/nap2_ablation; cd $H; mkdir -p .state_fg /home/alonshn/LOGS/final_guided
ROOT=/home/alonshn/newNSGA/experiments/final_guided/nap2_lc40i
MAIN=$(grep -m1 '^MAIN=' p6_launch.sh | cut -d'"' -f2); MAINW=${MAIN/rtx_3090|rtx_4090/rtx_3090|rtx_4090|rtx_2080|rtx_6000}; MAINW=${MAINW/--exclude=/--exclude=ise-2080-03,cs-2080-01,cs-2080-05,dt-2080-19,}
n=0
for m in synflow grad_norm snip; do for s in 42 123 456 789; do
  name=FG_${m}_in16_s$s; [[ -f .state_fg/$name ]] && continue
  sbatch --parsable $MAINW --time 0-04:00:00 --job-name $name sbatch_fg_baseline.sh $m in16 $s > .state_fg/$name 2>/dev/null; n=$((n+1))
done; done
grep '^lc40i_p' p24_models.txt | awk '$3=="in16"' | while read opt src tgt model; do for s in 42 123 456 789; do
  name=FG_${opt}_${src}2in16_s$s; [[ -f .state_fg/$name ]] && continue
  sbatch --parsable $MAINW --job-name $name --output /home/alonshn/LOGS/final_guided/%x_%j.out sbatch_p15_ga.sh $opt $src in16 $s 5 $model $ROOT > .state_fg/$name 2>/dev/null
done; done
echo "flags: $(ls .state_fg | wc -l)"
