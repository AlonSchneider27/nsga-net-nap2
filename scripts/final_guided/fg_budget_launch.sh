#!/bin/bash
## Final guided table at 2 and 8 snapshots x 75 mb (Alon 2026-12-16: "run 2 and 8 snapshots first, with paired seeds, use all main slots and 8 golden tickets").
## nap2 (lc40i): 9 cells x 4 PAIRED seeds (predictor seed = GA seed) x 2 budgets = 72 searches (model dirs: fg_budget_setup.py).
## LC baselines (interval 75): 8 snapshots = 5 methods x 3 targets x 4 seeds = 60; 2 snapshots = sotl, early_stop, lce_m = 36.
## lc_pfn is not run at 2 snapshots: it needs >= 5 curve points and has no fallback (Alon 2026-12-16) -> no value in the table.
## sotl_e is not run at 150 mb: below one epoch it is the same score as sotl. Zero-cost baselines do not depend on the budget.
## Every second job goes to golden in 8 afterany chains (at most 8 golden jobs at a time), the others to main. Flags .state_fgb/<name>; a flagged name is skipped.
set -euo pipefail
cd /home/alonshn/newNSGA/sh_files/nap2_ablation; mkdir -p .state_fgb; ROOT=/home/alonshn/newNSGA/experiments/final_guided/nap2_lc40i; LOG=/home/alonshn/LOGS/final_guided/%x_%j.out
MAIN=$(grep -m1 '^MAIN=' p6_launch.sh | cut -d'"' -f2); MAINW=${MAIN/rtx_3090|rtx_4090/rtx_3090|rtx_4090|rtx_2080|rtx_6000}; MAINW=${MAINW/--exclude=/--exclude=ise-2080-03,cs-2080-01,cs-2080-05,dt-2080-19,}
GOLDEN="--partition rtx2080 --qos giladkz --gpus=rtx_2080:1 --time 2-00:00:00 --exclude=cs-2080-01,cs-2080-05,dt-2080-19,ise-pheno-05,ise-2080-03"
i=0; g=0; declare -a prev
sub() { local name=$1 id dep=""; shift; i=$((i+1)); [[ -s .state_fgb/$name ]] && return 0
  if (( i % 2 )); then id=$(sbatch --parsable $MAINW --job-name $name --output $LOG "$@" 2>/dev/null)
  else local c=$((g % 8)); [[ -s .state_fgb/.tail_$c ]] && dep="--dependency=afterany:$(cat .state_fgb/.tail_$c)"
    id=$(sbatch --parsable $GOLDEN $dep --job-name $name --output $LOG "$@" 2>/dev/null); echo $id > .state_fgb/.tail_$c; g=$((g+1)); fi
  [[ $id =~ ^[0-9]+$ ]] || { echo "submit failed: $name"; exit 1; }; echo $id > .state_fgb/$name; }
for K in 2 8; do
  while read -r k s src model; do [[ $k == $K ]] || continue; for tgt in c10 c100 in16; do
    sub FGB_nap2_k${K}_${src}2${tgt}_s$s sbatch_p15_ga.sh lc40i_p$s $src $tgt $s $K $model $ROOT; done; done < fg_budget_models.txt
  for d in c10 c100 in16; do for s in 42 123 456 789; do
    if [[ $K == 2 ]]; then
      for m in sotl early_stop lce_m; do sub FGB_${m}_${d}_k2_s$s sbatch_fg_baseline.sh $m $d $s 75 2; done
    else for m in sotl sotl_e early_stop lce_m lc_pfn; do sub FGB_${m}_${d}_k8_s$s sbatch_fg_baseline.sh $m $d $s 75 8; done; fi
  done; done
done
echo "jobs $i (golden $g); flags $(ls .state_fgb | wc -l)"
