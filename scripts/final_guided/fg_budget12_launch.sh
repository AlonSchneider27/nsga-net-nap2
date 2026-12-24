#!/bin/bash
## Final guided table at 12 snapshots x 75 mb = 900 mb (Alon 2026-12-20: "run 12 snapshots with 8 golden tickets and all main slots 4090 or 3090").
## Same design as fg_budget_launch.sh (2 and 8 snapshots): nap2 (lc40i) 9 cells x 4 PAIRED seeds (predictor seed = GA seed) = 36 searches,
## LC baselines (interval 75) 5 methods x 3 targets x 4 seeds = 60. Model dirs lc40i_k12_s<seed>: fg_budget_setup.py 2,8,12.
## Every second job goes to golden in 8 afterany chains (at most 8 golden jobs at a time), the others to main on rtx_3090 / rtx_4090 ONLY.
## Flags .state_fgb12/<name>; a flagged name is skipped.
set -euo pipefail
K=12; ST=.state_fgb12
cd /home/alonshn/newNSGA/sh_files/nap2_ablation; mkdir -p $ST; ROOT=/home/alonshn/newNSGA/experiments/final_guided/nap2_lc40i; LOG=/home/alonshn/LOGS/final_guided/%x_%j.out
MAIN=$(grep -m1 '^MAIN=' p6_launch.sh | cut -d'"' -f2); MAIN=${MAIN/rtx_3090|rtx_4090/rtx_2080|rtx_3090|rtx_4090}; MAIN=${MAIN/--exclude=/--exclude=ise-2080-03,cs-2080-01,cs-2080-05,dt-2080-19,}   # main GPU types 4090 (preferred), 3090, 2080 (Alon 2026-12-21)
GOLDEN="--partition rtx2080 --qos giladkz --gpus=rtx_2080:1 --time 2-00:00:00 --exclude=cs-2080-01,cs-2080-05,dt-2080-19,ise-pheno-05,ise-2080-03"
i=0; g=0
sub() { local name=$1 id dep=""; shift; i=$((i+1)); [[ -s $ST/$name ]] && return 0
  if (( i % 2 )); then id=$(sbatch --parsable $MAIN --job-name $name --output $LOG "$@" 2>/dev/null)
  else local c=$((g % 8)); [[ -s $ST/.tail_$c ]] && dep="--dependency=afterany:$(cat $ST/.tail_$c)"
    id=$(sbatch --parsable $GOLDEN $dep --job-name $name --output $LOG "$@" 2>/dev/null); echo $id > $ST/.tail_$c; g=$((g+1)); fi
  [[ $id =~ ^[0-9]+$ ]] || { echo "submit failed: $name"; exit 1; }; echo $id > $ST/$name; }
while read -r k s src model; do [[ $k == $K ]] || continue; for tgt in c10 c100 in16; do
  sub FGB_nap2_k${K}_${src}2${tgt}_s$s sbatch_p15_ga.sh lc40i_p$s $src $tgt $s $K $model $ROOT; done; done < fg_budget_models.txt
for d in c10 c100 in16; do for s in 42 123 456 789; do
  for m in sotl sotl_e early_stop lce_m lc_pfn; do sub FGB_${m}_${d}_k${K}_s$s sbatch_fg_baseline.sh $m $d $s 75 $K; done
done; done
echo "jobs $i (golden $g); flags $(ls $ST | wc -l)"
