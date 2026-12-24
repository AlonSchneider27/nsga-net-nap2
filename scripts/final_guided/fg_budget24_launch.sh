#!/bin/bash
## Final guided table at 24 snapshots x 75 mb = 1,800 mb (Alon 2026-12-22: "run 24 snapshots with 12 golden tickets and all main slots 4090 or 3090").
## Same design as fg_budget12_launch.sh: nap2 (lc40i) 9 cells x 4 PAIRED seeds (predictor seed = GA seed) = 36 searches,
## LC baselines (interval 75) 5 methods x 3 targets x 4 seeds = 60. Model dirs lc40i_k24_s<seed>: fg_budget_setup.py 2,8,12,24.
## Split by speed (main cap 3, golden 12): 22 of the 36 nap2 searches go to main on rtx_3090 / rtx_4090 (4090 preferred; nap2 gains most from a 4090),
## the other 14 nap2 + all 60 baselines go to golden in 12 afterany chains (at most 12 golden jobs at a time; approval for THIS launch only).
## Main time limit raised to 2 days (a 24-snapshot nap2 search is ~10-13 h on a 4090, ~16 h on a 3090).
## Flags .state_fgb24/<name>; a flagged name is skipped.
set -euo pipefail
K=24; ST=.state_fgb24; NCH=12
cd /home/alonshn/newNSGA/sh_files/nap2_ablation; mkdir -p $ST; ROOT=/home/alonshn/newNSGA/experiments/final_guided/nap2_lc40i; LOG=/home/alonshn/LOGS/final_guided/%x_%j.out
MAIN=$(grep -m1 '^MAIN=' p6_launch.sh | cut -d'"' -f2); MAIN=${MAIN/--time 1-00:00:00/--time 2-00:00:00}
[[ $MAIN == *"rtx_3090|rtx_4090"* && $MAIN == *"--time 2-00:00:00"* ]] || { echo "unexpected MAIN: $MAIN"; exit 1; }
GOLDEN="--partition rtx2080 --qos giladkz --gpus=rtx_2080:1 --time 2-00:00:00 --exclude=cs-2080-01,cs-2080-05,dt-2080-19,ise-pheno-05,ise-2080-03"
i=0; g=0; n=0
sub() { local pool=$1 name=$2 id dep=""; shift 2; i=$((i+1)); [[ -s $ST/$name ]] && return 0
  if [[ $pool == main ]]; then id=$(sbatch --parsable $MAIN --job-name $name --output $LOG "$@" 2>/dev/null)
  else local c=$((g % NCH)); [[ -s $ST/.tail_$c ]] && dep="--dependency=afterany:$(cat $ST/.tail_$c)"
    id=$(sbatch --parsable $GOLDEN $dep --job-name $name --output $LOG "$@" 2>/dev/null); echo $id > $ST/.tail_$c; g=$((g+1)); fi
  [[ $id =~ ^[0-9]+$ ]] || { echo "submit failed: $name"; exit 1; }; echo $id > $ST/$name; }
while read -r k s src model; do [[ $k == $K ]] || continue; for tgt in c10 c100 in16; do
  if (( n % 5 < 3 )); then pool=main; else pool=golden; fi; n=$((n+1))
  sub $pool FGB_nap2_k${K}_${src}2${tgt}_s$s sbatch_p15_ga.sh lc40i_p$s $src $tgt $s $K $model $ROOT; done; done < fg_budget_models.txt
for d in c10 c100 in16; do for s in 42 123 456 789; do
  for m in sotl sotl_e early_stop lce_m lc_pfn; do sub golden FGB_${m}_${d}_k${K}_s$s sbatch_fg_baseline.sh $m $d $s 75 $K; done
done; done
echo "jobs $i (golden $g, main $((i-g))); flags $(ls $ST | wc -l)"
