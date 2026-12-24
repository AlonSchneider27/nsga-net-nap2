#!/bin/bash
## Move the LAST <n> pending main-pool FG_lc40i jobs to golden, in <cap> afterany chains so at most <cap> golden jobs run at a time.
## Alon 2026-12-13: "you can use 8 golden tickets" (for this launch only; ask again for any other use).
## Usage: bash fg_to_golden.sh <n> [cap=8]
set -euo pipefail
N=${1:?n}; CAP=${2:-8}; cd /home/alonshn/newNSGA/sh_files/nap2_ablation
GOLDEN="--partition rtx2080 --qos giladkz --gpus=rtx_2080:1 --time 2-00:00:00 --exclude=cs-2080-01,cs-2080-05,dt-2080-19,ise-pheno-05,ise-2080-03"
ROOT=/home/alonshn/newNSGA/experiments/final_guided/nap2_lc40i
mapfile -t J < <(squeue -u alonshn -h -t PD -o "%i %P %j" | awk '$2 !~ /rtx2080/ && $3 ~ /^FG_lc40i/ {print $1, $3}' | sort -n | tail -n $N)
declare -a prev; i=0
for line in "${J[@]}"; do
  id=${line%% *}; name=${line##* }; opt=$(echo $name | cut -d_ -f2,3); src=$(echo $name | cut -d_ -f4 | sed 's/2in16$//'); s=${name##*_s}
  model=$(awk -v o=$opt -v s=$src '$1==o && $2==s && $3=="in16" {print $4}' p24_models.txt); [[ -n $model ]] || { echo "no model for $name"; exit 1; }
  c=$((i % CAP)); dep=""; [[ -n "${prev[$c]:-}" ]] && dep="--dependency=afterany:${prev[$c]}"
  scancel $id
  new=$(sbatch --parsable $GOLDEN $dep --job-name $name --output /home/alonshn/LOGS/final_guided/%x_%j.out sbatch_p15_ga.sh $opt $src in16 $s 5 $model $ROOT 2>/dev/null)
  prev[$c]=$new; echo $new > .state_fg/$name; echo "$name $id -> $new (chain $c) $dep"; i=$((i+1))
done
echo "moved $i"
