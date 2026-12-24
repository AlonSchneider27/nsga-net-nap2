#!/bin/bash
## Move the LAST <n> pending main-pool learning-curve baseline jobs (FG_*_iv*) to golden, appended to the 8 existing golden chains
## (afterany on each chain's last job, tails read from fg_to_golden_20261213b.log), so at most 8 golden jobs run at a time.
## Alon 2026-12-13: "yes, keep using the 8 golden tickets" (for these baseline runs; ask again for any other use).
## Usage: bash fg_lc_to_golden.sh <n>
set -euo pipefail
N=${1:?n}; CAP=8; cd /home/alonshn/newNSGA/sh_files/nap2_ablation
GOLDEN="--partition rtx2080 --qos giladkz --gpus=rtx_2080:1 --time 2-00:00:00 --exclude=cs-2080-01,cs-2080-05,dt-2080-19,ise-pheno-05,ise-2080-03"
declare -a prev
for c in $(seq 0 $((CAP-1))); do prev[$c]=$(grep "(chain $c)" fg_to_golden_20261213b.log | tail -n 1 | awk '{print $4}'); [[ ${prev[$c]} =~ ^[0-9]+$ ]] || { echo "no tail for chain $c"; exit 1; }; done
mapfile -t J < <(squeue -u alonshn -h -t PD -o "%i %P %j" | awk '$2 !~ /rtx2080/ && $3 ~ /^FG_.*_iv[0-9]+_s[0-9]+$/ {print $1, $3}' | sort -n | tail -n $N)
i=0
for line in "${J[@]}"; do
  id=${line%% *}; name=${line##* }; r=${name#FG_}; s=${r##*_s}; r=${r%_s*}; iv=${r##*_iv}; r=${r%_iv*}; d=${r##*_}; m=${r%_*}
  c=$((i % CAP))
  scancel $id
  new=$(sbatch --parsable $GOLDEN --dependency=afterany:${prev[$c]} --job-name $name sbatch_fg_baseline.sh $m $d $s $iv 2>/dev/null)
  echo "$name $id -> $new (chain $c) after ${prev[$c]} [$m $d $s $iv]"; prev[$c]=$new; echo $new > .state_fg/$name; i=$((i+1))
done
echo "moved $i"
