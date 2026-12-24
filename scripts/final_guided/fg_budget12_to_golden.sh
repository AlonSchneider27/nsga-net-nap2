#!/bin/bash
## Move the LAST <n> pending main-pool baseline jobs of the 12-snapshot launch (FGB_<method>_<tgt>_k12_s<S>) to golden, appended to the 8 golden chains
## (afterany on each chain's tail, .state_fgb12/.tail_<c>), so at most 8 golden jobs run at a time.
## Alon 2026-12-20: "yes, move them to golden" (main cap dropped 5 -> 3; this launch only, ask again for any other golden use).
## Usage: bash fg_budget12_to_golden.sh <n>
set -euo pipefail
N=${1:?n}; ST=.state_fgb12; cd /home/alonshn/newNSGA/sh_files/nap2_ablation; LOG=/home/alonshn/LOGS/final_guided/%x_%j.out
GOLDEN="--partition rtx2080 --qos giladkz --gpus=rtx_2080:1 --time 2-00:00:00 --exclude=cs-2080-01,cs-2080-05,dt-2080-19,ise-pheno-05,ise-2080-03"
mapfile -t J < <(squeue -u alonshn -h -t PD -o "%i %P %j" | awk '$2 !~ /rtx2080/ && $3 ~ /^FGB_.*_k12_s[0-9]+$/ && $3 !~ /nap2/ {print $1, $3}' | sort -n | tail -n $N)
i=0
for line in "${J[@]}"; do
  id=${line%% *}; name=${line##* }; r=${name#FGB_}; s=${r##*_s}; r=${r%_k12_s*}; d=${r##*_}; m=${r%_*}; c=$((i % 8)); tail=$(cat $ST/.tail_$c)
  [[ $(cat $ST/$name) == $id && $tail =~ ^[0-9]+$ ]] || { echo "state mismatch for $name"; exit 1; }
  scancel $id
  new=$(sbatch --parsable $GOLDEN --dependency=afterany:$tail --job-name $name --output $LOG sbatch_fg_baseline.sh $m $d $s 75 12 2>/dev/null)
  [[ $new =~ ^[0-9]+$ ]] || { echo "submit failed: $name (old job $id cancelled)"; exit 1; }
  echo "$name $id -> $new (chain $c) after $tail [$m $d $s]"; echo $new > $ST/.tail_$c; echo $new > $ST/$name; i=$((i+1))
done
echo "moved $i"
