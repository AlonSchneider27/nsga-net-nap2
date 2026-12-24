#!/bin/bash
## 12-snapshot launch: raise golden from 8 to 12 running jobs, ONE TIME.
## Alon 2026-12-21: "only this time, we can use 4 more golden tickets up to 12" (this launch only; the standing limit stays 8, ask again for any other golden use).
## 1) the last 4 pending main-pool baseline jobs -> golden with no dependency (4 new chains that start now)
## 2) 5 waiting golden jobs are re-pointed so the waiting jobs are spread over the 12 chains.
##    Every chain stays linear (one successor per job), so at most 12 golden jobs run at a time.
## Usage: bash fg_budget12_golden12.sh      (run once)
set -euo pipefail
ST=.state_fgb12; cd /home/alonshn/newNSGA/sh_files/nap2_ablation; LOG=/home/alonshn/LOGS/final_guided/%x_%j.out
GOLDEN="--partition rtx2080 --qos giladkz --gpus=rtx_2080:1 --time 2-00:00:00 --exclude=cs-2080-01,cs-2080-05,dt-2080-19,ise-pheno-05,ise-2080-03"
[[ -e $ST/.tail_8 ]] && { echo "already ran"; exit 1; }
state() { squeue -h -j $1 -o %T 2>/dev/null || true; }
AFTER_NEW=(25714277 25714275 25714276 25714269)   # waiting golden jobs that move behind the 4 new jobs
for j in "${AFTER_NEW[@]}" 25714267; do [[ $(state $j) == PENDING ]] || { echo "$j is not pending"; exit 1; }; done
[[ -n $(state 25714271) ]] || { echo "25714271 is not in the queue"; exit 1; }
mapfile -t J < <(squeue -u alonshn -h -t PD -o "%i %P %j" | awk '$2 !~ /rtx2080/ && $3 ~ /^FGB_.*_k12_s[0-9]+$/ && $3 !~ /nap2/ {print $1, $3}' | sort -n | tail -n 4)
[[ ${#J[@]} -eq 4 ]] || { echo "expected 4 pending main jobs, found ${#J[@]}"; exit 1; }
scontrol update jobid=25714267 Dependency=afterany:25714271; echo "25714267 now after 25714271"
i=0
for line in "${J[@]}"; do
  id=${line%% *}; name=${line##* }; r=${name#FGB_}; s=${r##*_s}; r=${r%_k12_s*}; d=${r##*_}; m=${r%_*}
  [[ $(cat $ST/$name) == $id ]] || { echo "state mismatch for $name"; exit 1; }
  scancel $id
  new=$(sbatch --parsable $GOLDEN --job-name $name --output $LOG sbatch_fg_baseline.sh $m $d $s 75 12)
  [[ $new =~ ^[0-9]+$ ]] || { echo "submit failed: $name (old job $id cancelled)"; exit 1; }
  echo $new > $ST/$name
  scontrol update jobid=${AFTER_NEW[$i]} Dependency=afterany:$new
  echo "$name $id -> $new (golden, starts now) [$m $d $s]; ${AFTER_NEW[$i]} now after $new"; i=$((i+1))
done
## chain tails: 0-2 unchanged (25714275/6/7), 3 and 5-7 unchanged, 4 = 25714267, 8-11 = the tails of the other four chains
echo 25714267 > $ST/.tail_4; echo 25686945 > $ST/.tail_8; echo 25686941 > $ST/.tail_9; echo 25714268 > $ST/.tail_10; echo 25714269 > $ST/.tail_11
echo "moved $i; golden chains: 12"
