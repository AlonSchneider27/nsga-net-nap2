#!/bin/bash
## Final guided table, learning-curve baselines (Alon 2026-12-13: "rerun at 375 and keep the 500 runs as an extra row"). Main pool only (no golden).
## 1. interval 75 (5 x 75 = 375 mb = nap2's budget): sotl, sotl_e, early_stop, lce_m, lc_pfn x c10, c100, in16 x 4 GA seeds = 60 runs
## 2. interval 100 (500 mb, the October budget) on in16 only, CLEAN images: 5 x 4 = 20 runs (CIFAR 500-mb runs exist: research_v2/guided)
## Flags .state_fg/<name> hold the job id; a name that has a flag is skipped (rerun: delete the flag).
set -euo pipefail
H=/home/alonshn/newNSGA/sh_files/nap2_ablation; cd $H; mkdir -p .state_fg /home/alonshn/LOGS/final_guided
MAIN=$(grep -m1 '^MAIN=' p6_launch.sh | cut -d'"' -f2); MAINW=${MAIN/rtx_3090|rtx_4090/rtx_3090|rtx_4090|rtx_2080|rtx_6000}; MAINW=${MAINW/--exclude=/--exclude=ise-2080-03,cs-2080-01,cs-2080-05,dt-2080-19,}
n=0
sub() { local m=$1 d=$2 s=$3 iv=$4 name=FG_${1}_${2}_iv${4}_s$3; [[ -f .state_fg/$name ]] && return 0
  sbatch --parsable $MAINW --time 0-10:00:00 --job-name $name sbatch_fg_baseline.sh $m $d $s $iv > .state_fg/$name 2>/dev/null; n=$((n+1)); }
for d in in16 c10 c100; do for m in sotl sotl_e early_stop lce_m lc_pfn; do for s in 42 123 456 789; do sub $m $d $s 75; done; done; done
for m in sotl sotl_e early_stop lce_m lc_pfn; do for s in 42 123 456 789; do sub $m in16 $s 100; done; done
echo "submitted $n; flags: $(ls .state_fg | wc -l); empty: $(find .state_fg -empty | wc -l)"
