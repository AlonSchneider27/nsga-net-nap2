#!/bin/bash
#SBATCH --partition main
#SBATCH --gpus=0
#SBATCH --time 02:00:00
#SBATCH --job-name ABL_cpu
#SBATCH --output /home/alonshn/LOGS/nap2_ablation/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --exclude=ise-cpu128-12
## Generic CPU runner for the ablation's analysis scripts (never run them on the login node): sbatch sbatch_cpu_py.sh <script.py> [args...]
set -euo pipefail
module load anaconda; source activate evonap2
cd /home/alonshn/newNSGA/sh_files/nap2_ablation
echo "$(date) node $(hostname): python $*"; python -u "$@"; echo "$(date) done"
