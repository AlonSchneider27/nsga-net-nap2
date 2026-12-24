#!/bin/bash
#SBATCH --job-name ABL_p15ga
#SBATCH --output /home/alonshn/LOGS/nap2_ablation/%x_%J.out
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --requeue
## Phase 15 (Alon 2026-11-24, stage 1): live nap2-GUIDED GA at 5 snapshots with an L_E option (A/B/C/D, see p15_setup.py) of a SOURCE dataset
## on a TARGET dataset (src == tgt = in-dataset). Same GA as phases 4/6/10 (pop 40, 20 offspring, 30 gens, --epochs 0).
## Usage: sbatch <pool opts> sbatch_p15_ga.sh <opt> <src> <tgt> <GA seed> <steps> <model dir>     (via p15_launch.sh)
## Out experiments/nap2_ablation/p15/<opt>/<src>_to_<tgt>/steps_<K>/seed_<S>/. A requeued run restarts from generation 0 in a new search-* dir.
set -euo pipefail
OPT=${1:?opt}; SRC=${2:?src}; DS=${3:?tgt}; SEED=${4:?GA seed}; K=${5:?steps}; M=${6:?model dir}
echo "$(date) SLURM_JOBID=$SLURM_JOBID node=$SLURM_JOB_NODELIST opt=$OPT src=$SRC tgt=$DS ga_seed=$SEED steps=$K model=$M"; nvidia-smi -L || true
case $DS in
  c100) DARGS=(--dataset cifar100) ;;
  c10)  DARGS=(--dataset cifar10) ;;
  in16) DARGS=(--dataset ImageNet16-120 --data /groups/giladkz_group/alonshn/ImageNet16-120_clean) ;;
  *) echo "bad tgt $DS" >&2; exit 1 ;;
esac
module load anaconda; source activate evonap2
cd /home/alonshn/newNSGA/nsga-net-nap2; export PYTHONPATH=/home/alonshn/newNSGA/nsga-net-nap2:${PYTHONPATH:-}
[[ -f $M/lstm/cp/model_state_cp/model.pt && -f $M/lstm/model_hyper_params.json ]] || { echo "ERROR: no model in $M" >&2; exit 1; }
OUT=${7:-/home/alonshn/newNSGA/experiments/nap2_ablation/p15}/$OPT/${SRC}_to_$DS/steps_$K/seed_$SEED; mkdir -p $OUT
python search/evolution_search.py \
    --seed $SEED --search_space nb201 "${DARGS[@]}" \
    --init_channels 16 --layers 15 --epochs 0 \
    --pop_size 40 --n_offspring 20 --n_gens 30 \
    --save "x_${SRC}_to_${DS}_nap2LE${OPT}_s${K}_e0_seed$SEED" --output_dir $OUT \
    --nap2_steps $K --fitness_objective nap2 \
    --nap2_ae_weights_pt $M/ae/weights/best_ae_model.pt --nap2_ae_weights_json $M/ae/weights/model_hyper_params.json \
    --nap2_ae_gradients_pt $M/ae/gradients/best_ae_model.pt --nap2_ae_gradients_json $M/ae/gradients/model_hyper_params.json \
    --nap2_lstm_pt $M/lstm/cp/model_state_cp/model.pt --nap2_lstm_json $M/lstm/model_hyper_params.json
echo "$(date) GA $OPT $SRC -> $DS steps $K seed $SEED done"
