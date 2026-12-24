#!/bin/bash
#SBATCH --output /home/alonshn/LOGS/final_guided/%x_%j.out
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --requeue
## Final guided table (Alon 2026-12-13): baseline-method-guided GA, same GA as the nap2 runs (pop 40, 20 offspring, 30 gens = 620 evaluations, --epochs 0).
## Same command as sh_files/research_v2/seed_<S>/sbatch_guided_<method>_<tgt>.sh, but ImageNet16 reads the CLEAN images.
## Usage: sbatch <pool opts> --job-name FG_<method>_<tgt>_s<S> sbatch_fg_baseline.sh <method> <c10|c100|in16> <GA seed> [interval] [snapshots, default 5]
## interval (learning-curve methods only) = mini-batches per snapshot, 5 snapshots: 75 -> 375 mb (= nap2's budget), 100 -> 500 mb (the October budget).
## Budget = interval x snapshots. Out experiments/final_guided/baselines[_iv<interval>][_k<snapshots if not 5>]/<method>/<tgt>/seed_<S>/search-*
set -euo pipefail
METHOD=${1:?method}; DS=${2:?tgt}; SEED=${3:?GA seed}; IV=${4:-}; K=${5:-5}; KT=; [[ $K == 5 ]] || KT=_k$K
[[ -n $IV ]] && export LC_SNAPSHOT_INTERVAL=$IV
echo "$(date) SLURM_JOBID=$SLURM_JOBID node=$SLURM_JOB_NODELIST method=$METHOD tgt=$DS ga_seed=$SEED interval=${IV:-default} snapshots=$K"; nvidia-smi -L || true
case $DS in
  c100) DARGS=(--dataset cifar100) ;;
  c10)  DARGS=(--dataset cifar10) ;;
  in16) DARGS=(--dataset ImageNet16-120 --data /groups/giladkz_group/alonshn/ImageNet16-120_clean) ;;
  *) echo "bad tgt $DS" >&2; exit 1 ;;
esac
module load anaconda; source activate evonap2
cd /home/alonshn/newNSGA/nsga-net-nap2; export PYTHONPATH=/home/alonshn/newNSGA/nsga-net-nap2:${PYTHONPATH:-}
OUT=/home/alonshn/newNSGA/experiments/final_guided/baselines${IV:+_iv$IV}$KT/$METHOD/$DS/seed_$SEED; mkdir -p $OUT
python search/evolution_search.py \
    --seed $SEED --search_space nb201 "${DARGS[@]}" \
    --init_channels 16 --layers 15 --epochs 0 \
    --pop_size 40 --n_offspring 20 --n_gens 30 \
    --save "${DS}_${METHOD}_s${K}${IV:+iv$IV}_e0_seed$SEED" --output_dir $OUT \
    --nap2_steps $K --fitness "" --fitness_objective $METHOD \
    --lcpfn_ckpt /home/alonshn/newNSGA/nsga-net-nap2/trained_models/lcpfn/pfn_EPOCH1000_EMSIZE512_NLAYERS12_NBUCKETS1000.pt
echo "$(date) GA $METHOD $DS seed $SEED done"
