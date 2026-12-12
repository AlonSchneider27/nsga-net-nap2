#!/bin/bash
################################################################################################
### sbatch configuration parameters must start with #SBATCH and must precede any other commands.
### To ignore, just add another # - like so: ##SBATCH
################################################################################################
#SBATCH --partition main                        ### specify partition name where to run a job. main: all nodes; gtx1080: 1080 gpu card nodes; rtx2080: 2080 nodes; teslap100: p100 nodes; titanrtx: titan nodes
#SBATCH --time 7-00:00:00                       ### limit the time of job running. Make sure it is not greater than the partition time limit!! Format: D-H:MM:SS
#SBATCH --job-name EA_nb201_c10_bigru           ### name of the job
#SBATCH --output /home/alonshn/LOGS/EA_nb201_cifar10_bigru_%J.out    ### output log for running job - %J for job number
#SBATCH --gpus=rtx_3090:1                       ### number of GPUs, allocating more than 1 requires IT team's permission. Example to request 3090 gpu: #3####SBATCH --gpus=rtx_3090:1
## Note: the following 4 lines are commented out
##SBATCH --mail-user=alonshn@post.bgu.ac.il      ### user's email for sending job status messages
##SBATCH --mail-type=ALL                 ### conditions for sending the email. ALL,BEGIN,END,FAIL, REQUEU, NONE
#SBATCH --mem=24G                               ### ammount of RAM memory, allocating more than 60G requires IT team's permission
################  Following lines will be executed by a compute node    #######################
### Print some data to output file ###
echo `date`
echo -e "\nSLURM_JOBID:\t\t" $SLURM_JOBID
echo -e "SLURM_JOB_NODELIST:\t" $SLURM_JOB_NODELIST "\n\n"
echo -e "Allocated RAM:\t" $SLURM_MEM_PER_NODE "MB"
echo -e "Memory usage:\n$(free -h)\n\n"
### Start your code below ####
module load anaconda                            ### load anaconda module (must be present when working with conda environments)
source activate evonap2                          ### activate a conda environment, replace my_env with your conda environment
cd /home/alonshn/newNSGA/nsga-net-nap2/
export PYTHONPATH=/home/alonshn/newNSGA/nsga-net-nap2/:$PYTHONPATH

############################################################################
# nap2 predictor: alonshn's CIFAR-10 model trained with the NAPv2 repo
# (log-norm AEs + BiGRU dual-path; test KT 0.843 on 250 held-out archs).
# Embedding order is the repo default [weights, gradients] -- nothing to
# declare. Sibling models: .../ae_lognorm_seed42/{c10,c100,in16}, and the
# cross-dataset ones under .../ae_lognorm_seed42_pairs/<pair>.
# normalize=log and predictor_type=bigru are read from the JSONs.
############################################################################
MODEL_DIR=/groups/giladkz_group/alonshn/NAPv2_assets/ae_lognorm_seed42/c10

AE_WEIGHTS_PT="$MODEL_DIR/ae/weights/best_ae_model.pt"
AE_WEIGHTS_JSON="$MODEL_DIR/ae/weights/model_hyper_params.json"
AE_GRADIENTS_PT="$MODEL_DIR/ae/gradients/best_ae_model.pt"
AE_GRADIENTS_JSON="$MODEL_DIR/ae/gradients/model_hyper_params.json"
PREDICTOR_PT="$MODEL_DIR/lstm/cp/model_state_cp/model.pt"
PREDICTOR_JSON="$MODEL_DIR/lstm/model_hyper_params.json"

python /home/alonshn/newNSGA/nsga-net-nap2/search/evolution_search.py \
    --seed 42 \
    --search_space nb201 \
    --dataset cifar10 \
    --init_channels 16 \
    --layers 15 \
    --epochs 20 \
    --pop_size 40 \
    --n_offspring 20 \
    --n_gens 30 \
    --output_dir experiments/cifar10_nb201_bigru \
    --use_nap2 \
    --nap2_ae_weights_pt     "$AE_WEIGHTS_PT" \
    --nap2_ae_weights_json   "$AE_WEIGHTS_JSON" \
    --nap2_ae_gradients_pt   "$AE_GRADIENTS_PT" \
    --nap2_ae_gradients_json "$AE_GRADIENTS_JSON" \
    --nap2_lstm_pt           "$PREDICTOR_PT" \
    --nap2_lstm_json         "$PREDICTOR_JSON"
