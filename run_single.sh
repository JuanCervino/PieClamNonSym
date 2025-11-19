#!/bin/bash
#SBATCH --job-name directed_texas_ieclam_
#SBATCH -o directed_texas_ieclam_%j.log
#SBATCH --partition=cpu-gpu-v100        # Partition name
#SBATCH --gres=gpu:1                 # Request 1 GPU

nvcc --version
nvidia-smi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pieclam_directed

echo "Running with model_name=$1 and ds_name=$2 and s_reg=$3 dim_feats=$4" 

python -u ~/Github/PieClam/experiments/scripts/link_prediction/hypers_search/hypers_search_splits.py \
 --use_wandb \
 --model_name $1 \
 --ds_name $2 \
 --s_reg $3 \
 --dim_feats $4 \
 --test_only \
 --n_reps 1 \
 --densify \
 --n_iters_feats 20000

#  --n_iters_prior 5000 \
#  --n_iters_feat 5000 \
