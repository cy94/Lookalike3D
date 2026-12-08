#!/bin/bash
# Example SLURM job for training (adapt partition / resources to your cluster).
#SBATCH --job-name=lookalike3d_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/lookalike3d_train_%j.log

# activate your environment here, e.g. conda activate lookalike3d
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT=/path/to/3dtwins}
python train.py data.root=$DATA_ROOT general.experiment_name=lookalike3d_${SLURM_JOB_ID} "$@"
