#!/bin/bash
#SBATCH --job-name=FL_setting
#SBATCH --output=logs/FL_setting_%j.out
#SBATCH --error=logs/FL_setting_%j.err
#SBATCH --time=5:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --exclude=

# Load modules (if needed)
module load mamba

# Activate conda/mamba environment
mamba activate FL  # replace with your mamba environment name

cd /home/user/src
# Run the training script
python -m detection.transformer --num_clients 5 --num_rounds 15 --epochs 3 --mu 0.1 --balanced 1
r