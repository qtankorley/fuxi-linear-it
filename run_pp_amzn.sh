#!/bin/bash
#SBATCH --job-name=prep_amzn
#SBATCH --nodes=1
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=quaye@uni-hildesheim.de
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:0

source ~/miniconda3/etc/profile.d/conda.sh
conda activate fuxi_env

python preprocess_public_data.py


