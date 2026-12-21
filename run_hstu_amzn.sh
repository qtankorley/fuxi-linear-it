#!/bin/bash
#SBATCH --job-name=datasetDiag
#SBATCH --nodes=1
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=quaye@uni-hildesheim.de
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:0

source ~/miniconda3/etc/profile.d/conda.sh
conda activate fuxi_env

DYNAMIC_PORT=$(( 10000 + ($(echo $SLURM_JOBID | tail -c 5) % 20000) ))

echo "Assigned MASTER_PORT: $DYNAMIC_PORT for Job ID: $SLURM_JOB_ID"

python datasetDiag.py
# CUDA_VISIBLE_DEVICES=0 python main.py \
#   --gin_config_file=configs/amzn-beauty/hstu-2b-l50-b64x2.gin \
#   --master_port=$DYNAMIC_PORT


