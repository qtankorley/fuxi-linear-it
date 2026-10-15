#!/bin/bash
#SBATCH --job-name=mvl_200
#SBATCH --nodes=1
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=quaye@uni-hildesheim.de
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4

source ~/miniconda3/etc/profile.d/conda.sh
conda activate fuxi_env

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DYNAMIC_PORT=$(( 10000 + ($(echo $SLURM_JOBID | tail -c 5) % 20000) ))

echo "Assigned MASTER_PORT: $DYNAMIC_PORT for Job ID: $SLURM_JOB_ID"

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
  --gin_config_file=configs/ml-20m/linear-8b-b256x4.gin \
  --master_port=$DYNAMIC_PORT


