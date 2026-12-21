#!/bin/bash
#SBATCH --job-name=sas_kuairand_1024_seed100
#SBATCH --nodes=1
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=quaye@uni-hildesheim.de
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2

source ~/miniconda3/etc/profile.d/conda.sh
conda activate fuxi_env

export NCCL_SOCKET_IFNAME=lo

DYNAMIC_PORT=$(( 10000 + ($(echo $SLURM_JOBID | tail -c 5) % 20000) ))

python main.py \
  --gin_config_file=configs/kuairand-27k/sasrec-4b-l1024-b64x2seed100.gin \
  --master_port=$DYNAMIC_PORT