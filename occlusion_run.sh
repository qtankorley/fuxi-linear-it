#!/bin/bash
#SBATCH --job-name=fuxi_occ
#SBATCH --nodes=1
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --mail-user=quaye@uni-hildesheim.de
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate fuxi_env

python occlusion_test.py \
  --gin_config_file="configs/kuairand-27k/linear-4b-l1024-b64x2.gin" \
  --ckpt_path="ckpts/kuairand-27k-l512/FuXi-Linear-b4-h4-dqk32-dv32-lsilud0.5-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-ddp2-b8-lr0.001-wu0-wd0-2026-09-28_ep100" \
  --k_masked=3
