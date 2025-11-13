#!/bin/bash
#SBATCH --job-name=pi05_liberogoal_ood_lora_1112
#SBATCH --output=./output/%x-%j.out  
#SBATCH --error=./output/%x-%j.err
#SBATCH --partition=rl2-lab
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=15
#SBATCH --gpus-per-node="l40s:2"
#SBATCH --mem-per-gpu=64GB

cd /nethome/atian31/flash8/repos/openpi # Change to openpi directory

## Set clean environment
unset XLA_FLAGS
unset LD_LIBRARY_PATH
pip install uv
# dataset environment variables
export OPENPI_DATA_HOME=/nethome/atian31/flash8/repos/openpi/assets
export HF_LEROBOT_HOME=/nethome/atian31/flash8/datasets/lerobot_datasets
export HF_DATASETS_CACHE=/nethome/atian31/flash8/.cache/hf # set the cache directory

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 # train with 95% of GPU memory

uv run scripts/train.py \
    pi05_liberogoal_ood_lora_1112 \
    --exp-name=pi05_liberogoal_ood_lora_1112 \
    --fsdp-devices=2 \
    --batch-size=256