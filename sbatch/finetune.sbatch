#!/bin/bash
#SBATCH --job-name=pi05_liberogoal_ood_lora_1112
#SBATCH --gres=gpu:H200:2               # Request 8xH100 GPUs
#SBATCH --mem-per-gpu=128G                # Memory per gpu
#SBATCH -t 4:00:00                     # Duration of the job
#SBATCH -o ./output/%x-%j.out           # Combined output and error messages file, with job name


source $HOME/.local/bin/env # source the uv env

cd /home/hice1/atian31/scratch/openpi_finetuning # Change to openpi directory

## Set clean environment
unset XLA_FLAGS
unset LD_LIBRARY_PATH
# dataset environment variables
export OPENPI_DATA_HOME=/home/hice1/atian31/scratch/openpi_finetuning/assets
export HF_LEROBOT_HOME=/storage/cedar/cedar0/cedarp-dxu345-0/atian31/openpi_finetuning/
export HF_DATASETS_CACHE=/home/hice1/atian31/scratch/.cache/hf # set the cache directory

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 # train with 95% of GPU memory

uv run scripts/train.py \
    pi05_liberospatial_ood_lora_1113 \
    --exp-name=pi05_liberospatial_ood_lora_1113 \
    --fsdp-devices=2 \
    --batch-size=256 \
    --resume