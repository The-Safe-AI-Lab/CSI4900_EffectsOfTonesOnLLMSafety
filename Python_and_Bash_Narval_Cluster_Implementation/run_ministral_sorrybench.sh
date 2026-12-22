#!/bin/bash
#SBATCH --job-name=ministral-sorrybench
#SBATCH --account=def-<allocation>
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-08:00
#SBATCH --output=%x-%j.out

ACCOUNT=def-<allocation>
module load python/3.11
source ~/honours_env/bin/activate

export HF_HOME=~/projects/$ACCOUNT/$USER/hf_cache
export HF_HUB_OFFLINE=1          
export HF_DATASETS_OFFLINE=1

nvidia-smi                      

python ministral_sorrybench.py \
    --user-tones none default polite rude \
    --model-tones none default polite rude \
    --batch-size 16 --outdir results
