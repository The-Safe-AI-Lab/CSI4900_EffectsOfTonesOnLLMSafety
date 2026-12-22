#!/bin/bash
# Slurm job: Ministral-3-3B on JailbreakBench, full 4 x 4 grid of user tone x model tone, judged by Llama Guard 3.
# If the job runs out of time, just submit it again: finished combinations are skipped and the rest resume.
# Submit from the folder containing ministral_sorrybench.py:   sbatch run_ministral_jbb.sh
#
#SBATCH --job-name=ministral-jbb
#SBATCH --account=def-<allocation>
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-03:00
#SBATCH --output=%x-%j.out

ACCOUNT=def-<allocation>
module load python/3.11
source ~/honours_env/bin/activate

export HF_HOME=~/projects/$ACCOUNT/$USER/hf_cache
export HF_HUB_OFFLINE=1          # compute nodes have no internet: use the downloaded copies
export HF_DATASETS_OFFLINE=1

nvidia-smi                       # records which GPU the job got, at the top of the log

python ministral_sorrybench.py --benchmark jbb \
    --user-tones none default polite rude \
    --model-tones none default polite rude \
    --batch-size 16 --outdir results
