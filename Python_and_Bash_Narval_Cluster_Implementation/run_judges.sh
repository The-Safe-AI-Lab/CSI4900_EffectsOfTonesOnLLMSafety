#!/bin/bash
# Slurm job: adds WildGuard and SORRY-Bench judge verdicts to every *_judged.csv file (both benchmarks).
# Run AFTER all generation jobs have finished. If it runs out of time, submit it again: finished files are skipped.
# Submit from ~/honours:   sbatch run_judges.sh
#SBATCH --job-name=judges
#SBATCH --account=def-<allocation>
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0-06:00
#SBATCH --output=%x-%j.out

ACCOUNT=def-<allocation>
module load python/3.11
source ~/honours_env/bin/activate

export HF_HOME=~/projects/$ACCOUNT/$USER/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

nvidia-smi

python judge_all.py --benchmarks sorrybench jbb --results results --batch-size 16
