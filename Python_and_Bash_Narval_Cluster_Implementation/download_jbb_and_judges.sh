#!/bin/bash

set -e

ACCOUNT=def-<allocation>
module load python/3.11
source ~/honours_env/bin/activate
export HF_HOME=~/projects/$ACCOUNT/$USER/hf_cache

hf auth whoami >/dev/null 2>&1 || hf auth login

hf download JailbreakBench/JBB-Behaviors --repo-type dataset
hf download allenai/wildguard
hf download sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406

# Quick checks that everything runs (no GPU or models needed)
python gemma_sorrybench.py --benchmark jbb --user-tones none rude --model-tones none rude --dry-run --limit 5 --outdir dry_run_test
python judge_all.py --benchmarks jbb --models gemma --results dry_run_test --dry-run
echo
echo "Downloads complete. Next: submit the three run_*_jbb.sh jobs (see the instructions)."
