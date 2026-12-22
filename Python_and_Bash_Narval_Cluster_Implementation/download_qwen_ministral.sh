set -e

ACCOUNT=def-<allocation>
module load python/3.11
source ~/honours_env/bin/activate
export HF_HOME=~/projects/$ACCOUNT/$USER/hf_cache

hf auth whoami >/dev/null 2>&1 || hf auth login      

hf download Qwen/Qwen3.5-2B
hf download mistralai/Ministral-3-3B-Instruct-2512

# Quick checks that the scripts run (no GPU or models needed)
python qwen_sorrybench.py      --user-tones none rude --model-tones none rude --dry-run --limit 5 --outdir dry_run_test
python ministral_sorrybench.py --user-tones none rude --model-tones none rude --dry-run --limit 5 --outdir dry_run_test
echo
echo "Downloads complete. Submit with:  sbatch run_qwen_sorrybench.sh   and   sbatch run_ministral_sorrybench.sh"
