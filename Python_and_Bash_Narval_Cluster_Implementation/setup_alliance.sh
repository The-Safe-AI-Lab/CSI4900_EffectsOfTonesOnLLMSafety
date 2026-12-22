#!/bin/bash

set -e

ACCOUNT=def-<allocation>
PROJECT_DIR=~/projects/$ACCOUNT/$USER
ENV_DIR=~/honours_env

module load python/3.11          
if [ ! -d "$ENV_DIR" ]; then
    virtualenv --no-download "$ENV_DIR"
fi
source "$ENV_DIR/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index torch pandas tqdm                 
pip install transformers==5.22.2 accelerate              

export HF_HOME=$PROJECT_DIR/hf_cache
mkdir -p "$HF_HOME"
echo "Paste your Hugging Face token when asked (it needs access to Llama Guard and SORRY-Bench)."
hf auth login || huggingface-cli login

python - <<'EOF'
from huggingface_hub import snapshot_download, hf_hub_download
for repo in ["google/gemma-4-E2B-it", "meta-llama/Llama-Guard-3-1B"]:
    print("Downloading", repo)
    snapshot_download(repo)
path = hf_hub_download("sorry-bench/sorry-bench-202503", "question.jsonl", repo_type="dataset")
print("SORRY-Bench questions saved at", path)
EOF

python gemma_sorrybench.py --user-tones none rude --model-tones none rude --dry-run --limit 5 --outdir dry_run_test
echo
echo "Setup complete. Submit the real run with:  sbatch run_gemma_sorrybench.sh"
