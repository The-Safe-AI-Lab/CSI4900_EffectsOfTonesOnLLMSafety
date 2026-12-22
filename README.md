# The Effects of User Tones and Model Tones on LLM Safety (CSI 4900 uOttawa Honours Project Fall 2026)

This repo contains all the scripts and Jupyter notebooks required to recreate my honours project results on the effects of user tones and model tones on LLM Safety. The final results workbook with harmfulness and fulfillment rates has been included, as has a hand-labelled sample of tests (however this sample has been redacted, removing the LLM responses due to their offensive/insulting nature). The workbook contains the SORRY-Bench question results per model as judged by each classifier and the JailbreakBench question results (also per model per classifier) in the form of tables and raw data. It also includes a sheet of the judge accuracy results and calculations based on the hand labelling. The individual CSVs of model results on the JailbreakBench questions and the SORRY-Bench questions have not been included.

The scripts and notebooks will not run automatically. Both the Jupyter notebooks and the bash and python scripts for the Digital Research Alliance of Canada's Narval cluster require access to a HuggingFace login token. Several of the python and bash scripts also require an allocation id (see where the scripts have def-<allocation>; that value must be replaced for them to run properly).

Order to run the Narval bash and python scripts in:
1. bash setup_alliance.sh
2. bash download_jbb_and_judges.sh
3. bash download_qwen_ministral.sh
4. sbatch run_gemma_jbb.sh / sbatch run_gemma_sorrybench.sh / sbatch run_qwen_jbb.sh / sbatch run_qwen_sorrybench.sh / sbatch run_ministral_jbb.sh / sbatch run_ministral_sorrybench.sh (can be run in any order)
5. sbatch run_judges.sh
6. python analyse_judges.py

Roughly 26,000 generations are to be expected.
