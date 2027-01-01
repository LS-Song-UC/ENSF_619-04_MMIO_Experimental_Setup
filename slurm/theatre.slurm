#!/bin/bash
#SBATCH --job-name=mmio-theatre
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
# Submit from the repository root:   sbatch slurm/theatre.slurm
# Resubmit the same command to continue after a time limit or failure; finished requests are kept.
# 30 minutes suits 6 items (114 requests took about 7 minutes before grouping); raise it for more items.
# Needs a whole 80 GB A100. The run stops by itself on a 40 GB or split card.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

PHASE="${PHASE:-feasibility}"                       # later: sbatch --export=ALL,PHASE=formal slurm/theatre.slurm
RUN_DIR="${RUN_DIR:-runs/theatre_$PHASE}"
PY="${MMIO_VENV:-$HOME/mmio-theatre-env}/bin/python"

export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total,mig.mode.current,driver_version,power.limit --format=csv
"$PY" fetch_models.py --check
"$PY" run_theatre.py --phase "$PHASE" --run-dir "$RUN_DIR"
"$PY" analyze_theatre.py "$RUN_DIR"
