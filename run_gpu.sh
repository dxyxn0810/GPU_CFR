#!/bin/bash
# Run every experiment on one GPU node of the class cluster:  sbatch run_gpu.sh
# CPU configurations run on the same node, so CPU and GPU timings share hardware.
# GPU configurations include the cuSPARSE baseline and the O1-O4 ablation (cfr_optimized.py).
#SBATCH -J cfr-matrix
#SBATCH -p class2
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH -o slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
PY=.venv/bin/python

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY experiments.py validate
$PY experiments.py runtime
$PY experiments.py convergence   # cpu64, gpu64, gpu32 and the O1-O4 versions
$PY experiments.py plot
