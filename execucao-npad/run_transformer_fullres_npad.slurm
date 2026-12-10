#!/bin/bash
#SBATCH --job-name=transformer-fullres
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=execucao-npad/resultados/transformer_fullres_2dias/slurm-%j.out
#SBATCH --error=execucao-npad/resultados/transformer_fullres_2dias/slurm-%j.err

set -euo pipefail

cd "$HOME/trabalho-dl"

module load softwares/python/3.10.5-gnu8
unset PYTHONPATH
source .venv/bin/activate

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export RESUME="${RESUME:-0}"

python -u execucao-npad/scripts/06_train_transformer_fullres_npad.py
