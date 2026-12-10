#!/bin/bash
#SBATCH --job-name=cnn1d-npad
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=execucao-npad/resultados/cnn1d/slurm-%j.out
#SBATCH --error=execucao-npad/resultados/cnn1d/slurm-%j.err

set -euo pipefail

echo "=========================================="
echo "TREINAMENTO CNN 1D - NPAD"
echo "=========================================="

cd "$HOME/trabalho-dl"

module load softwares/python/3.10.5-gnu8

unset PYTHONPATH

source .venv/bin/activate

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job ID: $SLURM_JOB_ID"
echo "Nó: $(hostname)"
echo "CPUs alocadas: $SLURM_CPUS_PER_TASK"

python --version

python -c "import torch; print('PyTorch:', torch.__version__); print('Threads:', torch.get_num_threads())"

python execucao-npad/scripts/03_train_cnn_npad.py

echo "=========================================="
echo "EXECUÇÃO FINALIZADA"
echo "=========================================="
EOF
