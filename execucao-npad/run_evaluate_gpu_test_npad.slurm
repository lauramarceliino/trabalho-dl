#!/bin/bash
#SBATCH --job-name=evaluate-gpu-test
#SBATCH --partition=gpu-4-a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=execucao-npad/slurm-evaluate-gpu-test-%j.out
#SBATCH --error=execucao-npad/slurm-evaluate-gpu-test-%j.err

set -euo pipefail

cd "$HOME/trabalho-dl"

GPU_RUN_ID="${GPU_RUN_ID:-}"
if [[ -z "$GPU_RUN_ID" || ! "$GPU_RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Defina GPU_RUN_ID com letras ASCII, numeros, ponto, hifen ou underscore." >&2
    exit 2
fi

module load softwares/python/3.10.5-gnu8
unset PYTHONPATH
if [[ ! -f .venv-gpu/bin/activate ]]; then
    echo "Ambiente GPU nao encontrado: $PWD/.venv-gpu" >&2
    exit 2
fi
source .venv-gpu/bin/activate

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export GPU_RUN_ID

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU_RUN_ID: $GPU_RUN_ID"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
echo "Python: $(command -v python)"
python -c 'import torch; print(f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}"); assert torch.cuda.is_available(), "CUDA indisponivel"; print(f"GPU: {torch.cuda.get_device_name(0)}")'

python -u execucao-npad/scripts/07_evaluate_test.py
