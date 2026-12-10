#!/bin/bash
#SBATCH --job-name=stage2-gpu
#SBATCH --partition=gpu-4-a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=execucao-npad/slurm-gpu-stage2-%j.out
#SBATCH --error=execucao-npad/slurm-gpu-stage2-%j.err

set -euo pipefail

cd "$HOME/trabalho-dl"

MODEL="${MODEL:-}"
case "$MODEL" in
    cnn)
        TRAIN_SCRIPT="execucao-npad/scripts/03_train_cnn_npad.py"
        MODEL_OUTPUT_NAME="cnn1d"
        ;;
    patch16)
        TRAIN_SCRIPT="execucao-npad/scripts/06_train_transformer_npad.py"
        MODEL_OUTPUT_NAME="transformer_patch16"
        ;;
    fullres)
        TRAIN_SCRIPT="execucao-npad/scripts/06_train_transformer_fullres_npad.py"
        MODEL_OUTPUT_NAME="transformer_fullres"
        ;;
    *)
        echo "Defina MODEL como cnn, patch16 ou fullres." >&2
        exit 2
        ;;
esac

GPU_RUN_ID="${GPU_RUN_ID:-job-${SLURM_JOB_ID}}"
if [[ ! "$GPU_RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "GPU_RUN_ID aceita somente letras ASCII, numeros, ponto, hifen e underscore." >&2
    exit 2
fi

RESUME="${RESUME:-0}"
if [[ "$MODEL" == "cnn" && "$RESUME" == "1" ]]; then
    echo "A CNN nao implementa retomada de checkpoint; use um novo GPU_RUN_ID." >&2
    exit 2
fi

NPAD_OUTPUT_DIR="$PWD/execucao-npad/resultados/gpu_runs/$GPU_RUN_ID/$MODEL_OUTPUT_NAME"
if [[ -d "$NPAD_OUTPUT_DIR" ]] \
    && [[ -n "$(find "$NPAD_OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]] \
    && [[ "$RESUME" != "1" ]]; then
    echo "A pasta de saida ja contem arquivos: $NPAD_OUTPUT_DIR" >&2
    echo "Escolha outro GPU_RUN_ID ou use RESUME=1 para Transformers." >&2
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
export REQUIRE_CUDA=1
export NPAD_OUTPUT_DIR
export RESUME

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Modelo: $MODEL"
echo "GPU_RUN_ID: $GPU_RUN_ID"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
echo "CPUs alocadas: $SLURM_CPUS_PER_TASK"
echo "Resultados: $NPAD_OUTPUT_DIR"
echo "Python: $(command -v python)"
python -c 'import torch; print(f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}"); assert torch.cuda.is_available(), "CUDA indisponivel no ambiente .venv-gpu"; print(f"GPU: {torch.cuda.get_device_name(0)}")'

python -u "$TRAIN_SCRIPT"
