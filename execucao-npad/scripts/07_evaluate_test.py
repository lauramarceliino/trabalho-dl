"""Avalia CNN, Transformer patch16 e full-resolution no split de teste reservado."""

import math
import os
import platform
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "data_dr24" / "dataset.npz"
SPLIT_PATH = ROOT / "data" / "splits" / "splits.npz"
CNN_CHECKPOINT = ROOT / "execucao-npad" / "resultados" / "cnn1d" / "best_model.pth"
TRANSFORMER_CHECKPOINT = (
    ROOT
    / "execucao-npad"
    / "resultados"
    / "transformer_patch16"
    / "best_model.pth"
)
FULLRES_CHECKPOINT = (
    ROOT
    / "execucao-npad"
    / "resultados"
    / "transformer_fullres_2dias"
    / "best_model.pth"
)
OUTPUT_DIR = ROOT / "execucao-npad" / "resultados" / "avaliacao-teste-3-modelos"

GPU_RUN_ID = os.environ.get("GPU_RUN_ID")
GPU_MODE = GPU_RUN_ID is not None
GPU_MODEL_DIRS = {
    "CNN 1D": "cnn1d",
    "Transformer Encoder (patch16)": "transformer_patch16",
    "Transformer Encoder (full-resolution)": "transformer_fullres",
}
if GPU_RUN_ID is not None:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", GPU_RUN_ID):
        raise ValueError("GPU_RUN_ID contém caracteres inválidos.")
    GPU_RESULTS_DIR = (
        ROOT / "execucao-npad" / "resultados" / "gpu_runs" / GPU_RUN_ID
    )
    CNN_CHECKPOINT = GPU_RESULTS_DIR / GPU_MODEL_DIRS["CNN 1D"] / "best_model.pth"
    TRANSFORMER_CHECKPOINT = (
        GPU_RESULTS_DIR
        / GPU_MODEL_DIRS["Transformer Encoder (patch16)"]
        / "best_model.pth"
    )
    FULLRES_CHECKPOINT = (
        GPU_RESULTS_DIR
        / GPU_MODEL_DIRS["Transformer Encoder (full-resolution)"]
        / "best_model.pth"
    )
    OUTPUT_DIR = GPU_RESULTS_DIR / "evaluation_test"

THRESHOLD = 0.5
BATCH_SIZE = 8
TIMING_REPEATS = 5
NUM_THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
FULLRES_CONFIG = {
    "input_dim": 1,
    "d_model": 64,
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.3,
    "input_length": 2001,
}
TRAINING_TIMES = {
    "CNN 1D": {
        "seconds": 193.72,
        "source": "execucao-npad/resultados/cnn1d/slurm-2310441.out",
    },
    "Transformer Encoder (patch16)": {
        "seconds": 262.03,
        "source": "execucao-npad/resultados/transformer_patch16/slurm-2311880.out",
    },
    "Transformer Encoder (full-resolution)": {
        "seconds": 36030.15,
        "source": "execucao-npad/resultados/transformer_fullres_2dias/slurm-2312248.out",
    },
}


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo necessário não encontrado: {path}")


def get_training_times():
    if GPU_RUN_ID is None:
        return TRAINING_TIMES

    log_dir = ROOT / "execucao-npad"
    log_paths = sorted(
        log_dir.glob("slurm-gpu-stage2-*.out"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    training_times = {}
    for model_name, model_dir in GPU_MODEL_DIRS.items():
        output_marker = f"gpu_runs/{GPU_RUN_ID}/{model_dir}"
        for log_path in log_paths:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            if output_marker not in log_text or "TREINAMENTO CONCLUÍDO" not in log_text:
                continue
            match = re.search(
                r"Tempo de treinamento:\s*([0-9]+(?:\.[0-9]+)?)\s*segundos",
                log_text,
            )
            if match:
                training_times[model_name] = {
                    "seconds": float(match.group(1)),
                    "source": str(log_path.relative_to(ROOT)),
                }
                break
        if model_name not in training_times:
            raise FileNotFoundError(
                f"Não encontrei log de treinamento GPU concluído para "
                f"{model_name} em GPU_RUN_ID={GPU_RUN_ID}."
            )
    return training_times


def load_model(model, checkpoint_path, device, expected_config=None):
    """Carrega somente pesos do checkpoint, sem alterar ou salvar arquivos."""
    started = time.perf_counter()
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Formato inesperado de checkpoint em {checkpoint_path}; "
            "era esperado um dicionário com model_state_dict."
        )

    if expected_config is not None:
        model_config = checkpoint.get("model_config")
        if model_config != expected_config:
            raise ValueError(
                f"Configuração inesperada no checkpoint {checkpoint_path}: "
                f"{model_config}"
            )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return time.perf_counter() - started, checkpoint


def infer_once(model, X, batch_size):
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            logits = model(X[start : start + batch_size])
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities).reshape(-1)


def benchmark_models(models, X, batch_size, repeats, device):
    """Usa um aquecimento e mede passagens completas com ordem alternada."""
    with torch.inference_mode():
        warmup_batch = X[: min(batch_size, len(X))]
        for model in models.values():
            model(warmup_batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    times = {name: [] for name in models}
    last_probabilities = {}
    names = list(models)

    for repeat in range(repeats):
        order = names if repeat % 2 == 0 else list(reversed(names))
        for name in order:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            probabilities = infer_once(models[name], X, batch_size)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times[name].append(time.perf_counter() - started)
            last_probabilities[name] = probabilities

    return times, last_probabilities


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return predictions, {
        "n_samples": int(len(y_true)),
        "threshold": THRESHOLD,
        "n_true_afp_ntp": int(np.sum(y_true == 0)),
        "n_true_pc": int(np.sum(y_true == 1)),
        "n_pred_afp_ntp": int(np.sum(predictions == 0)),
        "n_pred_pc": int(np.sum(predictions == 1)),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_confusion_matrix(y_true, predictions, title, path):
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Número de amostras")
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["AFP/NTP (0)", "PC (1)"],
        yticklabels=["AFP/NTP (0)", "PC (1)"],
        xlabel="Classe predita",
        ylabel="Classe real",
        title=title,
    )
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    require_file(DATA_PATH)
    require_file(SPLIT_PATH)
    require_file(CNN_CHECKPOINT)
    require_file(TRANSFORMER_CHECKPOINT)
    require_file(FULLRES_CHECKPOINT)

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"A pasta de saída já contém arquivos; nada será sobrescrito: {OUTPUT_DIR}"
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(NUM_THREADS)
    if GPU_MODE:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"GPU_RUN_ID={GPU_RUN_ID}, mas CUDA não está disponível no "
                f"ambiente atual (PyTorch={torch.__version__}, "
                f"CUDA do build={torch.version.cuda})."
            )
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    dataset = np.load(DATA_PATH, allow_pickle=False)
    splits = np.load(SPLIT_PATH, allow_pickle=False)
    required_data = {"g", "y", "kepid"}
    required_splits = {"train_idx", "val_idx", "test_idx"}
    if not required_data.issubset(dataset.files):
        raise ValueError(f"Arrays ausentes no dataset: {required_data - set(dataset.files)}")
    if not required_splits.issubset(splits.files):
        raise ValueError(f"Índices ausentes nos splits: {required_splits - set(splits.files)}")

    g = dataset["g"].astype(np.float32, copy=False)
    y_all = dataset["y"]
    kepid_all = dataset["kepid"]
    train_idx = splits["train_idx"].astype(np.int64, copy=False)
    val_idx = splits["val_idx"].astype(np.int64, copy=False)
    test_idx = splits["test_idx"].astype(np.int64, copy=False)

    for name, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        if idx.ndim != 1 or np.any(idx < 0) or np.any(idx >= len(y_all)):
            raise ValueError(f"Índices inválidos no split {name}.")
        if len(np.unique(idx)) != len(idx):
            raise ValueError(f"Há índices duplicados no split {name}.")
    if (
        np.intersect1d(train_idx, val_idx).size
        or np.intersect1d(train_idx, test_idx).size
        or np.intersect1d(val_idx, test_idx).size
    ):
        raise ValueError("Os splits de treino, validação e teste se sobrepõem.")

    # Confirma que o agrupamento por estrela também foi preservado.
    star_sets = [set(kepid_all[idx].tolist()) for idx in (train_idx, val_idx, test_idx)]
    if (
        star_sets[0] & star_sets[1]
        or star_sets[0] & star_sets[2]
        or star_sets[1] & star_sets[2]
    ):
        raise ValueError("Há estrelas compartilhadas entre os splits.")

    # O conjunto de teste é a única partição usada para inferência e métricas.
    X_test = torch.from_numpy(g[test_idx]).unsqueeze(1).to(device)
    y_test = y_all[test_idx].astype(np.int64, copy=False)
    kepid_test = kepid_all[test_idx]
    if set(np.unique(y_test).tolist()) != {0, 1}:
        raise ValueError("O conjunto de teste precisa conter as classes 0 e 1.")

    from models.cnn1d import CNN1D
    from models.transformer import (
        TransformerEncoderFullResolutionModel,
        TransformerEncoderModel,
    )

    models = {
        "CNN 1D": CNN1D(),
        "Transformer Encoder (patch16)": TransformerEncoderModel(
            patch_size=16,
            input_length=g.shape[1],
        ),
        "Transformer Encoder (full-resolution)": TransformerEncoderFullResolutionModel(
            **FULLRES_CONFIG
        ),
    }
    checkpoint_paths = {
        "CNN 1D": CNN_CHECKPOINT,
        "Transformer Encoder (patch16)": TRANSFORMER_CHECKPOINT,
        "Transformer Encoder (full-resolution)": FULLRES_CHECKPOINT,
    }
    expected_configs = {
        "Transformer Encoder (patch16)": {
            "patch_size": 16,
            "input_length": g.shape[1],
        },
        "Transformer Encoder (full-resolution)": FULLRES_CONFIG,
    }

    setup_load_seconds = {}
    checkpoint_metadata = {}
    for name, model in models.items():
        elapsed, checkpoint = load_model(
            model,
            checkpoint_paths[name],
            device,
            expected_configs.get(name),
        )
        setup_load_seconds[name] = elapsed
        checkpoint_metadata[name] = {
            "epoch": checkpoint.get("epoch", "indisponível"),
            "best_val_f1": checkpoint.get("best_val_f1", "indisponível"),
        }

    timings, probabilities = benchmark_models(
        models, X_test, BATCH_SIZE, TIMING_REPEATS, device
    )
    training_times = get_training_times()

    metrics_rows = []
    predictions_by_model = {}
    for name in models:
        predictions, metrics = calculate_metrics(y_test, probabilities[name])
        predictions_by_model[name] = predictions
        metrics_rows.append({"model": name, **metrics})

    pd.DataFrame(metrics_rows).to_csv(OUTPUT_DIR / "metrics_test.csv", index=False)

    predictions_frame = pd.DataFrame(
        {
            "dataset_index": test_idx,
            "kepid": kepid_test,
            "y_true": y_test,
            "cnn_probability_pc": probabilities["CNN 1D"],
            "cnn_prediction": predictions_by_model["CNN 1D"],
            "transformer_probability_pc": probabilities["Transformer Encoder (patch16)"],
            "transformer_prediction": predictions_by_model["Transformer Encoder (patch16)"],
            "transformer_fullres_probability_pc": probabilities[
                "Transformer Encoder (full-resolution)"
            ],
            "transformer_fullres_prediction": predictions_by_model[
                "Transformer Encoder (full-resolution)"
            ],
            "threshold": THRESHOLD,
        }
    )
    predictions_frame.to_csv(OUTPUT_DIR / "predictions_test.csv", index=False)

    confusion_filenames = {
        "CNN 1D": "confusion_matrix_cnn.png",
        "Transformer Encoder (patch16)": "confusion_matrix_transformer.png",
        "Transformer Encoder (full-resolution)": "confusion_matrix_transformer_fullres.png",
    }
    for name, predictions in predictions_by_model.items():
        save_confusion_matrix(
            y_test,
            predictions,
            f"{name} - Matriz de confusão (teste)",
            OUTPUT_DIR / confusion_filenames[name],
        )

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in models:
        fpr, tpr, _ = roc_curve(y_test, probabilities[name])
        auc = roc_auc_score(y_test, probabilities[name])
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Aleatório")
    ax.set(
        xlabel="Taxa de falsos positivos",
        ylabel="Taxa de verdadeiros positivos",
        title="Curvas ROC no conjunto de teste",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curve_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in models:
        precision, recall, _ = precision_recall_curve(y_test, probabilities[name])
        ap = average_precision_score(y_test, probabilities[name])
        ax.plot(recall, precision, label=f"{name} (AP = {ap:.3f})")
    ax.set(
        xlabel="Recall",
        ylabel="Precisão",
        title="Curvas Precision-Recall no conjunto de teste",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "precision_recall_comparison.png", dpi=300)
    plt.close(fig)

    metrics_frame = pd.DataFrame(metrics_rows)
    metrics_frame.set_index("model")[
        ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    ].plot(
        kind="bar",
        figsize=(11, 6),
        ylim=(0, 1),
        rot=12,
    )
    ax = plt.gca()
    ax.set(
        ylabel="Valor",
        title="Comparação dos modelos no conjunto de teste",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(
        ["Acurácia", "Precisão", "Recall", "F1-score", "ROC-AUC", "Average precision"]
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "metrics_comparison.png", dpi=300)
    plt.close()

    computational_rows = []
    for name, model in models.items():
        durations = np.asarray(timings[name], dtype=np.float64)
        train_info = training_times[name]
        computational_rows.append(
            {
                "model": name,
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "checkpoint_setup_load_seconds": setup_load_seconds[name],
                "inference_device": str(device),
                "cpu_threads": NUM_THREADS if device.type == "cpu" else math.nan,
                "gpu_name": (
                    torch.cuda.get_device_name(device)
                    if device.type == "cuda"
                    else ""
                ),
                "test_batch_size": BATCH_SIZE,
                "timing_repeats": TIMING_REPEATS,
                "mean_inference_seconds": float(durations.mean()),
                "std_inference_seconds": float(durations.std(ddof=1)),
                "mean_inference_seconds_per_sample": float(
                    durations.mean() / len(y_test)
                ),
                "training_seconds_from_slurm_log": train_info["seconds"],
                "training_time_source": train_info["source"],
                "training_time_comparability": (
                    "Tempos extraídos dos logs Slurm correspondentes a esta rodada."
                    if GPU_MODE
                    else "Os três logs informam CPU e 8 threads; equivalência dos "
                    "nós físicos não foi confirmada."
                ),
                "input_transfer_in_timing": False,
                "output_transfer_in_timing": device.type == "cuda",
                "peak_ram_mb": math.nan,
                "ram_measurement": (
                    "Não medida: o pico de RSS do processo misturaria os dois modelos; "
                    "não há medição isolada confiável neste script."
                ),
            }
        )
    pd.DataFrame(computational_rows).to_csv(
        OUTPUT_DIR / "computational_comparison.csv", index=False
    )

    timing_transfer_note = (
        "A entrada foi mantida na GPU antes da cronometragem; a cópia das "
        "probabilidades para CPU está incluída."
        if device.type == "cuda"
        else "Inferência em CPU; não há transferências entre dispositivos."
    )
    log_lines = [
        "AVALIAÇÃO FINAL NO CONJUNTO DE TESTE",
        f"Data/hora local: {time.strftime('%Y-%m-%d %H:%M:%S %z')}",
        f"Python: {platform.python_version()}",
        f"PyTorch: {torch.__version__}",
        f"NumPy: {np.__version__}",
        f"scikit-learn: {sklearn.__version__}",
        f"Dispositivo: {device}; threads CPU: {NUM_THREADS}",
        (
            f"GPU: {torch.cuda.get_device_name(device)}"
            if device.type == "cuda"
            else "GPU: não utilizada"
        ),
        f"Dataset: {DATA_PATH}",
        f"Splits: {SPLIT_PATH}",
        f"Índices de teste usados: {len(test_idx)}",
        f"Classes reais no teste: AFP/NTP={int(np.sum(y_test == 0))}, PC={int(np.sum(y_test == 1))}",
        f"Threshold fixo: {THRESHOLD}",
        f"Batch de inferência: {BATCH_SIZE}; repetições cronometradas: {TIMING_REPEATS}",
        "Warm-up: uma passada de um batch por modelo, não cronometrada.",
        "Tempo de inferência exclui criação do modelo e carregamento do checkpoint.",
        timing_transfer_note,
        f"Checkpoint CNN: {CNN_CHECKPOINT}",
        f"Checkpoint Transformer patch16: {TRANSFORMER_CHECKPOINT}",
        f"Checkpoint Transformer full-resolution: {FULLRES_CHECKPOINT}",
        "Arquiteturas: CNN1D; TransformerEncoderModel(patch_size=16, input_length=2001); "
        "TransformerEncoderFullResolutionModel(input_length=2001).",
        "RAM: não medida; ver computational_comparison.csv.",
        (
            "A avaliação GPU usa o mesmo split de teste já avaliado na etapa CPU; "
            "não se ajusta checkpoint nem threshold com os resultados do teste."
            if GPU_MODE
            else "Tempos históricos de treino foram copiados dos logs Slurm; a "
            "equivalência dos nós físicos não foi confirmada."
        ),
        "Metadados dos checkpoints:",
    ]
    for name, metadata in checkpoint_metadata.items():
        log_lines.append(
            f"  {name}: epoch={metadata['epoch']}, best_val_f1={metadata['best_val_f1']}, "
            f"setup/load={setup_load_seconds[name]:.6f}s"
        )
    for row in metrics_rows:
        log_lines.append(
            f"{row['model']}: accuracy={row['accuracy']:.6f}, "
            f"precision={row['precision']:.6f}, recall={row['recall']:.6f}, "
            f"f1={row['f1']:.6f}, roc_auc={row['roc_auc']:.6f}, "
            f"average_precision={row['average_precision']:.6f}, "
            f"TP={row['tp']}, TN={row['tn']}, FP={row['fp']}, FN={row['fn']}"
        )
    (OUTPUT_DIR / "evaluation_log.txt").write_text(
        "\n".join(log_lines) + "\n",
        encoding="utf-8",
    )

    print("Avaliação concluída. Resultados em:", OUTPUT_DIR)
    for filename in sorted(path.name for path in OUTPUT_DIR.iterdir()):
        print("-", filename)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
