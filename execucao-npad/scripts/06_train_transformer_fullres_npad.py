
import random
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ==================================================
# CAMINHOS DO PROJETO
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from models.transformer import TransformerEncoderFullResolutionModel


# ==================================================
# CONFIGURAÇÕES
# ==================================================

SEED = 42
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 1e-3
PATIENCE = 8
NUM_THREADS = 8
REQUIRE_CUDA = os.environ.get("REQUIRE_CUDA", "0") == "1"

DATA_PATH = ROOT / "data" / "data_dr24" / "dataset.npz"
SPLIT_PATH = ROOT / "data" / "splits" / "splits.npz"

OUTPUT_DIR = Path(
    os.environ.get(
        "NPAD_OUTPUT_DIR",
        str(ROOT / "execucao-npad" / "resultados" / "transformer_fullres_2dias"),
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESUME = os.environ.get("RESUME", "0") == "1"
CHECKPOINT_PATH = OUTPUT_DIR / "latest_checkpoint.pth"
HISTORY_PATH = OUTPUT_DIR / "history.csv"
MODEL_CONFIG = {
    "input_dim": 1,
    "d_model": 64,
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.3,
    "input_length": 2001,
}


# ==================================================
# REPRODUTIBILIDADE
# ==================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(NUM_THREADS)


# ==================================================
# DISPOSITIVO
# ==================================================

if REQUIRE_CUDA and not torch.cuda.is_available():
    raise RuntimeError(
        "REQUIRE_CUDA=1, mas CUDA nao esta disponivel: "
        f"PyTorch={torch.__version__}, CUDA do build={torch.version.cuda}. "
        "Verifique a compatibilidade do driver com a versao CUDA do PyTorch."
    )

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("TREINAMENTO TRANSFORMER FULL-RESOLUTION - NPAD")
print("=" * 60)

print("Diretório do projeto:", ROOT)
print("Dataset:", DATA_PATH)
print("Splits:", SPLIT_PATH)
print("Resultados:", OUTPUT_DIR)
print("PyTorch:", torch.__version__)
print("Dispositivo:", device)
print("Threads CPU:", torch.get_num_threads())
print("Batch size:", BATCH_SIZE)
print("Batch de avaliação:", EVAL_BATCH_SIZE)
print("Patches:", "não (sequência completa de 2001 pontos)")
print("Retomar checkpoint:", RESUME)

if device.type == "cuda":
    print("CUDA do PyTorch:", torch.version.cuda)
    print("GPUs visíveis:", torch.cuda.device_count())
    print("GPU:", torch.cuda.get_device_name(device))
    gpu_memory_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    print(f"Memória total da GPU: {gpu_memory_gib:.2f} GiB")


# ==================================================
# VERIFICAÇÃO DOS ARQUIVOS
# ==================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset não encontrado: {DATA_PATH}"
    )

if not SPLIT_PATH.exists():
    raise FileNotFoundError(
        f"Arquivo de divisão não encontrado: {SPLIT_PATH}"
    )


# ==================================================
# CARREGAMENTO DOS DADOS
# ==================================================

data = np.load(DATA_PATH)
splits = np.load(SPLIT_PATH)

g = data["g"].astype(np.float32)
y = data["y"].astype(np.float32)

train_idx = splits["train_idx"]
val_idx = splits["val_idx"]

X_train = torch.tensor(
    g[train_idx]
).unsqueeze(1)

y_train = torch.tensor(
    y[train_idx]
)

X_val = torch.tensor(
    g[val_idx]
).unsqueeze(1)

y_val = torch.tensor(
    y[val_idx]
)

train_dataset = TensorDataset(
    X_train,
    y_train
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

print("\nDados carregados:")
print("Treinamento:", X_train.shape)
print("Validação:", X_val.shape)
print("Amostras de treinamento:", len(train_dataset))
print("Amostras de validação:", len(X_val))


# ==================================================
# MODELO E OTIMIZADOR
# ==================================================

model = TransformerEncoderFullResolutionModel(**MODEL_CONFIG).to(device)

n_positive = np.sum(y[train_idx] == 1)
n_negative = np.sum(y[train_idx] == 0)

pos_weight = torch.tensor(
    [n_negative / n_positive],
    dtype=torch.float32,
    device=device
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

print("\nConfiguração do modelo:")
print("Peso da classe PC:", pos_weight.item())

print(
    "Parâmetros treináveis:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)


# ==================================================
# AVALIAÇÃO EM MINI-LOTES
# ==================================================

def evaluate(model, X, y):

    model.eval()

    all_probabilities = []
    total_loss = 0.0

    with torch.no_grad():

        for start in range(0, len(X), EVAL_BATCH_SIZE):

            end = min(
                start + EVAL_BATCH_SIZE,
                len(X)
            )

            X_batch = X[start:end].to(device)
            y_batch = y[start:end].to(device)

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch
            )

            total_loss += loss.item() * len(y_batch)

            probabilities = torch.sigmoid(logits)

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    probabilities = np.asarray(all_probabilities)

    targets_np = y.numpy().astype(int)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {
        "loss": total_loss / len(y),
        "accuracy": accuracy_score(
            targets_np, predictions
        ),
        "precision": precision_score(
            targets_np,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            targets_np,
            predictions,
            zero_division=0
        ),
        "f1": f1_score(
            targets_np,
            predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            targets_np,
            probabilities
        )
    }


# ==================================================
# TREINAMENTO
# ==================================================

best_f1 = -1
epochs_without_improvement = 0
history = []
start_epoch = 0

if RESUME:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint para retomada não encontrado: {CHECKPOINT_PATH}"
        )
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    if checkpoint["model_config"] != MODEL_CONFIG:
        raise ValueError("A configuração do modelo não corresponde ao checkpoint.")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]
    best_f1 = checkpoint["best_f1"]
    epochs_without_improvement = checkpoint["epochs_without_improvement"]
    history = checkpoint["history"]
    print(f"Retomando após a época {start_epoch}.")


def save_history():
    if not history:
        return
    with open(HISTORY_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

start_time = time.time()

for epoch in range(start_epoch, EPOCHS):

    model.train()

    total_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        logits = model(X_batch)

        loss = criterion(
            logits,
            y_batch
        )

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item() * len(y_batch)
        )

    train_loss = (
        total_loss / len(train_dataset)
    )

    metrics = evaluate(
        model,
        X_val,
        y_val
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"]
    })

    print(
        f"Época {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {metrics['loss']:.4f} | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"Precision: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f} | "
        f"ROC-AUC: {metrics['roc_auc']:.4f}",
        flush=True
    )

    if metrics["f1"] > best_f1:

        best_f1 = metrics["f1"]

        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "best_val_f1": best_f1,
                "seed": SEED,
                "model_config": MODEL_CONFIG
            },
            OUTPUT_DIR / "best_model.pth"
        )

    else:

        epochs_without_improvement += 1

    save_history()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch + 1,
            "best_f1": best_f1,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "model_config": MODEL_CONFIG,
        },
        CHECKPOINT_PATH
    )

    if epochs_without_improvement >= PATIENCE:

        print(
            "Early stopping ativado.",
            flush=True
        )
        break


# ==================================================
# RESULTADO FINAL
# ==================================================

if device.type == "cuda":
    torch.cuda.synchronize(device)

elapsed_time = time.time() - start_time

print("\n" + "=" * 60)
print("TREINAMENTO CONCLUÍDO")
print("=" * 60)

print("Melhor F1 de validação:", best_f1)
print("Épocas executadas:", len(history))
print(f"Tempo de treinamento: {elapsed_time:.2f} segundos")

print(
    "Modelo salvo em:",
    OUTPUT_DIR / "best_model.pth"
)

print(
    "Histórico salvo em:",
    HISTORY_PATH
)

