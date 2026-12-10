
import random
import csv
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

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.cnn1d import CNN1D


# ==================================================
# CONFIGURAÇÕES
# ==================================================

SEED = 42
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3
PATIENCE = 8

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "data_dr24" / "dataset.npz"
SPLIT_PATH = ROOT / "data" / "splits" / "splits.npz"

OUTPUT_DIR = ROOT / "results" / "cnn1d"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# REPRODUTIBILIDADE
# ==================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==================================================
# DISPOSITIVO
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Dispositivo:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==================================================
# CARREGAMENTO DOS DADOS
# ==================================================

data = np.load(DATA_PATH)
splits = np.load(SPLIT_PATH)

g = data["g"].astype(np.float32)
y = data["y"].astype(np.float32)

train_idx = splits["train_idx"]
val_idx = splits["val_idx"]

# Adiciona dimensão dos canais:
# (N, 2001) -> (N, 1, 2001)

X_train = torch.tensor(g[train_idx]).unsqueeze(1)
y_train = torch.tensor(y[train_idx])

X_val = torch.tensor(g[val_idx]).unsqueeze(1)
y_val = torch.tensor(y[val_idx])

train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

# ==================================================
# MODELO E OTIMIZADOR
# ==================================================

model = CNN1D().to(device)

# Compensação do desbalanceamento usando
# exclusivamente as classes do treinamento.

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

print("Peso da classe PC:", pos_weight.item())
print("Parâmetros treináveis:",
      sum(p.numel() for p in model.parameters()
          if p.requires_grad))


# ==================================================
# AVALIAÇÃO
# ==================================================

def evaluate(model, X, y):

    model.eval()

    with torch.no_grad():

        logits = model(X.to(device))
        targets = y.to(device)

        loss = criterion(logits, targets).item()
        probabilities = torch.sigmoid(logits).cpu().numpy()

    targets_np = y.numpy().astype(int)

    predictions = (probabilities >= 0.5).astype(int)

    return {
        "loss": loss,
        "accuracy": accuracy_score(targets_np, predictions),
        "precision": precision_score(
            targets_np, predictions, zero_division=0
        ),
        "recall": recall_score(
            targets_np, predictions, zero_division=0
        ),
        "f1": f1_score(
            targets_np, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(targets_np, probabilities)
    }


# ==================================================
# TREINAMENTO
# ==================================================

best_f1 = -1
epochs_without_improvement = 0
history = []

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        logits = model(X_batch)

        loss = criterion(logits, y_batch)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(y_batch)

    train_loss = total_loss / len(train_dataset)

    metrics = evaluate(model, X_val, y_val)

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
        f"Época {epoch+1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {metrics['loss']:.4f} | "
        f"F1: {metrics['f1']:.4f} | "
        f"ROC-AUC: {metrics['roc_auc']:.4f}"
    )

    if metrics["f1"] > best_f1:

        best_f1 = metrics["f1"]

        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "best_val_f1": best_f1,
                "seed": SEED
            },
            OUTPUT_DIR / "best_model.pth"
        )

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("Early stopping ativado.")
        break


# ==================================================
# SALVAMENTO DO HISTÓRICO
# ==================================================

with open(
    OUTPUT_DIR / "history.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=history[0].keys()
    )

    writer.writeheader()
    writer.writerows(history)


print("\nTreinamento concluído!")
print("Melhor F1 de validação:", best_f1)
print("Modelo salvo em:", OUTPUT_DIR / "best_model.pth")
print("Histórico salvo em:", OUTPUT_DIR / "history.csv")
