
from pathlib import Path

import pandas as pd
import matplotlib

# Backend sem interface gráfica, adequado ao NPAD
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==================================================
# CAMINHOS
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

HISTORY_PATH = (
    ROOT
    / "execucao-npad"
    / "resultados"
    / "cnn1d"
    / "history.csv"
)

OUTPUT_DIR = (
    ROOT
    / "execucao-npad"
    / "resultados"
    / "cnn1d"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# VERIFICAÇÃO E CARREGAMENTO DO HISTÓRICO
# ==================================================

if not HISTORY_PATH.exists():
    raise FileNotFoundError(
        f"Histórico não encontrado: {HISTORY_PATH}"
    )

df = pd.read_csv(HISTORY_PATH)

if df.empty:
    raise ValueError("O histórico de treinamento está vazio.")

best_f1_epoch = int(
    df.loc[df["f1"].idxmax(), "epoch"]
)

best_auc_epoch = int(
    df.loc[df["roc_auc"].idxmax(), "epoch"]
)

print("=" * 55)
print("GERAÇÃO DE GRÁFICOS - CNN 1D NPAD")
print("=" * 55)

print("Épocas registradas:", len(df))
print("Melhor época F1:", best_f1_epoch)
print("Melhor época ROC-AUC:", best_auc_epoch)

print(
    "Melhor F1:",
    df["f1"].max()
)

print(
    "Melhor ROC-AUC:",
    df["roc_auc"].max()
)


# ==================================================
# GRÁFICO 1 - CURVAS DE LOSS
# ==================================================

plt.figure(figsize=(10, 5))

plt.plot(
    df["epoch"],
    df["train_loss"],
    label="Treinamento",
    marker="o",
    markersize=3
)

plt.plot(
    df["epoch"],
    df["val_loss"],
    label="Validação",
    marker="o",
    markersize=3
)

plt.xlabel("Época")
plt.ylabel("Loss")
plt.title("CNN 1D - Curvas de aprendizado")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "loss_curve.png",
    dpi=300
)

plt.close()


# ==================================================
# GRÁFICO 2 - F1 E ROC-AUC
# ==================================================

plt.figure(figsize=(10, 5))

plt.plot(
    df["epoch"],
    df["f1"],
    label="F1-score",
    marker="o",
    markersize=3
)

plt.plot(
    df["epoch"],
    df["roc_auc"],
    label="ROC-AUC",
    marker="o",
    markersize=3
)

plt.axvline(
    best_f1_epoch,
    linestyle="--",
    label=f"Melhor F1 (época {best_f1_epoch})"
)

plt.axvline(
    best_auc_epoch,
    linestyle=":",
    label=f"Melhor ROC-AUC (época {best_auc_epoch})"
)

plt.xlabel("Época")
plt.ylabel("Valor")
plt.title("CNN 1D - Métricas de validação")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "metrics_curve.png",
    dpi=300
)

plt.close()


# ==================================================
# GRÁFICO 3 - MÉTRICAS DE CLASSIFICAÇÃO
# ==================================================

plt.figure(figsize=(10, 5))

for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1"
]:

    plt.plot(
        df["epoch"],
        df[metric],
        label=metric.capitalize(),
        marker="o",
        markersize=3
    )

plt.xlabel("Época")
plt.ylabel("Valor")
plt.title("CNN 1D - Métricas de classificação")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "classification_metrics.png",
    dpi=300
)

plt.close()


# ==================================================
# FINALIZAÇÃO
# ==================================================

print("\nGráficos gerados com sucesso!")

print("Diretório:", OUTPUT_DIR)

print("\nArquivos:")

for filename in [
    "loss_curve.png",
    "metrics_curve.png",
    "classification_metrics.png"
]:

    print("-", filename)

