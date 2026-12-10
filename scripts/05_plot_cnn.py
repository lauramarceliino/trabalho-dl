
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# CAMINHOS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

HISTORY_PATH = (
    ROOT / "results" / "cnn1d" / "experiment_01" / "history.csv"
)

OUTPUT_DIR = ROOT / "results" / "cnn1d" / "experiment_01"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# CARREGAMENTO DO HISTÓRICO
# ==================================================

df = pd.read_csv(HISTORY_PATH)

best_f1_epoch = int(df.loc[df["f1"].idxmax(), "epoch"])
best_auc_epoch = int(df.loc[df["roc_auc"].idxmax(), "epoch"])

print("Épocas registradas:", len(df))
print("Melhor época F1:", best_f1_epoch)
print("Melhor época ROC-AUC:", best_auc_epoch)

# ==================================================
# GRÁFICO 1 - LOSS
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

plt.show()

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

plt.show()

# ==================================================
# GRÁFICO 3 - MÉTRICAS DE CLASSIFICAÇÃO
# ==================================================

plt.figure(figsize=(10, 5))

for metric in ["accuracy", "precision", "recall", "f1"]:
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

plt.show()

print("\nGráficos salvos em:", OUTPUT_DIR)
