
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

HISTORY_PATH = ROOT / "results" / "cnn1d" / "history.csv"
OUTPUT_DIR = ROOT / "results" / "cnn1d"

df = pd.read_csv(HISTORY_PATH)

# Gráfico das funções de perda
plt.figure(figsize=(9, 5))
plt.plot(df["epoch"], df["train_loss"], label="Treinamento")
plt.plot(df["epoch"], df["val_loss"], label="Validação")

plt.xlabel("Época")
plt.ylabel("Loss")
plt.title("CNN 1D - Evolução da Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "loss_curve.png", dpi=300)
plt.show()

# Gráfico das métricas
plt.figure(figsize=(9, 5))
plt.plot(df["epoch"], df["f1"], label="F1")
plt.plot(df["epoch"], df["roc_auc"], label="ROC-AUC")

plt.xlabel("Época")
plt.ylabel("Valor")
plt.title("CNN 1D - Métricas de Validação")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "metrics_curve.png", dpi=300)
plt.show()

print("Gráficos salvos em:", OUTPUT_DIR)
