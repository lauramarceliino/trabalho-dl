from pathlib import Path

import matplotlib

# Backend sem interface gráfica, adequado ao NPAD.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "execucao-npad" / "resultados" / "transformer_fullres_2dias"
HISTORY_PATH = OUTPUT_DIR / "history.csv"
REQUIRED_COLUMNS = {
    "epoch",
    "train_loss",
    "val_loss",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
}


def main():
    if not HISTORY_PATH.is_file():
        raise FileNotFoundError(f"Histórico não encontrado: {HISTORY_PATH}")

    df = pd.read_csv(HISTORY_PATH)
    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError(
            "Colunas ausentes no histórico: " + ", ".join(sorted(missing_columns))
        )
    if df.empty:
        raise ValueError("O histórico de treinamento está vazio.")

    numeric_columns = sorted(REQUIRED_COLUMNS)
    if df[numeric_columns].isna().any().any():
        raise ValueError("O histórico contém valores ausentes nas colunas necessárias.")

    best_f1 = df.loc[df["f1"].idxmax()]
    best_auc = df.loc[df["roc_auc"].idxmax()]

    print("=" * 60)
    print("GRÁFICOS - TRANSFORMER FULL-RESOLUTION - NPAD")
    print("=" * 60)
    print(f"Épocas registradas: {len(df)}")
    print(f"Melhor F1: {best_f1['f1']:.4f} (época {int(best_f1['epoch'])})")
    print(f"Maior ROC-AUC: {best_auc['roc_auc']:.4f} (época {int(best_auc['epoch'])})")

    # 1. Perdas de treinamento e validação.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["epoch"], df["train_loss"], label="Treinamento", marker="o", markersize=3)
    ax.plot(df["epoch"], df["val_loss"], label="Validação", marker="o", markersize=3)
    ax.set(
        xlabel="Época",
        ylabel="Loss",
        title="Transformer full-resolution - Curvas de aprendizado",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=300)
    plt.close(fig)

    # 2. F1 e ROC-AUC de validação; as linhas destacam os máximos individuais.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["epoch"], df["f1"], label="F1-score", marker="o", markersize=3)
    ax.plot(df["epoch"], df["roc_auc"], label="ROC-AUC", marker="o", markersize=3)
    ax.axvline(
        best_f1["epoch"],
        linestyle="--",
        label=f"Melhor F1 (época {int(best_f1['epoch'])})",
    )
    ax.axvline(
        best_auc["epoch"],
        linestyle=":",
        label=f"Maior ROC-AUC (época {int(best_auc['epoch'])})",
    )
    ax.set(
        xlabel="Época",
        ylabel="Valor",
        title="Transformer full-resolution - Métricas de validação",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "metrics_curve.png", dpi=300)
    plt.close(fig)

    # 3. Métricas de classificação calculadas com threshold 0,5.
    fig, ax = plt.subplots(figsize=(10, 5))
    for metric in ("accuracy", "precision", "recall", "f1"):
        ax.plot(
            df["epoch"],
            df[metric],
            label=metric.capitalize(),
            marker="o",
            markersize=3,
        )
    ax.set(
        xlabel="Época",
        ylabel="Valor",
        title="Transformer full-resolution - Métricas de classificação na validação",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "classification_metrics.png", dpi=300)
    plt.close(fig)

    print("\nGráficos gerados:")
    for filename in (
        "loss_curve.png",
        "metrics_curve.png",
        "classification_metrics.png",
    ):
        print("-", OUTPUT_DIR / filename)


if __name__ == "__main__":
    main()
