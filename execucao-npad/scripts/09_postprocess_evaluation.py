"""Gera comparações e análise de erros a partir dos resultados já salvos."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = ROOT / "execucao-npad" / "resultados" / "avaliacao-teste-3-modelos"
OUTPUT_DIR = EVALUATION_DIR / "analise_complementar"
PREDICTIONS_PATH = EVALUATION_DIR / "predictions_test.csv"
METRICS_PATH = EVALUATION_DIR / "metrics_test.csv"

MODELS = (
    {
        "key": "cnn",
        "label": "CNN 1D",
        "metric_name": "CNN 1D",
        "probability": "cnn_probability_pc",
        "prediction": "cnn_prediction",
        "history": ROOT / "execucao-npad" / "resultados" / "cnn1d" / "history.csv",
        "color": "tab:blue",
    },
    {
        "key": "patch16",
        "label": "Transformer patch16",
        "metric_name": "Transformer Encoder (patch16)",
        "probability": "transformer_probability_pc",
        "prediction": "transformer_prediction",
        "history": ROOT
        / "execucao-npad"
        / "resultados"
        / "transformer_patch16"
        / "history.csv",
        "color": "tab:orange",
    },
    {
        "key": "fullres",
        "label": "Transformer full-resolution",
        "metric_name": "Transformer Encoder (full-resolution)",
        "probability": "transformer_fullres_probability_pc",
        "prediction": "transformer_fullres_prediction",
        "history": ROOT
        / "execucao-npad"
        / "resultados"
        / "transformer_fullres_2dias"
        / "history.csv",
        "color": "tab:green",
    },
)

ERROR_PATTERNS = (
    ((), "Nenhum erro"),
    (("cnn",), "Somente CNN"),
    (("patch16",), "Somente patch16"),
    (("fullres",), "Somente full-resolution"),
    (("cnn", "patch16"), "CNN + patch16"),
    (("cnn", "fullres"), "CNN + full-resolution"),
    (("patch16", "fullres"), "patch16 + full-resolution"),
    (("cnn", "patch16", "fullres"), "Todos os três"),
)

HISTORY_COLUMNS = {"epoch", "train_loss", "val_loss", "f1"}


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo necessário não encontrado: {path}")


def load_and_validate_predictions():
    require_file(PREDICTIONS_PATH)
    require_file(METRICS_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)
    metrics = pd.read_csv(METRICS_PATH)

    required_columns = {
        "dataset_index",
        "kepid",
        "y_true",
        "threshold",
        *(model["probability"] for model in MODELS),
        *(model["prediction"] for model in MODELS),
    }
    missing_columns = required_columns.difference(predictions.columns)
    if missing_columns:
        raise ValueError(
            "Colunas ausentes em predictions_test.csv: "
            + ", ".join(sorted(missing_columns))
        )
    if predictions.empty:
        raise ValueError("predictions_test.csv está vazio.")
    if predictions["dataset_index"].isna().any() or predictions["dataset_index"].duplicated().any():
        raise ValueError("dataset_index precisa estar preenchido e ser único.")
    if set(predictions["y_true"].unique()) != {0, 1}:
        raise ValueError("y_true precisa conter as classes 0 e 1.")
    if set(predictions["threshold"].unique()) != {0.5}:
        raise ValueError("O script espera predições geradas com threshold 0,5.")

    metric_names = set(metrics["model"])
    expected_names = {model["metric_name"] for model in MODELS}
    if metric_names != expected_names or metrics["model"].duplicated().any():
        raise ValueError("metrics_test.csv não corresponde aos três modelos esperados.")
    metrics = metrics.set_index("model")

    for model in MODELS:
        probability_column = model["probability"]
        prediction_column = model["prediction"]
        probabilities = predictions[probability_column].to_numpy(dtype=float)
        predicted = predictions[prediction_column].to_numpy(dtype=int)
        if not np.isfinite(probabilities).all() or np.any(
            (probabilities < 0) | (probabilities > 1)
        ):
            raise ValueError(f"Probabilidades inválidas para {model['label']}.")
        if not set(np.unique(predicted)).issubset({0, 1}):
            raise ValueError(f"Predições inválidas para {model['label']}.")

        threshold_predictions = (probabilities >= 0.5).astype(int)
        if not np.array_equal(predicted, threshold_predictions):
            raise ValueError(
                f"As predições de {model['label']} não correspondem ao threshold 0,5."
            )

        y_true = predictions["y_true"].to_numpy(dtype=int)
        tn = int(np.sum((y_true == 0) & (predicted == 0)))
        fp = int(np.sum((y_true == 0) & (predicted == 1)))
        fn = int(np.sum((y_true == 1) & (predicted == 0)))
        tp = int(np.sum((y_true == 1) & (predicted == 1)))
        metric_row = metrics.loc[model["metric_name"]]
        for column, value in (("tn", tn), ("fp", fp), ("fn", fn), ("tp", tp)):
            if int(metric_row[column]) != value:
                raise ValueError(
                    f"{column} de {model['label']} não confere com predictions_test.csv."
                )
        denominator = 2 * tp + fp + fn
        calculated_f1 = 2 * tp / denominator if denominator else 0.0
        if not np.isclose(metric_row["f1"], calculated_f1, atol=1e-12):
            raise ValueError(f"F1 de {model['label']} não confere com as predições.")

    return predictions, metrics


def add_error_patterns(predictions):
    pattern_names = dict(ERROR_PATTERNS)
    labels = []
    error_counts = []

    for row in predictions.itertuples(index=False):
        wrong_models = tuple(
            model["key"]
            for model in MODELS
            if getattr(row, model["prediction"]) != row.y_true
        )
        labels.append(pattern_names[wrong_models])
        error_counts.append(len(wrong_models))

    result = predictions.copy()
    result["error_pattern"] = labels
    result["n_models_in_error"] = error_counts
    return result


def write_error_analysis(predictions):
    records = []
    for _, label in ERROR_PATTERNS:
        group = predictions.loc[predictions["error_pattern"] == label]
        record = {
            "error_pattern": label,
            "n_samples": len(group),
            "fraction_of_test": len(group) / len(predictions),
            "true_afp_ntp_samples": int((group["y_true"] == 0).sum()),
            "true_pc_samples": int((group["y_true"] == 1).sum()),
        }
        for model in MODELS:
            predicted = group[model["prediction"]]
            record[f"{model['key']}_false_positives"] = int(
                ((group["y_true"] == 0) & (predicted == 1)).sum()
            )
            record[f"{model['key']}_false_negatives"] = int(
                ((group["y_true"] == 1) & (predicted == 0)).sum()
            )
        records.append(record)

    summary = pd.DataFrame(records)
    summary.to_csv(OUTPUT_DIR / "error_pattern_summary.csv", index=False)

    cases = predictions.loc[predictions["n_models_in_error"] > 0].copy()
    cases["_pattern_order"] = cases["error_pattern"].map(
        {label: index for index, (_, label) in enumerate(ERROR_PATTERNS)}
    )
    cases = cases.sort_values(["_pattern_order", "dataset_index"]).drop(
        columns="_pattern_order"
    )
    cases.to_csv(OUTPUT_DIR / "shared_exclusive_error_cases.csv", index=False)
    return summary


def save_confusion_comparison(predictions, metrics):
    y_true = predictions["y_true"].to_numpy(dtype=int)
    matrices = []
    for model in MODELS:
        predicted = predictions[model["prediction"]].to_numpy(dtype=int)
        matrix = np.array(
            [
                [
                    np.sum((y_true == actual) & (predicted == estimate))
                    for estimate in (0, 1)
                ]
                for actual in (0, 1)
            ],
            dtype=int,
        )
        matrices.append(matrix)

    vmax = max(int(matrix.max()) for matrix in matrices)
    fig, axes = plt.subplots(
        1,
        len(MODELS),
        figsize=(15, 5),
        constrained_layout=True,
    )
    for axis, model, matrix in zip(axes, MODELS, matrices):
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        f1 = metrics.loc[model["metric_name"], "f1"]
        axis.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["AFP/NTP (0)", "PC (1)"],
            yticklabels=["AFP/NTP (0)", "PC (1)"],
            xlabel="Classe predita",
            ylabel="Classe real",
            title=f"{model['label']}\nF1 = {f1:.3f}",
        )
        for actual in range(2):
            for predicted in range(2):
                count = matrix[actual, predicted]
                color = "white" if count > vmax * 0.55 else "black"
                axis.text(
                    predicted,
                    actual,
                    str(count),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=12,
                )

    fig.suptitle("Matrizes de confusão no conjunto de teste (threshold = 0,5)")
    fig.colorbar(image, ax=axes, label="Número de amostras", shrink=0.85)
    fig.savefig(OUTPUT_DIR / "confusion_matrices_3_models.png", dpi=300)
    plt.close(fig)


def save_learning_curves():
    fig, axes = plt.subplots(1, len(MODELS), figsize=(17, 5), sharey=True)
    for axis, model in zip(axes, MODELS):
        require_file(model["history"])
        history = pd.read_csv(model["history"])
        missing_columns = HISTORY_COLUMNS.difference(history.columns)
        if missing_columns:
            raise ValueError(
                f"Colunas ausentes em {model['history']}: "
                + ", ".join(sorted(missing_columns))
            )
        if history.empty or history["epoch"].duplicated().any():
            raise ValueError(f"Histórico inválido: {model['history']}")
        values = history[["epoch", "train_loss", "val_loss", "f1"]].to_numpy(
            dtype=float
        )
        if not np.isfinite(values).all():
            raise ValueError(f"Valores não finitos em {model['history']}")

        best_f1 = history.loc[history["f1"].idxmax()]
        axis.plot(
            history["epoch"],
            history["train_loss"],
            color=model["color"],
            label="Treinamento",
        )
        axis.plot(
            history["epoch"],
            history["val_loss"],
            color=model["color"],
            linestyle="--",
            label="Validação",
        )
        axis.axvline(
            best_f1["epoch"],
            color="black",
            linestyle=":",
            label=f"Checkpoint por F1 (época {int(best_f1['epoch'])})",
        )
        axis.set(
            xlabel="Época",
            title=f"{model['label']}\n{len(history)} épocas",
        )
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)

    axes[0].set_ylabel("Loss")
    fig.suptitle("Curvas de aprendizado: treino e validação")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "learning_curves_3_models.png", dpi=300)
    plt.close(fig)


def main():
    predictions, metrics = load_and_validate_predictions()
    predictions = add_error_patterns(predictions)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = write_error_analysis(predictions)
    save_confusion_comparison(predictions, metrics)
    save_learning_curves()

    print(f"Análise concluída: {OUTPUT_DIR}")
    print(summary[["error_pattern", "n_samples", "fraction_of_test"]].to_string(index=False))
    print("Arquivos gerados:")
    for filename in (
        "confusion_matrices_3_models.png",
        "learning_curves_3_models.png",
        "error_pattern_summary.csv",
        "shared_exclusive_error_cases.csv",
    ):
        print("-", OUTPUT_DIR / filename)


if __name__ == "__main__":
    main()
