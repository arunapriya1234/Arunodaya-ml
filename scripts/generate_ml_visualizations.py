import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.model import LandmarkMLP
import train_navarasa_cnn as navarasa_cnn
import train_navarasa_grouped as navarasa_grouped

GRAPH_ROOT = ROOT / "docs" / "graphs"
COLORS = {
    "train": "#7a1f35",
    "validation": "#c58b36",
    "correct": "#dcefe4",
    "incorrect": "#f5dddd",
    "header": "#7a1f35",
}


def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_history(epochs, train_accuracy, validation_accuracy, train_loss, validation_loss, output_dir, title):
    if not epochs or not (
        len(epochs)
        == len(train_accuracy)
        == len(validation_accuracy)
        == len(train_loss)
        == len(validation_loss)
    ):
        raise ValueError(f"Incomplete or inconsistent training history for {title}")

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(epochs, train_accuracy, marker="o", markersize=3, color=COLORS["train"], label="Training")
    axis.plot(epochs, validation_accuracy, marker="o", markersize=3, color=COLORS["validation"], label="Validation")
    axis.set(title=f"{title}: training and validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    axis.set_ylim(0, 1)
    axis.grid(True, alpha=0.25)
    axis.legend()
    save_figure(figure, output_dir / "accuracy_curve.png")

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(epochs, train_loss, marker="o", markersize=3, color=COLORS["train"], label="Training")
    axis.plot(epochs, validation_loss, marker="o", markersize=3, color=COLORS["validation"], label="Validation")
    axis.set(title=f"{title}: training and validation loss", xlabel="Epoch", ylabel="Loss")
    axis.grid(True, alpha=0.25)
    axis.legend()
    save_figure(figure, output_dir / "loss_curve.png")


def plot_confusion_matrix(matrix, class_names, title, path):
    matrix = np.asarray(matrix, dtype=np.int64)
    figure, axis = plt.subplots(figsize=(22, 20))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", aspect="auto")
    figure.colorbar(image, ax=axis, label="Number of samples")
    ticks = np.arange(len(class_names))
    axis.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="Actual label",
        title=title,
    )
    plt.setp(axis.get_xticklabels(), rotation=90, ha="center", fontsize=7)
    plt.setp(axis.get_yticklabels(), fontsize=7)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index, column_index in zip(*np.nonzero(matrix)):
        value = matrix[row_index, column_index]
        axis.text(
            column_index,
            row_index,
            str(value),
            ha="center",
            va="center",
            color="white" if value > threshold else "#222222",
            fontsize=5 if len(class_names) > 20 else 8,
        )
    save_figure(figure, path)


def evaluate_hasta_validation():
    model_dir = ROOT / "outputs" / "models" / "landmark_mlp"
    metadata = read_json(model_dir / "meta.json")
    cache_path = ROOT / "outputs" / "mudra_landmarks_cache.npz"
    with np.load(cache_path, allow_pickle=True) as cache:
        classes = [str(name) for name in cache["classes"]]
        features = np.asarray(cache["X_val"], dtype=np.float32)
        actual = np.asarray(cache["y_val"], dtype=np.int64)

    if classes != metadata["classes"]:
        raise ValueError("Hasta cache class order does not match model metadata")
    if features.ndim != 2 or features.shape[1] != metadata["input_dim"]:
        raise ValueError("Hasta validation feature shape does not match model metadata")
    if len(features) != len(actual) or len(actual) == 0:
        raise ValueError("Hasta validation feature and label arrays are inconsistent")
    if not np.isfinite(features).all() or actual.min() < 0 or actual.max() >= len(classes):
        raise ValueError("Hasta validation cache contains invalid values or labels")

    model = LandmarkMLP(input_dim=metadata["input_dim"], num_classes=len(classes))
    state = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(features))
        probabilities = torch.softmax(logits, dim=1).numpy()

    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    labels = np.arange(len(classes))
    matrix = confusion_matrix(actual, predicted, labels=labels)
    report = classification_report(
        actual,
        predicted,
        labels=labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    return {
        "classes": classes,
        "actual": actual,
        "predicted": predicted,
        "confidence": confidence,
        "confusion_matrix": matrix,
        "report": report,
        "accuracy": float(accuracy_score(actual, predicted)),
        "sample_count": len(actual),
    }


def plot_hasta_report(results, output_dir):
    classes = results["classes"]
    report = results["report"]
    rows = []
    for class_name in classes:
        values = report[class_name]
        rows.append([
            class_name,
            f'{values["precision"]:.3f}',
            f'{values["recall"]:.3f}',
            f'{values["f1-score"]:.3f}',
            str(int(values["support"])),
        ])
    for label in ("macro avg", "weighted avg"):
        values = report[label]
        rows.append([
            label,
            f'{values["precision"]:.3f}',
            f'{values["recall"]:.3f}',
            f'{values["f1-score"]:.3f}',
            str(int(values["support"])),
        ])

    figure, axis = plt.subplots(figsize=(12, 21))
    axis.axis("off")
    axis.set_title(
        "Hasta MLP classification report — validation feature cache",
        fontsize=15,
        pad=18,
    )
    table = axis.table(
        cellText=rows,
        colLabels=["Class", "Precision", "Recall", "F1-score", "Support"],
        colWidths=[0.42, 0.14, 0.14, 0.14, 0.12],
        cellLoc="center",
        loc="center",
        bbox=[0, 0.04, 1, 0.92],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for column in range(5):
        cell = table[(0, column)]
        cell.set_facecolor(COLORS["header"])
        cell.get_text().set_color("white")
        cell.get_text().set_weight("bold")
    for row_index, class_name in enumerate(classes, start=1):
        if int(report[class_name]["support"]) == 0:
            for column in range(5):
                table[(row_index, column)].set_facecolor("#eeeeee")
    figure.text(
        0.5,
        0.015,
        "Validation only. Swastikam has no validation samples; zero_division=0 displays its undefined class metrics as 0.",
        ha="center",
        fontsize=8,
    )
    save_figure(figure, output_dir / "hasta-validation-classification-report.png")


def plot_hasta_class_accuracy(results, output_dir):
    classes = results["classes"]
    matrix = results["confusion_matrix"]
    support = matrix.sum(axis=1)
    accuracy = np.divide(
        matrix.diagonal(),
        support,
        out=np.full(len(classes), np.nan, dtype=float),
        where=support > 0,
    )

    figure, axis = plt.subplots(figsize=(16, 19))
    positions = np.arange(len(classes))
    for index, value in enumerate(accuracy):
        if np.isnan(value):
            axis.text(0.02, index, "No validation samples", va="center", fontsize=7, color="#666666")
            continue
        axis.barh(index, value, color=COLORS["train"], height=0.72)
        axis.text(
            min(value + 0.012, 1.015),
            index,
            f"{value:.1%}  (n={support[index]})",
            va="center",
            fontsize=7,
        )
    axis.axvline(results["accuracy"], color=COLORS["validation"], linestyle="--", label=f'Overall: {results["accuracy"]:.1%}')
    axis.set(
        yticks=positions,
        yticklabels=classes,
        xlim=(0, 1.42),
        xlabel="Class-wise accuracy (recall)",
        title="Hasta MLP class-wise validation accuracy",
    )
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="lower right")
    figure.text(
        0.5,
        0.01,
        "Per-class accuracy equals recall for this single-label classification task. n is the validation support.",
        ha="center",
        fontsize=8,
    )
    save_figure(figure, output_dir / "hasta-validation-classwise-accuracy.png")


def plot_hasta_sample_predictions(results, output_dir):
    generator = np.random.default_rng(2026)
    indices = np.sort(generator.choice(results["sample_count"], size=min(24, results["sample_count"]), replace=False))
    classes = results["classes"]
    rows = []
    for index in indices:
        rows.append([
            str(int(index) + 1),
            classes[int(results["actual"][index])],
            classes[int(results["predicted"][index])],
            f'{results["confidence"][index]:.1%}',
            "Correct" if results["actual"][index] == results["predicted"][index] else "Incorrect",
        ])

    figure, axis = plt.subplots(figsize=(13, 10))
    axis.axis("off")
    axis.set_title(
        "Hasta MLP sample predictions — validation feature cache (seed 2026)",
        fontsize=14,
        pad=18,
    )
    table = axis.table(
        cellText=rows,
        colLabels=["Cache row", "Actual label", "Predicted label", "Top softmax confidence", "Result"],
        colWidths=[0.12, 0.24, 0.24, 0.24, 0.16],
        cellLoc="center",
        loc="center",
        bbox=[0, 0.08, 1, 0.84],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for column in range(5):
        cell = table[(0, column)]
        cell.set_facecolor(COLORS["header"])
        cell.get_text().set_color("white")
        cell.get_text().set_weight("bold")
    for row_index, index in enumerate(indices, start=1):
        color = COLORS["correct"] if results["actual"][index] == results["predicted"][index] else COLORS["incorrect"]
        for column in range(5):
            table[(row_index, column)].set_facecolor(color)
    figure.text(
        0.5,
        0.025,
        "Rows are a seeded random sample from validation features. Confidence is maximum softmax output and is not calibrated.",
        ha="center",
        fontsize=8,
    )
    save_figure(figure, output_dir / "hasta-validation-sample-predictions.png")


def plot_navarasa_cnn_history(output_dir):
    history = read_json(navarasa_cnn.OUTPUT_DIR / "training_history.json")
    epochs = list(range(1, len(history["train_loss"]) + 1))
    plot_history(
        epochs,
        history["train_accuracy"],
        history["val_accuracy"],
        history["train_loss"],
        history["val_loss"],
        output_dir,
        "Navarasa CNN",
    )


def evaluate_navarasa_cnn_test(output_dir):
    rows = navarasa_cnn.read_csv_rows(navarasa_cnn.TEST_CSV)
    loader = DataLoader(
        navarasa_cnn.NavarasaDataset(rows, augment=False),
        batch_size=navarasa_cnn.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    checkpoint = torch.load(
        navarasa_cnn.OUTPUT_DIR / "best_navarasa_cnn.pth",
        map_location="cpu",
        weights_only=False,
    )
    model = navarasa_cnn.NavarasaCNN(len(navarasa_cnn.CLASS_NAMES))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    actual = []
    predicted = []
    with torch.inference_mode():
        for images, labels in loader:
            predicted.extend(model(images).argmax(dim=1).numpy().tolist())
            actual.extend(labels.numpy().tolist())
    accuracy = float(accuracy_score(actual, predicted))
    saved_metrics = read_json(navarasa_cnn.OUTPUT_DIR / "metrics.json")
    if len(rows) != saved_metrics["test_images"]:
        raise ValueError("Navarasa CNN test CSV count does not match saved test metrics")
    if abs(accuracy - saved_metrics["test_accuracy"]) > 1e-10:
        raise ValueError("Saved Navarasa CNN test evaluation does not reproduce metrics.json")

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=np.arange(len(navarasa_cnn.CLASS_NAMES)),
    )
    plot_confusion_matrix(
        matrix,
        navarasa_cnn.CLASS_NAMES,
        f'Navarasa CNN test confusion matrix (n={len(actual)}, accuracy={accuracy:.1%})',
        output_dir / "test_confusion_matrix.png",
    )
    return {"samples": len(actual), "accuracy": accuracy}


def plot_grouped_history(output_dir):
    history = read_json(
        navarasa_grouped.OUTPUT_ROOT / "cnn" / "training_history.json"
    )
    plot_history(
        [entry["epoch"] for entry in history],
        [entry["train_accuracy"] for entry in history],
        [entry["validation_accuracy"] for entry in history],
        [entry["train_loss"] for entry in history],
        [entry["validation_loss"] for entry in history],
        output_dir,
        "Navarasa grouped split v1",
    )


def evaluate_grouped_validation(output_dir):
    rows = navarasa_grouped.read_split_rows("validation")
    model, image_size, mean, std, _ = navarasa_grouped.load_architecture(
        "cnn",
        pretrained=False,
    )
    dataset = navarasa_grouped.NavarasaDataset(
        rows,
        image_size,
        mean,
        std,
        augment=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )
    model.load_state_dict(
        torch.load(
            navarasa_grouped.OUTPUT_ROOT / "cnn" / "best_model.pth",
            map_location="cpu",
            weights_only=False,
        )["model_state_dict"]
    )
    results = navarasa_grouped.evaluate(model, loader, torch.device("cpu"))
    saved_metrics = read_json(
        navarasa_grouped.OUTPUT_ROOT / "cnn" / "validation_metrics.json"
    )
    if saved_metrics["test_split_loaded"]:
        raise ValueError("Grouped v1 documentation must not label validation data as test data")
    if len(rows) != saved_metrics["validation_images"]:
        raise ValueError("Grouped v1 validation CSV count does not match saved metrics")
    if abs(results["accuracy"] - saved_metrics["validation_metrics"]["accuracy"]) > 1e-10:
        raise ValueError("Grouped v1 validation evaluation does not reproduce saved metrics")

    plot_confusion_matrix(
        results["confusion_matrix"],
        navarasa_grouped.CLASS_NAMES,
        f'Navarasa grouped split v1 validation confusion matrix (n={len(rows)}, accuracy={results["accuracy"]:.1%})',
        output_dir / "validation_confusion_matrix.png",
    )
    return {"samples": len(rows), "accuracy": results["accuracy"]}


def main():
    hasta_dir = GRAPH_ROOT
    results = evaluate_hasta_validation()
    plot_confusion_matrix(
        results["confusion_matrix"],
        results["classes"],
        f'Hasta MLP validation confusion matrix (n={results["sample_count"]}, accuracy={results["accuracy"]:.1%})',
        hasta_dir / "hasta-validation-confusion-matrix.png",
    )
    plot_hasta_report(results, hasta_dir)
    plot_hasta_class_accuracy(results, hasta_dir)
    plot_hasta_sample_predictions(results, hasta_dir)

    cnn_dir = GRAPH_ROOT / "navarasa-cnn"
    plot_navarasa_cnn_history(cnn_dir)
    cnn_evaluation = evaluate_navarasa_cnn_test(cnn_dir)

    grouped_dir = GRAPH_ROOT / "navarasa-grouped-v1"
    plot_grouped_history(grouped_dir)
    grouped_evaluation = evaluate_grouped_validation(grouped_dir)

    print(json.dumps({
        "hasta_validation": {
            "samples": results["sample_count"],
            "accuracy": results["accuracy"],
            "classes_with_validation_support": int((results["confusion_matrix"].sum(axis=1) > 0).sum()),
            "classes_without_validation_support": [
                name for name, count in zip(results["classes"], results["confusion_matrix"].sum(axis=1))
                if count == 0
            ],
        },
        "navarasa_cnn_test": cnn_evaluation,
        "navarasa_grouped_v1_validation": grouped_evaluation,
        "graph_directory": str(GRAPH_ROOT),
    }, indent=2))


if __name__ == "__main__":
    main()
