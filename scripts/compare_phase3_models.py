import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
from core.model import LandmarkMLP


def evaluate_model(model_dir: Path, cache_path: Path, output_dir: Path):
    with np.load(cache_path, allow_pickle=True) as cache:
        classes = [str(name) for name in cache["classes"]]
        features = np.asarray(cache["X_val"], dtype=np.float32)
        actual = np.asarray(cache["y_val"], dtype=np.int64)

    if len(features) == 0:
        raise ValueError(f"No clean validation features in {cache_path}")

    metadata = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    if classes != metadata["classes"]:
        raise ValueError(f"Class order mismatch for {model_dir}")

    model = LandmarkMLP(input_dim=metadata["input_dim"], num_classes=len(classes))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        predicted = model(torch.from_numpy(features)).argmax(dim=1).numpy()

    labels = np.arange(len(classes))
    report = classification_report(
        actual,
        predicted,
        labels=labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=labels)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "precision", "recall", "f1_score", "support"])
        for index, class_name in enumerate(classes):
            row = report[class_name]
            writer.writerow([
                class_name,
                row["precision"],
                row["recall"],
                row["f1-score"],
                row["support"],
            ])

    np.savetxt(output_dir / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")

    figure, axis = plt.subplots(figsize=(22, 20))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted",
        ylabel="Actual",
        title=f'{metadata["loss_mode"]} clean validation confusion matrix',
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    result = {
        "model_dir": str(model_dir),
        "cache_path": str(cache_path),
        "loss_mode": metadata["loss_mode"],
        "validation_samples": int(len(actual)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
        "per_class_metrics_csv": str(output_dir / "per_class_metrics.csv"),
        "confusion_matrix_csv": str(output_dir / "confusion_matrix.csv"),
        "confusion_matrix_png": str(output_dir / "confusion_matrix.png"),
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Compare Phase 3 Hasta Mudra models")
    parser.add_argument(
        "--cache",
        default=str(ROOT / "outputs" / "mudra_landmarks_cache_phase3_clean_v2.npz"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            str(ROOT / "outputs" / "models" / "phase3_clean" / "mudra_mlp_v2_unweighted"),
            str(ROOT / "outputs" / "models" / "phase3_clean" / "mudra_mlp_v2_weighted_loss"),
            str(ROOT / "outputs" / "models" / "phase3_clean" / "mudra_mlp_v2_balanced_sampling"),
        ],
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "outputs" / "phase3_clean_comparison"),
    )
    args = parser.parse_args()

    results = []
    for model_dir_text in args.models:
        model_dir = Path(model_dir_text)
        model_name = model_dir.name
        result = evaluate_model(
            model_dir=model_dir,
            cache_path=Path(args.cache),
            output_dir=Path(args.output) / model_name,
        )
        results.append(result)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
