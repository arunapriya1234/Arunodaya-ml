import argparse
import csv
import ctypes
import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
SPLIT_DIR = ROOT / "datasets" / "navarasa_split_grouped_v1_2026-11-10"
OUTPUT_ROOT = ROOT / "outputs" / "navarasa_model_comparison_v1_2026-11-10"

CLASS_MAP = {
    "Adbhutha": "Adbhuta",
    "Bhayaanaka": "Bhayanaka",
    "Bheebhatsya": "Bibhatsa",
    "Hasya": "Hasya",
    "Karuna": "Karuna",
    "Roudra": "Raudra",
    "Shaanta": "Shanta",
    "Shringaara": "Shringara",
    "Veera": "Veera",
}
CLASS_NAMES = [
    "Adbhuta",
    "Bhayanaka",
    "Bibhatsa",
    "Hasya",
    "Karuna",
    "Raudra",
    "Shanta",
    "Shringara",
    "Veera",
]
LABEL_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as file:
        json.dump(data, file, indent=2)
        file.flush()
        os.fsync(file.fileno())
        temporary_path = Path(file.name)
    os.replace(temporary_path, path)


def atomic_torch_save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary_path)
    os.replace(temporary_path, path)


def available_memory_bytes():
    if os.name != "nt":
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullAvailPhys)


def read_split_rows(split_name):
    path = SPLIT_DIR / f"{split_name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing grouped split CSV: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No records in grouped split CSV: {path}")

    cleaned = []
    for row in rows:
        label = CLASS_MAP.get(row["class"], row["class"])
        if label not in LABEL_TO_INDEX:
            raise ValueError(f"Unexpected class label '{row['class']}' in {path}")
        image_path = ROOT / Path(row["path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image referenced by split: {image_path}")
        cleaned.append({"path": image_path, "label": label})
    return cleaned


def load_architecture(name, pretrained):
    if name == "cnn":
        model = NavarasaCNN(len(CLASS_NAMES))
        return model, 128, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), "NavarasaCNN"

    from torchvision.models import (
        EfficientNet_B0_Weights,
        MobileNet_V3_Large_Weights,
        efficientnet_b0,
        mobilenet_v3_large,
    )

    if name == "mobilenet_v3_large":
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_large(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASS_NAMES))
        preprocessing = weights.transforms() if weights else None
        architecture = "MobileNetV3-Large pretrained frozen backbone"
    elif name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASS_NAMES))
        preprocessing = weights.transforms() if weights else None
        architecture = "EfficientNet-B0 pretrained frozen backbone"
    else:
        raise ValueError(f"Unsupported model: {name}")

    if pretrained:
        for parameter in model.features.parameters():
            parameter.requires_grad = False

    size = 224
    mean = tuple(preprocessing.mean)
    std = tuple(preprocessing.std)
    return model, size, mean, std, architecture


class NavarasaCNN(nn.Module):
    def __init__(self, number_of_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, number_of_classes),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


class NavarasaDataset(Dataset):
    def __init__(self, rows, image_size, mean, std, augment=False):
        self.rows = rows
        self.image_size = image_size
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = ImageOps.pad(
                image,
                (self.image_size, self.image_size),
                method=Image.Resampling.BILINEAR,
                color=(0, 0, 0),
                centering=(0.5, 0.5),
            )
            if self.augment:
                if random.random() < 0.5:
                    image = ImageOps.mirror(image)
                if random.random() < 0.35:
                    image = image.rotate(
                        random.uniform(-8, 8),
                        resample=Image.Resampling.BILINEAR,
                        fillcolor=(0, 0, 0),
                    )
                if random.random() < 0.4:
                    image = ImageEnhance.Brightness(image).enhance(
                        random.uniform(0.85, 1.15)
                    )
                if random.random() < 0.4:
                    image = ImageEnhance.Contrast(image).enhance(
                        random.uniform(0.85, 1.15)
                    )
            array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - self.mean) / self.std
        tensor = torch.from_numpy(np.transpose(array, (2, 0, 1)).copy())
        return tensor, LABEL_TO_INDEX[row["label"]]


def evaluate(model, loader, device, criterion=None):
    model.eval()
    targets = []
    predictions = []
    total_loss = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            if criterion is not None:
                total_loss += criterion(logits, labels).item() * labels.size(0)
            targets.extend(labels.cpu().numpy().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "loss": total_loss / len(loader.dataset) if criterion else None,
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=list(range(len(CLASS_NAMES)))
        ).tolist(),
    }


def plot_history(history, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [entry["epoch"] for entry in history]
    for metric, filename, ylabel, title in (
        ("accuracy", "accuracy_curve.png", "Accuracy", "Train and validation accuracy"),
        ("loss", "loss_curve.png", "Loss", "Train and validation loss"),
    ):
        figure, axis = plt.subplots(figsize=(9, 5))
        axis.plot(epochs, [entry[f"train_{metric}"] for entry in history], label="Train")
        axis.plot(epochs, [entry[f"validation_{metric}"] for entry in history], label="Validation")
        axis.set(xlabel="Epoch", ylabel=ylabel, title=title)
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=180)
        plt.close(figure)


def save_confusion_matrix(matrix, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    ticks = np.arange(len(CLASS_NAMES))
    axis.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title="Grouped validation confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = max((max(row) for row in matrix), default=0) / 2
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=8,
            )
    figure.tight_layout()
    figure.savefig(output_dir / "validation_confusion_matrix.png", dpi=180)
    plt.close(figure)


def inference_benchmark(model, image_size, mean, std, device):
    sample = torch.zeros((1, 3, image_size, image_size), dtype=torch.float32, device=device)
    model.eval()
    with torch.inference_mode():
        for _ in range(5):
            model(sample)
        timings = []
        for _ in range(30):
            start = time.perf_counter()
            model(sample)
            timings.append(time.perf_counter() - start)
    timings.sort()
    return {
        "single_image_median_seconds": float(np.median(timings)),
        "single_image_p90_seconds": float(np.percentile(timings, 90)),
        "warmup_iterations": 5,
        "timed_iterations": len(timings),
        "input_size": [image_size, image_size],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=("cnn", "mobilenet_v3_large", "efficientnet_b0"),
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch-size, and patience must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cpu")

    output_dir = OUTPUT_ROOT / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = read_split_rows("train")
    validation_rows = read_split_rows("validation")
    train_paths = {str(row["path"]) for row in train_rows}
    validation_paths = {str(row["path"]) for row in validation_rows}
    if train_paths & validation_paths:
        raise ValueError("Train and validation paths overlap")

    model, image_size, mean, std, architecture = load_architecture(
        args.model, pretrained=args.model != "cnn"
    )
    model.to(device)
    train_dataset = NavarasaDataset(train_rows, image_size, mean, std, augment=True)
    validation_dataset = NavarasaDataset(
        validation_rows, image_size, mean, std, augment=False
    )
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=train_generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    class_counts = np.bincount(
        [LABEL_TO_INDEX[row["label"]] for row in train_rows],
        minlength=len(CLASS_NAMES),
    )
    class_weights = len(train_rows) / (
        len(CLASS_NAMES) * np.maximum(class_counts, 1)
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    history = []
    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    elapsed_before_resume = 0.0
    start_epoch = 1
    latest_path = output_dir / "latest_checkpoint.pth"
    best_path = output_dir / "best_model.pth"
    history_path = output_dir / "training_history.json"

    if args.resume and latest_path.exists():
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        history = checkpoint["history"]
        best_macro_f1 = checkpoint["best_macro_f1"]
        best_epoch = checkpoint["best_epoch"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        elapsed_before_resume = checkpoint["elapsed_training_seconds"]
        start_epoch = checkpoint["completed_epoch"] + 1
        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if "train_generator_state" in checkpoint:
            train_generator.set_state(checkpoint["train_generator_state"])
        else:
            for _ in range(checkpoint["completed_epoch"]):
                torch.empty((), dtype=torch.int64).random_(generator=train_generator)
                torch.randperm(len(train_rows), generator=train_generator)
                torch.randperm(len(train_rows), generator=train_generator)
        print(f"Resuming {args.model} at epoch {start_epoch}", flush=True)

    print(
        json.dumps(
            {
                "model": args.model,
                "architecture": architecture,
                "device": str(device),
                "threads": torch.get_num_threads(),
                "train_images": len(train_rows),
                "validation_images": len(validation_rows),
                "test_split_loaded": False,
                "batch_size": args.batch_size,
                "image_size": image_size,
                "trainable_parameters": sum(p.numel() for p in trainable_parameters),
                "available_memory_bytes": available_memory_bytes(),
                "resume": args.resume,
                "output_dir": str(output_dir),
            }
        ),
        flush=True,
    )

    session_start = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_seen = 0
        for batch_index, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_seen += labels.size(0)
            if batch_index % 10 == 0:
                print(
                    f"{args.model} epoch={epoch} batch={batch_index}/{len(train_loader)} "
                    f"available_memory_bytes={available_memory_bytes()}",
                    flush=True,
                )

        validation_metrics = evaluate(model, validation_loader, device, criterion)
        scheduler.step(validation_metrics["macro_f1"])
        epoch_entry = {
            "epoch": epoch,
            "train_loss": total_loss / total_seen,
            "train_accuracy": total_correct / total_seen,
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_balanced_accuracy": validation_metrics["balanced_accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        history.append(epoch_entry)

        if validation_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = validation_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_torch_save(
                best_path,
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "architecture": architecture,
                    "model": args.model,
                    "image_size": image_size,
                    "normalization_mean": mean,
                    "normalization_std": std,
                    "best_epoch": best_epoch,
                    "validation_macro_f1": best_macro_f1,
                    "split_version": "navarasa_split_grouped_v1_2026-11-10",
                },
            )
        else:
            epochs_without_improvement += 1

        elapsed = elapsed_before_resume + time.perf_counter() - session_start
        atomic_torch_save(
            latest_path,
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
                "best_macro_f1": best_macro_f1,
                "best_epoch": best_epoch,
                "epochs_without_improvement": epochs_without_improvement,
                "completed_epoch": epoch,
                "elapsed_training_seconds": elapsed,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "train_generator_state": train_generator.get_state(),
            },
        )
        atomic_json(history_path, history)
        atomic_json(
            output_dir / "progress.json",
            {
                "model": args.model,
                "completed_epoch": epoch,
                "best_epoch": best_epoch,
                "best_validation_macro_f1": best_macro_f1,
                "epochs_without_improvement": epochs_without_improvement,
                "elapsed_training_seconds": elapsed,
                "available_memory_bytes": available_memory_bytes(),
                "last_epoch": epoch_entry,
            },
        )
        print(json.dumps(epoch_entry), flush=True)
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after epoch {epoch}", flush=True)
            break

    best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    final_validation = evaluate(model, validation_loader, device)
    inference = inference_benchmark(model, image_size, mean, std, device)
    metrics = {
        "model": args.model,
        "architecture": architecture,
        "split_version": "navarasa_split_grouped_v1_2026-11-10",
        "selection_metric": "validation macro-F1",
        "best_epoch": best_epoch,
        "epochs_completed": history[-1]["epoch"] if history else 0,
        "training_seconds": elapsed_before_resume + time.perf_counter() - session_start,
        "train_images": len(train_rows),
        "validation_images": len(validation_rows),
        "test_split_loaded": False,
        "validation_metrics": final_validation,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "best_checkpoint_bytes": best_path.stat().st_size,
        "inference_benchmark": inference,
        "limitations": [
            "No verified performer or recording/session metadata; not performer-independent validation.",
            "1,810 Hamming-distance-2 candidate pairs cross split partitions and remain unresolved.",
            "Five mixed-label visual groups are in validation; labels were not changed.",
            "Model selection uses validation data; the independent test split has not been loaded.",
        ],
    }
    atomic_json(output_dir / "validation_metrics.json", metrics)
    plot_history(history, output_dir)
    save_confusion_matrix(final_validation["confusion_matrix"], output_dir)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
