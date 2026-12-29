import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps, ImageEnhance
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent
SPLIT_DIR = ROOT / "datasets" / "navarasa_split"
OUTPUT_DIR = ROOT / "outputs" / "navarasa_cnn"

TRAIN_CSV = SPLIT_DIR / "train.csv"
TEST_CSV = SPLIT_DIR / "test.csv"

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.001
PATIENCE = 5
SEED = 42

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

LABEL_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

DEVICE = torch.device("cpu")
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


# ---------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------------------------------------------------------
# CSV READING
# ---------------------------------------------------------

def read_csv_rows(csv_path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV file: {csv_path}")

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        headers = reader.fieldnames or []

    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    path_candidates = [
        "path", "image_path", "filepath", "file_path",
        "image", "filename", "file"
    ]
    label_candidates = [
        "label", "class", "category", "class_name", "rasa"
    ]

    path_column = next(
        (name for name in path_candidates if name in headers), None
    )
    label_column = next(
        (name for name in label_candidates if name in headers), None
    )

    if path_column is None or label_column is None:
        raise ValueError(
            f"Could not identify image and label columns in {csv_path}.\n"
            f"Available columns: {headers}\n"
            "Expected a path column and a label column."
        )

    cleaned = []

    for row in rows:
        raw_path = str(row[path_column]).strip()
        raw_label = str(row[label_column]).strip()

        if not raw_path or not raw_label:
            continue

        label = CLASS_MAP.get(raw_label, raw_label)

        if label not in LABEL_TO_INDEX:
            raise ValueError(
                f"Unknown class label '{raw_label}' in {csv_path}"
            )

        image_path = Path(raw_path)
        if not image_path.is_absolute():
            image_path = ROOT / image_path

        if not image_path.exists():
            raise FileNotFoundError(f"Image does not exist: {image_path}")

        cleaned.append({
            "path": str(image_path),
            "label": label,
        })

    return cleaned


# ---------------------------------------------------------
# IMAGE PREPROCESSING
# ---------------------------------------------------------

def prepare_image(image_path, augment=False):
    image = Image.open(image_path).convert("RGB")

    # Preserve aspect ratio and pad to a square.
    image = ImageOps.pad(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BILINEAR,
        color=(0, 0, 0),
        centering=(0.5, 0.5),
    )

    if augment:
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
    array = (array - 0.5) / 0.5
    array = np.transpose(array, (2, 0, 1)).copy()

    return torch.from_numpy(array)


class NavarasaDataset(Dataset):
    def __init__(self, rows, augment=False):
        self.rows = rows
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = prepare_image(row["path"], self.augment)
        label = LABEL_TO_INDEX[row["label"]]
        return image, label


# ---------------------------------------------------------
# CNN MODEL
# ---------------------------------------------------------

class NavarasaCNN(nn.Module):
    def __init__(self, number_of_classes=9):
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

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ---------------------------------------------------------
# TRAINING AND EVALUATION
# ---------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_predictions = []
    all_targets = []

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)
        all_predictions.extend(predictions.cpu().numpy().tolist())
        all_targets.extend(labels.cpu().numpy().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_targets, all_predictions)

    return average_loss, accuracy


def predict(model, loader):
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(DEVICE))
            predictions.extend(
                outputs.argmax(dim=1).cpu().numpy().tolist()
            )
            targets.extend(labels.numpy().tolist())

    return np.array(targets), np.array(predictions)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n==========================================")
    print("       ARUNODAYA - NAVARASA TRAINING")
    print("==========================================")
    print("Device:", DEVICE)
    print("Image size:", IMAGE_SIZE)
    print("Classes:", len(CLASS_NAMES))

    all_train_rows = read_csv_rows(TRAIN_CSV)
    test_rows = read_csv_rows(TEST_CSV)

    train_rows, val_rows = train_test_split(
        all_train_rows,
        test_size=0.10,
        random_state=SEED,
        stratify=[row["label"] for row in all_train_rows],
    )

    print("\nDataset split:")
    print("Training:", len(train_rows))
    print("Validation:", len(val_rows))
    print("Final test:", len(test_rows))

    print("\nTraining class distribution:")
    for class_name in CLASS_NAMES:
        count = sum(row["label"] == class_name for row in train_rows)
        print(f"{class_name:12s}: {count}")

    train_dataset = NavarasaDataset(train_rows, augment=True)
    val_dataset = NavarasaDataset(val_rows, augment=False)
    test_dataset = NavarasaDataset(test_rows, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = NavarasaCNN(len(CLASS_NAMES)).to(DEVICE)

    # Class weights reduce the effect of class imbalance.
    class_counts = np.bincount(
        [LABEL_TO_INDEX[row["label"]] for row in train_rows],
        minlength=len(CLASS_NAMES),
    )
    weights = len(train_rows) / (
        len(CLASS_NAMES) * np.maximum(class_counts, 1)
    )
    class_weights = torch.tensor(weights, dtype=torch.float32)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    checkpoint_path = OUTPUT_DIR / "best_navarasa_cnn.pth"

    print("\nStarting training...\n")
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion
        )

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        elapsed = time.time() - epoch_start

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy * 100:.2f}% | "
            f"Time: {elapsed:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "image_size": IMAGE_SIZE,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
                "architecture": "NavarasaCNN",
            }, checkpoint_path)

            print("  Best model checkpoint saved.")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    total_training_time = time.time() - start_time

    # Load the best validation checkpoint before final test.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    print("\nEvaluating on untouched test set...")
    y_true, y_pred = predict(model, test_loader)

    test_accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
    )

    print("\n==========================================")
    print("             FINAL TEST RESULTS")
    print("==========================================")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Best epoch: {best_epoch}")
    print(f"Training time: {total_training_time / 60:.1f} minutes")

    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
    ))

    # Save machine-readable metrics.
    metrics = {
        "test_accuracy": float(test_accuracy),
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_val_loss),
        "training_time_minutes": float(total_training_time / 60),
        "train_images": len(train_rows),
        "validation_images": len(val_rows),
        "test_images": len(test_rows),
        "class_names": CLASS_NAMES,
        "classification_report": report,
        "dataset_split_note": (
            "Random image-level stratified split. "
            "Performer-independent separation is not guaranteed."
        ),
    }

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    with open(OUTPUT_DIR / "training_history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    # Plot training and validation curves.
    epochs_completed = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(9, 5))
    plt.plot(epochs_completed, history["train_accuracy"], label="Training")
    plt.plot(epochs_completed, history["val_accuracy"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Navarasa CNN - Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(epochs_completed, history["train_loss"], label="Training")
    plt.plot(epochs_completed, history["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Navarasa CNN - Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_curve.png", dpi=200)
    plt.close()

    # Confusion matrix.
    plt.figure(figsize=(10, 8))
    plt.imshow(matrix, interpolation="nearest")
    plt.title("Navarasa CNN - Test Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(CLASS_NAMES))
    plt.xticks(ticks, CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(ticks, CLASS_NAMES)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    print("\nSaved outputs in:")
    print(OUTPUT_DIR)
    print("\nFiles created:")
    print("- best_navarasa_cnn.pth")
    print("- metrics.json")
    print("- training_history.json")
    print("- accuracy_curve.png")
    print("- loss_curve.png")
    print("- confusion_matrix.png")
    print("\nTraining and evaluation completed.")


if __name__ == "__main__":
    main()
