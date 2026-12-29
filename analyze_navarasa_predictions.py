import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "navarasa_cnn"

CSV_PATH = ROOT / "datasets" / "navarasa_split" / "test.csv"
MODEL_PATH = OUTPUT / "best_navarasa_cnn.pth"
REPORT_PATH = OUTPUT / "prediction_report.csv"

IMAGE_SIZE = 128
BATCH_SIZE = 32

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
    "Adbhuta", "Bhayanaka", "Bibhatsa",
    "Hasya", "Karuna", "Raudra",
    "Shanta", "Shringara", "Veera",
]

LABEL_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}


class NavarasaCNN(nn.Module):
    def __init__(self, number_of_classes=9):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 192, 3, padding=1),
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
        return self.classifier(self.features(x))


def load_image(path):
    image = Image.open(path).convert("RGB")

    image = ImageOps.pad(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BILINEAR,
        color=(0, 0, 0),
        centering=(0.5, 0.5),
    )

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    array = np.transpose(array, (2, 0, 1)).copy()

    return torch.from_numpy(array)


class PredictionDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return load_image(row["path"]), index


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    rows = []

    with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            image_path = Path(row["path"])

            if not image_path.is_absolute():
                image_path = ROOT / image_path

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            actual = CLASS_MAP.get(row["class"], row["class"])

            if actual not in LABEL_TO_INDEX:
                raise ValueError(f"Unknown class: {actual}")

            rows.append({
                "path": str(image_path),
                "actual": actual,
            })

    dataset = PredictionDataset(rows)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    torch.set_num_threads(4)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    model = NavarasaCNN(len(CLASS_NAMES))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results = [None] * len(rows)

    print(f"\nAnalysing {len(rows)} test images...\n")

    with torch.no_grad():
        for images, indices in loader:
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            confidences, predictions = probabilities.max(dim=1)

            for batch_index, original_index in enumerate(indices.tolist()):
                predicted = CLASS_NAMES[predictions[batch_index].item()]
                confidence = float(confidences[batch_index].item())
                actual = rows[original_index]["actual"]

                results[original_index] = {
                    "image_path": rows[original_index]["path"],
                    "actual_expression": actual,
                    "predicted_expression": predicted,
                    "confidence_percent": round(confidence * 100, 2),
                    "result": "Correct" if actual == predicted else "Incorrect",
                }

    with open(REPORT_PATH, "w", newline="", encoding="utf-8-sig") as file:
        columns = [
            "image_path",
            "actual_expression",
            "predicted_expression",
            "confidence_percent",
            "result",
        ]

        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    correct = sum(r["result"] == "Correct" for r in results)
    incorrect = len(results) - correct

    print("======================================")
    print("       PREDICTION ANALYSIS")
    print("======================================")
    print("Total images:", len(results))
    print("Correct predictions:", correct)
    print("Incorrect predictions:", incorrect)
    print("Accuracy:", round(correct / len(results) * 100, 2), "%")
    print("\nMisclassified images by expression:")

    for class_name in CLASS_NAMES:
        errors = sum(
            r["actual_expression"] == class_name
            and r["result"] == "Incorrect"
            for r in results
        )
        print(f"{class_name:12s}: {errors}")

    print("\nReport saved to:")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
