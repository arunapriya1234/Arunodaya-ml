import cv2
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "DATASET_NAVARASA"
OUTPUT = ROOT / "outputs" / "navarasa_cnn"
OUTPUT.mkdir(parents=True, exist_ok=True)

results = []
dimensions = Counter()
class_counts = Counter()

for class_dir in sorted(DATASET.iterdir()):
    if not class_dir.is_dir():
        continue

    for path in class_dir.rglob("*"):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        image = cv2.imread(str(path))
        if image is None:
            results.append([class_dir.name, str(path), 0, 0, 0, "Unreadable"])
            continue

        height, width = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

        dimensions[(width, height)] += 1
        class_counts[class_dir.name] += 1

        if min(width, height) < 64:
            status = "Low resolution"
        elif blur_score < 50:
            status = "Potentially blurry"
        else:
            status = "OK"

        results.append([
            class_dir.name,
            str(path),
            width,
            height,
            round(blur_score, 2),
            status
        ])

report = OUTPUT / "image_quality_audit.csv"

with open(report, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "class", "path", "width", "height",
        "blur_score", "status"
    ])
    writer.writerows(results)

print("\nIMAGE QUALITY AUDIT")
print("===================")
print("Total images:", len(results))
print("Unreadable:", sum(r[5] == "Unreadable" for r in results))
print("Low resolution:", sum(r[5] == "Low resolution" for r in results))
print("Potentially blurry:", sum(r[5] == "Potentially blurry" for r in results))
print("OK:", sum(r[5] == "OK" for r in results))

print("\nImages by class:")
for name, count in sorted(class_counts.items()):
    print(f"{name}: {count}")

print("\nFull report:", report)
