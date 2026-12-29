from pathlib import Path
import hashlib
import random
import json
import csv
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "DATASET_NAVARASA"
OUTPUT = ROOT / "datasets" / "navarasa_split"
SEED = 42
TEST_RATIO = 0.20

if not DATASET.is_dir():
    raise SystemExit(f"Dataset folder not found: {DATASET}")

classes = sorted(p.name for p in DATASET.iterdir() if p.is_dir())
if len(classes) != 9:
    raise SystemExit(f"Expected 9 class folders, found {len(classes)}: {classes}")

records = []
hash_labels = defaultdict(set)

for class_name in classes:
    folder = DATASET / class_name
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append({
            "class": class_name,
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": digest
        })
        hash_labels[digest].add(class_name)

conflicts = {h: labels for h, labels in hash_labels.items() if len(labels) > 1}
if conflicts:
    raise SystemExit(
        f"Found {len(conflicts)} identical images assigned to different classes. "
        "Resolve these before splitting. No split was created."
    )

by_class = defaultdict(dict)
for record in records:
    by_class[record["class"]][record["sha256"]] = record

rng = random.Random(SEED)
train, test = [], []
report = {}

for class_name in classes:
    unique_records = list(by_class[class_name].values())
    rng.shuffle(unique_records)

    if len(unique_records) < 2:
        raise SystemExit(f"Not enough unique images in class {class_name}")

    test_count = max(1, round(len(unique_records) * TEST_RATIO))
    test_count = min(test_count, len(unique_records) - 1)

    test.extend(unique_records[:test_count])
    train.extend(unique_records[test_count:])

train_hashes = {r["sha256"] for r in train}
test_hashes = {r["sha256"] for r in test}
overlap = train_hashes & test_hashes

if overlap:
    raise SystemExit(f"Leakage detected: {len(overlap)} hashes appear in both splits.")

OUTPUT.mkdir(parents=True, exist_ok=True)

for name, rows in [("train.csv", train), ("test.csv", test)]:
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "path", "sha256"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["class"], r["path"])))

for class_name in classes:
    report[class_name] = {
        "total": len(by_class[class_name]),
        "train": sum(r["class"] == class_name for r in train),
        "test": sum(r["class"] == class_name for r in test)
    }

summary = {
    "dataset": "DATASET_NAVARASA only",
    "seed": SEED,
    "test_ratio": TEST_RATIO,
    "total_images_scanned": len(records),
    "total_unique_images": len(train) + len(test),
    "train_total": len(train),
    "test_total": len(test),
    "train_test_sha256_overlap": len(overlap),
    "cross_class_duplicate_hashes": len(conflicts),
    "performer_independent_split_guaranteed": False,
    "limitation": "Performer IDs are not available; performer-independent evaluation cannot be guaranteed.",
    "classes": report
}

(OUTPUT / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(json.dumps(summary, indent=2))
print(f"\nSplit files saved in: {OUTPUT}")
