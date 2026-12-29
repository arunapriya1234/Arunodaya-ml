import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "datasets" / "navarasa_split" / "train.csv"
TEST_CSV = ROOT / "datasets" / "navarasa_split" / "test.csv"
OUTPUT_DIR = ROOT / "outputs" / "navarasa_cnn"
OUTPUT_CSV = OUTPUT_DIR / "near_duplicate_candidates.csv"
OUTPUT_JSON = OUTPUT_DIR / "near_duplicate_audit.json"

HAMMING_THRESHOLD = 8
BATCH_SIZE = 32

def load_records(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

def calculate_hashes(records, split_name):
    hashes = []
    valid_records = []

    print(f"\nCalculating {split_name} image hashes...")

    for index, record in enumerate(records, start=1):
        image_path = ROOT / record["path"]

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            print(f"WARNING: Could not read: {image_path}")
            continue

        image_hash = cv2.img_hash.pHash(image).flatten()

        hashes.append(image_hash)
        valid_records.append(record)

        if index % 500 == 0:
            print(f"Processed {index}/{len(records)}")

    print(f"{split_name}: {len(valid_records)} valid images")
    return np.asarray(hashes, dtype=np.uint8), valid_records

def main():
    start_time = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading train and test CSV files...")
    train_records = load_records(TRAIN_CSV)
    test_records = load_records(TEST_CSV)

    print(f"Train images: {len(train_records)}")
    print(f"Test images: {len(test_records)}")

    train_hashes, train_records = calculate_hashes(
        train_records, "TRAIN"
    )
    test_hashes, test_records = calculate_hashes(
        test_records, "TEST"
    )

    if len(train_hashes) == 0 or len(test_hashes) == 0:
        raise RuntimeError("No valid images available for comparison.")

    lookup = np.array(
        [bin(value).count("1") for value in range(256)],
        dtype=np.uint8
    )

    candidates = []
    total_comparisons = 0

    print("\nComparing test images against training images...")
    print(f"Hamming distance threshold: {HAMMING_THRESHOLD}")

    for start in range(0, len(test_hashes), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(test_hashes))

        batch = test_hashes[start:end]

        xor = np.bitwise_xor(
            batch[:, None, :],
            train_hashes[None, :, :]
        )

        distances = lookup[xor].sum(axis=2)

        total_comparisons += distances.size

        rows, columns = np.where(
            distances <= HAMMING_THRESHOLD
        )

        for row, column in zip(rows, columns):
            test_record = test_records[start + row]
            train_record = train_records[column]

            distance = int(distances[row, column])

            candidates.append({
                "hamming_distance": distance,
                "test_class": test_record["class"],
                "train_class": train_record["class"],
                "same_class": (
                    test_record["class"] == train_record["class"]
                ),
                "test_path": test_record["path"],
                "train_path": train_record["path"],
                "test_sha256": test_record["sha256"],
                "train_sha256": train_record["sha256"]
            })

        print(
            f"Compared test images: {end}/{len(test_hashes)} | "
            f"Candidates found: {len(candidates)}"
        )

        del xor, distances

    candidates.sort(key=lambda item: item["hamming_distance"])

    fieldnames = [
        "hamming_distance",
        "test_class",
        "train_class",
        "same_class",
        "test_path",
        "train_path",
        "test_sha256",
        "train_sha256"
    ]

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(candidates)

    summary = {
        "train_images_compared": len(train_hashes),
        "test_images_compared": len(test_hashes),
        "total_comparisons": int(total_comparisons),
        "hamming_distance_threshold": HAMMING_THRESHOLD,
        "candidate_pairs_found": len(candidates),
        "same_class_candidates": sum(
            item["same_class"] for item in candidates
        ),
        "different_class_candidates": sum(
            not item["same_class"] for item in candidates
        ),
        "distance_0_to_4": sum(
            item["hamming_distance"] <= 4 for item in candidates
        ),
        "distance_5_to_8": sum(
            5 <= item["hamming_distance"] <= 8 for item in candidates
        ),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "note": (
            "Perceptual-hash matches are candidates only. "
            "They require visual review and are not confirmed duplicates."
        )
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== AUDIT COMPLETE ==========")
    print(json.dumps(summary, indent=4))
    print(f"\nCandidate CSV: {OUTPUT_CSV}")
    print(f"Summary JSON: {OUTPUT_JSON}")

if __name__ == "__main__":
    main()
