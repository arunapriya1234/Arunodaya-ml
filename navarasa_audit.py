import os
import hashlib
from collections import Counter, defaultdict
from PIL import Image

ROOT = "datasets"
DATASETS = ["DATASET_NAVARASA", "NAVARASA_AUGMENTED"]

def image_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

for dataset in DATASETS:
    base = os.path.join(ROOT, dataset)
    print("\n" + "=" * 65)
    print("DATASET:", dataset)
    print("=" * 65)

    if not os.path.isdir(base):
        print("FOLDER NOT FOUND:", base)
        continue

    class_counts = Counter()
    hashes = defaultdict(list)
    small_images = Counter()
    total = 0
    failures = 0

    for current, dirs, files in os.walk(base):
        for filename in files:
            path = os.path.join(current, filename)
            try:
                with Image.open(path) as img:
                    width, height = img.size
                    img.verify()

                if not filename.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp", ".webp")
                ):
                    continue

                total += 1
                relative = os.path.relpath(path, base)
                parts = relative.split(os.sep)
                class_name = parts[0] if len(parts) > 1 else "ROOT_OR_UNKNOWN"

                class_counts[class_name] += 1
                hashes[image_hash(path)].append(relative)

                if width < 64 or height < 64:
                    small_images[class_name] += 1

            except Exception:
                failures += 1

    print("Total images:", total)
    print("Decode failures:", failures)
    print("\nCLASS COUNTS:")
    for name, count in sorted(class_counts.items()):
        print(f"{name}: {count}")

    print("\nIMAGES BELOW 64 PIXELS:")
    for name, count in sorted(small_images.items()):
        print(f"{name}: {count}")

    duplicates = [paths for paths in hashes.values() if len(paths) > 1]
    print("\nEXACT DUPLICATE GROUPS:", len(duplicates))
    for group in duplicates[:20]:
        print(group)

    print("\n" + "-" * 65)

print("\nAUDIT COMPLETE. No dataset files were changed.")
