import os
import hashlib
from collections import defaultdict

ROOT = "datasets"
ORIGINAL = os.path.join(ROOT, "DATASET_NAVARASA")
AUGMENTED = os.path.join(ROOT, "NAVARASA_AUGMENTED")

def scan(folder):
    result = defaultdict(list)
    for root, _, files in os.walk(folder):
        for name in files:
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                path = os.path.join(root, name)
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(1024*1024), b""):
                        h.update(chunk)
                result[h.hexdigest()].append(path)
    return result

print("Scanning original dataset...")
original = scan(ORIGINAL)
print("Scanning augmented dataset...")
augmented = scan(AUGMENTED)

matches = set(original) & set(augmented)

print("\nEXACT CROSS-DATASET MATCHES:", len(matches))
for h in sorted(matches):
    print("\nMATCH:")
    print("ORIGINAL:", original[h])
    print("AUGMENTED:", augmented[h])

print("\nCross-dataset audit complete. No files modified.")
