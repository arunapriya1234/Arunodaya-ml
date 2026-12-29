from pathlib import Path
from collections import defaultdict, Counter
import hashlib

original = Path("datasets/DATASET_NAVARASA")
augmented = Path("datasets/NAVARASA_AUGMENTED")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def get_hashes(root):
    result = defaultdict(list)

    for file in root.rglob("*"):
        if file.is_file() and file.suffix.lower() in extensions:
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            result[digest].append(file)

    return result

print("Scanning original dataset...")
original_hashes = get_hashes(original)

print("Scanning augmented dataset...")
augmented_hashes = get_hashes(augmented)

common = set(original_hashes) & set(augmented_hashes)

class_counts = Counter()
original_files = 0
augmented_files = 0

for digest in common:
    for file in original_hashes[digest]:
        class_counts[file.relative_to(original).parts[0]] += 1
        original_files += 1

    augmented_files += len(augmented_hashes[digest])

print("\n========== CROSS-DATASET AUDIT SUMMARY ==========")
print("Unique matching image hashes:", len(common))
print("Matching original files:", original_files)
print("Matching augmented files:", augmented_files)

print("\nCLASS-WISE MATCHES:")
for name, count in sorted(class_counts.items()):
    print(f"{name}: {count}")

print("\nAudit complete. No files modified.")
