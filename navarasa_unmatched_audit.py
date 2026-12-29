from pathlib import Path
import re

root = Path("datasets/DATASET_NAVARASA")

for folder in sorted(p for p in root.iterdir() if p.is_dir()):
    unmatched = []

    for file in folder.iterdir():
        if file.is_file() and not re.match(r"^[A-Za-z]+\d+_\d+$", file.stem):
            unmatched.append(file.name)

    print(f"\n{folder.name} - {len(unmatched)} unmatched files")
    for name in unmatched[:10]:
        print(" ", name)
