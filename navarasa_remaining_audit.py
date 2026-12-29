from pathlib import Path
import re

root = Path("datasets/DATASET_NAVARASA")

pattern = re.compile(r"^[A-Za-z]+(\d+)(?:_(\d+))?_(\d+)$")

for folder in sorted(p for p in root.iterdir() if p.is_dir()):
    unmatched = [
        f.name for f in folder.iterdir()
        if f.is_file() and not pattern.match(f.stem)
    ]

    print(f"\n{folder.name}: {len(unmatched)} unmatched")
    for name in unmatched[:15]:
        print(name)
