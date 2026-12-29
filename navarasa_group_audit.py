from pathlib import Path
from collections import defaultdict, Counter
import re

root = Path("datasets/DATASET_NAVARASA")

for folder in sorted(p for p in root.iterdir() if p.is_dir()):
    groups = Counter()

    for file in folder.iterdir():
        if not file.is_file():
            continue

        match = re.match(r"^[A-Za-z]+(\d+)_\d+$", file.stem)

        if match:
            groups[match.group(1)] += 1
        else:
            groups["UNMATCHED"] += 1

    print(f"\n{folder.name}")
    print("Number of filename groups:", len(groups))
    print("Group counts:", dict(sorted(groups.items())))
