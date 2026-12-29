from pathlib import Path
from collections import Counter
import re

root = Path("datasets/DATASET_NAVARASA")
all_groups = {}

pattern = re.compile(r"^[A-Za-z]+(\d+)(?:_(\d+))?_(\d+)$")

for folder in sorted(p for p in root.iterdir() if p.is_dir()):
    groups = Counter()
    unmatched = []

    for file in folder.iterdir():
        if not file.is_file():
            continue

        match = pattern.match(file.stem)

        if match:
            group = match.group(1)
            if match.group(2):
                group += "_" + match.group(2)
            groups[group] += 1
        else:
            unmatched.append(file.name)

    all_groups[folder.name] = set(groups)

    print(f"\n{folder.name}")
    print("Unique groups:", len(groups))
    print("Images grouped:", sum(groups.values()))
    print("Unmatched:", len(unmatched))
    print("Group counts:", dict(sorted(groups.items())))

print("\n========== GROUP OVERLAP ==========")
for class_name, groups in all_groups.items():
    print(f"{class_name}: {len(groups)} groups")
