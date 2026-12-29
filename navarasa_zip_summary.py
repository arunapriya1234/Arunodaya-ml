import zipfile
from collections import Counter
from pathlib import PurePosixPath

path = r"C:\Users\aruna\Downloads\NAVARASA.zip"

with zipfile.ZipFile(path) as z:
    entries = [n for n in z.namelist() if not n.endswith("/")]

    print("TOTAL FILES:", len(entries))

    print("\nFILE TYPES:")
    print(Counter(PurePosixPath(n).suffix.lower() for n in entries))

    print("\nNON-IMAGE FILES:")
    for n in entries:
        if PurePosixPath(n).suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }:
            print(n)

    print("\nTOP-LEVEL FOLDERS:")
    print(Counter(PurePosixPath(n).parts[1] for n in entries if len(PurePosixPath(n).parts) > 1))
