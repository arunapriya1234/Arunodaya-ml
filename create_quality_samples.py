import csv
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "outputs/navarasa_cnn/image_quality_audit.csv"
OUT = ROOT / "outputs/navarasa_cnn/quality_samples"
OUT.mkdir(parents=True, exist_ok=True)

with open(REPORT, encoding="utf-8-sig") as f:
    data = list(csv.DictReader(f))

groups = [
    ("Bheebhatsya", "Low resolution"),
    ("Shringaara", "Potentially blurry"),
]

for class_name, status in groups:
    selected = [
        r for r in data
        if r["class"] == class_name and r["status"] == status
    ][:16]

    sheet = Image.new("RGB", (800, 800), "white")
    draw = ImageDraw.Draw(sheet)

    for i, row in enumerate(selected):
        try:
            img = Image.open(row["path"]).convert("RGB")
            img.thumbnail((180, 160))
            x = (i % 4) * 200
            y = (i // 4) * 200
            sheet.paste(img, (x + 10, y + 5))
            draw.text((x + 10, y + 168),
                      f"{class_name}: {status}", fill="black")
        except Exception as e:
            print("Image error:", row["path"], e)

    filename = f"{class_name}_{status.replace(' ', '_')}.jpg"
    sheet.save(OUT / filename, quality=95)
    print("Created:", filename)

print("Saved in:", OUT)
