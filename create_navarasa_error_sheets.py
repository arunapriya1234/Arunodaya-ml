import csv
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "outputs" / "navarasa_cnn" / "prediction_report.csv"
OUTPUT = ROOT / "outputs" / "navarasa_cnn" / "misclassified_samples"

OUTPUT.mkdir(parents=True, exist_ok=True)

groups = defaultdict(list)

with open(REPORT, "r", encoding="utf-8-sig", newline="") as file:
    for row in csv.DictReader(file):
        if row["result"] == "Incorrect":
            pair = (
                row["actual_expression"],
                row["predicted_expression"],
            )
            groups[pair].append(row)

top_pairs = sorted(
    groups.items(),
    key=lambda item: len(item[1]),
    reverse=True
)[:5]

font = ImageFont.load_default()

for (actual, predicted), rows in top_pairs:
    samples = rows[:12]

    cell_w = 240
    cell_h = 220
    columns = 4
    rows_count = (len(samples) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * cell_w, rows_count * cell_h),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for index, item in enumerate(samples):
        image_path = Path(item["image_path"])

        try:
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((210, 165))

            x = (index % columns) * cell_w
            y = (index // columns) * cell_h

            image_x = x + (cell_w - image.width) // 2
            sheet.paste(image, (image_x, y + 5))

            text = (
                f"Actual: {actual}\n"
                f"Predicted: {predicted}\n"
                f"Confidence: {item['confidence_percent']}%"
            )

            draw.multiline_text(
                (x + 8, y + 174),
                text,
                fill="black",
                font=font,
                spacing=3,
            )

        except Exception as error:
            print("Could not load:", image_path, error)

    filename = f"{actual}_predicted_as_{predicted}.jpg"
    sheet.save(OUTPUT / filename, quality=95)

    print(f"Created: {filename} ({len(samples)} samples)")

print("\nContact sheets saved in:")
print(OUTPUT)
