import os
import logging
import cv2
import argparse
import numpy as np
from services.predictor import GesturePredictor
from adapters.hand_detector import HandDetector

logger = logging.getLogger(__name__)


def _read_image(image_path: str):
    """Read image paths containing Unicode characters on Windows."""
    try:
        encoded = np.fromfile(image_path, dtype=np.uint8)
    except OSError as exc:
        logger.warning("Failed to read image %s: %s", image_path, exc)
        return None
    if encoded.size == 0:
        logger.warning("Failed to decode empty image file: %s", image_path)
        return None
    try:
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        logger.warning("Failed to decode image %s: %s", image_path, exc)
        return None
    if image is None:
        logger.warning("Failed to decode image: %s", image_path)
    return image


def test_mudras(val_dir: str = "archive (2)/images/val", samples_per_mudra: int = 1, show_window: bool = False):
    """
    Evaluates trained mudra predictor across classes from validation set
    and prints predictions and confidence.
    """
    try:
        predictor = GesturePredictor("outputs/models/mudra_mlp")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return

    detector = HandDetector(static_image_mode=True)

    print("=" * 70)
    print(" RUNNING ARUNODAYA MUDRA PREDICTOR TEST")
    print("=" * 70)

    if not os.path.exists(val_dir):
        detector.close()
        print(f"Validation directory not found: {val_dir}")
        return

    all_files = os.listdir(val_dir)
    sorted_classes = sorted(predictor.classes, key=lambda x: len(x), reverse=True)

    tested = 0
    correct = 0
    decode_failures = 0

    for c in predictor.classes:
        matched = [f for f in all_files if f.lower().startswith(c.lower())]
        if not matched:
            continue

        for f in matched[:samples_per_mudra]:
            img_path = os.path.join(val_dir, f)
            img = _read_image(img_path)
            if img is None:
                decode_failures += 1
                continue

            coords, annotated = detector.find_landmarks(img)
            pred, conf, top3 = predictor.predict(coords, image_shape=img.shape[:2])

            is_match = (pred.lower() == c.lower())
            tested += 1
            if is_match:
                correct += 1

            status = "[MATCH]" if is_match else "[DIFF ]"
            print(f"{status} True: {c:<16} | Pred: {pred:<16} | Conf: {conf*100:5.1f}%")

            if show_window:
                cv2.putText(annotated, f"Pred: {pred} ({conf*100:.1f}%)", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if is_match else (0, 0, 255), 2)
                cv2.imshow("Mudra Test Viewer", annotated)
                if cv2.waitKey(600) & 0xFF == ord('q'):
                    break

    detector.close()
    if show_window:
        cv2.destroyAllWindows()

    acc = (correct / tested * 100.0) if tested > 0 else 0.0
    print("=" * 70)
    print(f" Tested: {tested} images | Correct: {correct} | Accuracy: {acc:.1f}% | Decode failures: {decode_failures}")
    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1, help="Samples per mudra to test")
    parser.add_argument("--show", action="store_true", help="Display visual window for each image")
    args = parser.parse_args()
    test_mudras(samples_per_mudra=args.samples, show_window=args.show)
