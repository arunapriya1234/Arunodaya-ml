
import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
from adapters.hand_detector import HandDetector


def create_dataset_dirs(gesture_name, split):
    correct_dir = os.path.join("dataset", split, gesture_name, "correct")
    wrong_dir = os.path.join("dataset", split, gesture_name, "wrong")
    os.makedirs(correct_dir, exist_ok=True)
    os.makedirs(wrong_dir, exist_ok=True)
    return correct_dir, wrong_dir


def capture_gestures(gesture_name, split="train", camera_index=1):
    if split not in ("train", "val"):
        raise ValueError("Split must be train or val.")

    correct_dir, wrong_dir = create_dataset_dirs(gesture_name, split)

    detector = HandDetector(max_num_hands=2)
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        detector.close()
        raise RuntimeError(
            f"Cannot open camera {camera_index}. "
            "Try --camera 0, --camera 1, or --camera 2."
        )

    correct_count = len([
        f for f in os.listdir(correct_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    wrong_count = len([
        f for f in os.listdir(wrong_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    print(f"\nGesture: {gesture_name}")
    print(f"Split: {split}")
    print(f"Camera index: {camera_index}")
    print("C = save correct sample | W = save wrong sample | Q = quit")
    print("For Swastikam, make sure BOTH hands have green landmarks.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Could not read a camera frame.")
                break

            frame = cv2.flip(frame, 1)
            coords, display_frame = detector.find_landmarks(frame)

            hand_count = len(coords) if coords is not None else 0
            status = f"Hands detected: {hand_count}/2"

            cv2.putText(
                display_frame, f"{gesture_name} ({split})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2
            )
            cv2.putText(
                display_frame, status,
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0) if hand_count == 2 else (0, 0, 255), 2
            )
            cv2.putText(
                display_frame, f"C: {correct_count} | W: {wrong_count}",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 0), 2
            )

            cv2.imshow("Arunodaya Dataset Collector", display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("c"):
                if coords is None:
                    print("No hands detected. Sample not saved.")
                    continue

                if gesture_name.casefold() == "swastikam" and hand_count != 2:
                    print("Swastikam needs both hands detected. Sample not saved.")
                    continue

                correct_count += 1
                filename = os.path.join(
                    correct_dir, f"frame_{correct_count:04d}.jpg"
                )
                if cv2.imwrite(filename, frame):
                    print(f"Saved correct sample: {filename}")
                else:
                    correct_count -= 1
                    print("Could not save image.")

            elif key == ord("w"):
                if coords is None:
                    print("No hands detected. Wrong sample not saved.")
                    continue

                wrong_count += 1
                filename = os.path.join(
                    wrong_dir, f"frame_{wrong_count:04d}.jpg"
                )
                if cv2.imwrite(filename, frame):
                    print(f"Saved wrong sample: {filename}")
                else:
                    wrong_count -= 1
                    print("Could not save image.")

            elif key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

    print(f"\nFinished. Correct samples: {correct_count}")
    print(f"Wrong samples: {wrong_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gesture", default=None)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--camera", type=int, default=1)
    args = parser.parse_args()

    gesture = args.gesture or input("Enter gesture name: ").strip()
    if not gesture:
        raise ValueError("Gesture name cannot be empty.")

    capture_gestures(gesture, args.split, args.camera)
