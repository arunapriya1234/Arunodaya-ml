import os
import sys

# Add project root to Python path so we can import adapters, services, core
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
from services.predictor import GesturePredictor
from adapters.hand_detector import HandDetector

def run_live_inference(model_dir: str = "outputs/models/landmark_mlp"):
    """
    Step 3: Real-Time OpenCV + MediaPipe Live Webcam Loop.
    """
    try:
        predictor = GesturePredictor(model_dir=model_dir, confidence_threshold=0.70)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return

    detector = HandDetector(static_image_mode=False, max_num_hands=2)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        detector.close()
        print("Error: Could not open webcam.")
        return

    print("--- Starting Real-Time Gesture Inference Loop ---")
    print("Press 'q' to exit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)
            coords, annotated_frame = detector.find_landmarks(frame)

            label, confidence, _top3 = predictor.predict(
                coords,
                image_shape=frame.shape[:2],
            )

            # UI Color feedback based on prediction state
            if label == "NO HAND DETECTED":
                color = (200, 200, 200)  # Gray
            elif label == "UNCERTAIN":
                color = (0, 255, 255)    # Yellow
            else:
                color = (0, 255, 0)      # Green

            # Overlay HUD text
            cv2.rectangle(annotated_frame, (10, 10), (420, 80), (0, 0, 0), -1)
            cv2.putText(annotated_frame, f"Mudra: {label}", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(annotated_frame, f"Confidence: {confidence*100:.1f}%", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow("Live Hand Gesture Recognition", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

if __name__ == "__main__":
    run_live_inference()
