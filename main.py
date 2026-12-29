
import argparse
import time

import cv2

from adapters.hand_detector import HandDetector
from adapters.pose_face_detector import PoseFaceDetector
from services.dance_feedback import (
    AramandiTimer,
    analyze_pose,
    identify_navarasa,
)
from services.predictor import GesturePredictor
from services.smoothing import PredictionSmoother


def _arguments(mudra_only=False):
    parser = argparse.ArgumentParser(
        description=(
            "Hasta mudra detection"
            if mudra_only
            else "Bharatanatyam practice assistant"
        )
    )

    parser.add_argument(
        "--video",
        help="Analyze a recorded video file instead of using a webcam",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=1,
        help="Webcam index: 0 is usually the laptop camera; try 1 for DroidCam",
    )
    parser.add_argument(
        "--target-mudra",
        help="Mudra to practise, with correct/incorrect feedback",
    )
    parser.add_argument(
        "--model-dir",
        default="outputs/models/landmark_mlp",
        help="Directory containing the trained mudra model and metadata",
    )
    parser.add_argument(
        "--sa-frequency",
        type=float,
        default=240.0,
        help="Reference Sa frequency in Hz",
    )

    if not mudra_only:
        parser.add_argument(
            "--pitch",
            action="store_true",
            help="Enable microphone pitch guidance",
        )
        parser.add_argument(
            "--mudra-only",
            action="store_true",
            help="Show only hand landmarks and mudra detection",
        )

    args = parser.parse_args()

    if mudra_only:
        args.mudra_only = True
        args.pitch = False

    if args.mudra_only and args.pitch:
        parser.error("--mudra-only cannot be combined with --pitch")

    return args


def open_camera(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)

        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not open video source: "
            f"{args.video if args.video else 'camera index ' + str(args.camera)}. "
            "Try --camera 0, --camera 1, or --camera 2."
        )

    return cap


def main(mudra_only=False):
    args = _arguments(mudra_only=mudra_only)
    cap = open_camera(args)

    hand_detector = None
    pose_face_detector = None
    pitch_tracker = None

    try:
        try:
            predictor = GesturePredictor(
                model_dir=args.model_dir,
                confidence_threshold=0.50,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}")
            return

        target_mudra = None

        if args.target_mudra:
            target_mudra = next(
                (
                    name
                    for name in predictor.classes
                    if name.casefold() == args.target_mudra.casefold()
                ),
                None,
            )

            if target_mudra is None:
                choices = ", ".join(predictor.classes)
                raise ValueError(
                    f"Unknown target mudra {args.target_mudra!r}. "
                    f"Available classes: {choices}"
                )

        hand_detector = HandDetector(max_num_hands=2)

        if not args.mudra_only:
            pose_face_detector = PoseFaceDetector()

        if args.pitch and not args.mudra_only:
            from services.pitch_tracker import PitchTracker
            pitch_tracker = PitchTracker(
                sa_frequency=args.sa_frequency
            )

        source = args.video if args.video else f"camera {args.camera}"
        print(f"Starting Arunodaya using {source}.")
        print("Press 'q' to quit.")

        if not args.target_mudra:
            print("Use --target-mudra Swastikam for correctness feedback.")

        if args.mudra_only:
            print("Hasta mudra-only mode enabled.")

        smoother = PredictionSmoother(
            buffer_size=5,
            cooldown_seconds=0.2,
        )
        aramandi_timer = AramandiTimer()
        previous_frame_time = time.monotonic()

        fps = cap.get(cv2.CAP_PROP_FPS) if args.video else 0
        frame_delay_ms = max(1, round(1000 / fps)) if fps > 0 else 1

        while True:
            has_frame, frame = cap.read()

            if not has_frame:
                if args.video:
                    print("Finished analyzing the video.")
                else:
                    print("Could not read a frame from the camera.")
                break

            if not args.video:
                frame = cv2.flip(frame, 1)

            hand_coords, annotated_frame = hand_detector.find_landmarks(frame)

            raw_label, confidence, _ = predictor.predict(
                hand_coords,
                image_shape=frame.shape[:2],
            )
            stable_label = smoother.update(raw_label)

            pose_feedback = None
            rasa_label = None
            rasa_confidence = 0.0

            if not args.mudra_only:
                pose_landmarks, blendshapes, annotated_frame = (
                    pose_face_detector.analyze(annotated_frame)
                )

                pose_feedback = analyze_pose(pose_landmarks)

                now = time.monotonic()
                aramandi_seconds = aramandi_timer.update(
                    pose_feedback.aramandi_ok,
                    now - previous_frame_time,
                )
                previous_frame_time = now

                rasa_label, rasa_confidence = identify_navarasa(
                    blendshapes
                )

            if target_mudra:
                if stable_label in ("NO HAND DETECTED", "UNCERTAIN"):
                    mudra_color = (0, 215, 255)
                    mudra_status = stable_label
                elif stable_label == target_mudra:
                    mudra_color = (0, 220, 0)
                    mudra_status = "CORRECT"
                else:
                    mudra_color = (0, 0, 255)
                    mudra_status = "INCORRECT"
            else:
                mudra_color = (0, 215, 255)
                mudra_status = "target not set"

            hand_detector.draw_landmarks(
                annotated_frame,
                hand_coords,
                mudra_color,
            )

            lines = [
                (
                    f"Hasta Mudra: {stable_label} "
                    f"{confidence * 100:.0f}% {mudra_status}",
                    mudra_color,
                ),
            ]

            if not args.mudra_only:
                lines.extend([
                    (
                        f"Posture: "
                        f"{'OK' if pose_feedback.posture_ok else 'ADJUST'} - "
                        f"{pose_feedback.posture_message}",
                        (0, 220, 0)
                        if pose_feedback.posture_ok
                        else (0, 0, 255),
                    ),
                    (
                        f"Aramandi: "
                        f"{'HOLD' if pose_feedback.aramandi_ok else 'ADJUST'} - "
                        f"{pose_feedback.aramandi_message}",
                        (0, 220, 0)
                        if pose_feedback.aramandi_ok
                        else (0, 0, 255),
                    ),
                    (
                        f"Aramandi timer: {aramandi_seconds:05.1f}s",
                        (255, 255, 255),
                    ),
                    (
                        f"Expression (approx.): "
                        f"{rasa_label} {rasa_confidence * 100:.0f}%",
                        (255, 200, 0),
                    ),
                ])

            if pitch_tracker and not args.mudra_only:
                swara, cents, in_tune = pitch_tracker.feedback()

                if swara in (
                    "Sing a note",
                    "Microphone warning",
                    "Microphone inactive",
                ):
                    pitch_text = f"Pitch: {swara}"
                else:
                    pitch_text = f"Pitch: {swara} {cents:+.0f} cents"

                lines.append((
                    pitch_text,
                    (0, 220, 0) if in_tune else (0, 215, 255),
                ))

            panel_bottom = 16 + len(lines) * 28
            panel_right = min(1000, annotated_frame.shape[1] - 8)

            cv2.rectangle(
                annotated_frame,
                (8, 8),
                (max(9, panel_right), min(panel_bottom, annotated_frame.shape[0] - 1)),
                (20, 20, 20),
                -1,
            )

            for index, (text, color) in enumerate(lines):
                cv2.putText(
                    annotated_frame,
                    text,
                    (18, 32 + index * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    color,
                    2,
                )

            window_title = (
                "Arunodaya Hasta Mudra Detection"
                if args.mudra_only
                else "Arunodaya Bharatanatyam Practice Assistant"
            )

            cv2.imshow(window_title, annotated_frame)

            if cv2.waitKey(frame_delay_ms) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

        if hand_detector is not None:
            hand_detector.close()

        if pose_face_detector is not None:
            pose_face_detector.close()

        if pitch_tracker is not None:
            pitch_tracker.close()


if __name__ == "__main__":
    main()
