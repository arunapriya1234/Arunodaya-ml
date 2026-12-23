import argparse

import cv2

from adapters.pose_face_detector import PoseFaceDetector
from services.dance_feedback import analyze_pose, identify_navarasa


def _video_argument(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--video",
        help="Analyze a recorded video file instead of using the webcam",
    )
    return parser.parse_args().video


def _open_capture(video_path):
    if video_path:
        capture = cv2.VideoCapture(video_path)
    else:
        capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        source = video_path or "webcam"
        capture.release()
        raise RuntimeError(f"Could not open video source: {source}")
    return capture


def _draw_status(frame, lines):
    line_height = 30
    panel_width = min(820, frame.shape[1] - 16)
    panel_height = 16 + line_height * len(lines)
    cv2.rectangle(frame, (8, 8), (panel_width, panel_height), (20, 20, 20), -1)
    for index, (text, color) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (16, 31 + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
        )


def run_navarasa_demo():
    video_path = _video_argument("Run Navarasa facial-expression recognition")
    capture = _open_capture(video_path)
    detector = None
    try:
        detector = PoseFaceDetector(enable_pose=False, enable_face=True)
        print("Navarasa demo started. Press 'q' in the video window to quit.")
        while True:
            has_frame, frame = capture.read()
            if not has_frame:
                if video_path:
                    print("Finished analyzing the video.")
                break
            if not video_path:
                frame = cv2.flip(frame, 1)

            _, blendshapes, annotated = detector.analyze(frame)
            rasa, confidence = identify_navarasa(blendshapes)
            status_color = (0, 215, 255) if rasa == "No face detected" else (255, 200, 0)
            _draw_status(
                annotated,
                [
                    ("NAVARASA · APPROXIMATE BLENDSHAPE ESTIMATE", (230, 230, 230)),
                    (f"Expression: {rasa}  {confidence * 100:.0f}%", status_color),
                ],
            )
            cv2.imshow("Arunodaya Navarasa Recognition", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if detector is not None:
            detector.close()


def run_body_posture_demo():
    video_path = _video_argument("Run body posture and Aramandi feedback")
    capture = _open_capture(video_path)
    detector = None
    try:
        detector = PoseFaceDetector(enable_pose=True, enable_face=False)
        print("Body posture demo started. Press 'q' in the video window to quit.")
        while True:
            has_frame, frame = capture.read()
            if not has_frame:
                if video_path:
                    print("Finished analyzing the video.")
                break
            if not video_path:
                frame = cv2.flip(frame, 1)

            pose_landmarks, _, annotated = detector.analyze(frame)
            feedback = analyze_pose(pose_landmarks)
            posture_color = (0, 220, 0) if feedback.posture_ok else (0, 0, 255)
            stance_color = (0, 220, 0) if feedback.aramandi_ok else (0, 0, 255)
            _draw_status(
                annotated,
                [
                    (f"BODY ALIGNMENT: {feedback.posture_message}", posture_color),
                    (f"ARAMANDI: {feedback.aramandi_message}", stance_color),
                ],
            )
            cv2.imshow("Arunodaya Body Posture Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if detector is not None:
            detector.close()
