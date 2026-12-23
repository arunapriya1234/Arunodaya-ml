from dataclasses import dataclass
from math import acos, degrees, hypot, isfinite, sqrt


@dataclass(frozen=True)
class PoseFeedback:
    posture_ok: bool
    aramandi_ok: bool
    posture_message: str
    aramandi_message: str
    knee_angles: tuple[float, float] | None = None


def _visible(landmark) -> bool:
    return getattr(landmark, "visibility", 1.0) >= 0.5


def _angle(first, middle, last) -> float:
    first_vector = (first.x - middle.x, first.y - middle.y)
    last_vector = (last.x - middle.x, last.y - middle.y)
    denominator = hypot(*first_vector) * hypot(*last_vector)
    if denominator == 0:
        return 0.0
    cosine = sum(a * b for a, b in zip(first_vector, last_vector)) / denominator
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def analyze_pose(landmarks) -> PoseFeedback:
    """Estimate alignment and Aramandi from visible MediaPipe pose landmarks."""
    if landmarks is None:
        return PoseFeedback(False, False, "Step into full view", "Body not detected")

    required = (11, 12, 23, 24, 25, 26, 27, 28)
    if not all(_visible(landmarks[index]) for index in required):
        return PoseFeedback(False, False, "Show shoulders, hips and legs", "Show full body")

    left_shoulder, right_shoulder = landmarks[11], landmarks[12]
    left_hip, right_hip = landmarks[23], landmarks[24]
    left_knee, right_knee = landmarks[25], landmarks[26]
    left_ankle, right_ankle = landmarks[27], landmarks[28]

    shoulder_width = abs(left_shoulder.x - right_shoulder.x)
    knee_width = abs(left_knee.x - right_knee.x)
    shoulder_tilt = abs(left_shoulder.y - right_shoulder.y)
    hip_tilt = abs(left_hip.y - right_hip.y)
    torso_drift = abs(
        (left_shoulder.x + right_shoulder.x - left_hip.x - right_hip.x) / 2
    )
    posture_ok = (
        shoulder_width > 0
        and shoulder_tilt <= 0.12
        and hip_tilt <= 0.12
        and torso_drift <= 0.18
    )
    posture_message = "Alignment looks steady" if posture_ok else "Level shoulders; center your torso"

    left_angle = _angle(left_hip, left_knee, left_ankle)
    right_angle = _angle(right_hip, right_knee, right_ankle)
    stance_ratio = knee_width / shoulder_width if shoulder_width > 0 else 0.0
    knees_bent = 70 <= left_angle <= 140 and 70 <= right_angle <= 140
    balanced_bend = abs(left_angle - right_angle) <= 35
    wide_stance = stance_ratio >= 1.0
    aramandi_ok = knees_bent and balanced_bend and wide_stance

    if aramandi_ok:
        aramandi_message = "Aramandi held"
    elif not knees_bent:
        aramandi_message = "Bend both knees evenly"
    elif not wide_stance:
        aramandi_message = "Widen your stance"
    else:
        aramandi_message = "Balance both sides"

    return PoseFeedback(
        posture_ok,
        aramandi_ok,
        posture_message,
        aramandi_message,
        (left_angle, right_angle),
    )


def identify_navarasa(blendshapes) -> tuple[str, float]:
    """Return a cautious facial-action cue estimate, not a person's emotion."""
    if not blendshapes:
        return "No face detected", 0.0

    scores = {}
    for item in blendshapes:
        score = float(item.score)
        scores[item.category_name] = (
            max(0.0, min(1.0, score)) if isfinite(score) else 0.0
        )

    def bilateral_mean(*names: str) -> float:
        values = [scores[name] for name in names if name in scores]
        return sum(values) / len(values) if values else 0.0

    smile = bilateral_mean("mouthSmileLeft", "mouthSmileRight")
    frown = bilateral_mean("mouthFrownLeft", "mouthFrownRight")
    brow_down = bilateral_mean("browDownLeft", "browDownRight")
    brow_up = bilateral_mean("browInnerUp", "browOuterUpLeft", "browOuterUpRight")
    eyes_wide = bilateral_mean("eyeWideLeft", "eyeWideRight")
    eyes_squint = bilateral_mean("eyeSquintLeft", "eyeSquintRight")
    jaw_open = scores.get("jawOpen", 0.0)
    nose_sneer = bilateral_mean("noseSneerLeft", "noseSneerRight")
    mouth_press = bilateral_mean("mouthPressLeft", "mouthPressRight")
    upper_lip_up = bilateral_mean("mouthUpperUpLeft", "mouthUpperUpRight")
    intensity = max(
        smile,
        frown,
        brow_down,
        brow_up,
        eyes_wide,
        jaw_open,
        nose_sneer,
        mouth_press,
        upper_lip_up,
    )

    if intensity < 0.15:
        return "Neutral facial cues", 0.0

    candidates = {
        "Sringara": smile * (0.55 + 0.45 * eyes_squint) * (1.0 - 0.65 * jaw_open),
        "Hasya": smile * (0.45 + 0.55 * jaw_open),
        "Karuna": min(frown, brow_up),
        "Raudra": min(brow_down, mouth_press),
        "Veera": brow_down * eyes_squint * (1.0 - mouth_press),
        "Bhayanaka": sqrt(eyes_wide * jaw_open) * (1.0 - 0.25 * brow_up),
        "Bibhatsa": min(nose_sneer, upper_lip_up),
        "Adbhuta": sqrt(max(eyes_wide, jaw_open) * brow_up)
        * (1.0 - 0.25 * brow_down),
    }
    ranked = sorted(candidates.items(), key=lambda item: item[1], reverse=True)
    label, cue_strength = ranked[0]
    runner_up_strength = ranked[1][1]

    if cue_strength < 0.35 or cue_strength - runner_up_strength < 0.10:
        return "Uncertain facial cues", round(cue_strength, 4)
    return label, round(cue_strength, 4)


class AramandiTimer:
    def __init__(self):
        self.elapsed_seconds = 0.0

    def update(self, is_correct: bool, delta_seconds: float) -> float:
        if is_correct:
            self.elapsed_seconds += max(0.0, delta_seconds)
        return self.elapsed_seconds
