from __future__ import annotations

import os
import time
from collections import Counter, deque
from pathlib import Path

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import joblib
import mediapipe as mp
import numpy as np

from config import LANDMARK_FEATURE_COUNT
from model import extract_features as shared_extract_features


MODEL_PATH = Path("artifacts/sign_language_model.pkl")
WINDOW_NAME = "Sign Language Typing"
HOLD_SECONDS = 2.5
SPACE_HOLD_SECONDS = 1.0
SPACE_COOLDOWN_SECONDS = 2.0
LETTER_COOLDOWN_SECONDS = 1.0
PREDICTION_BUFFER_SIZE = 10
CONFIDENCE_THRESHOLD = 0.5
STABLE_DOMINANCE_THRESHOLD = 0.7
CROP_SIZE = 224
BOX_PADDING = 30
MIN_HAND_BBOX_AREA = 12000
FINGERTIPS = [4, 8, 12, 16, 20]
ALLOWED_LABELS = {"A", "B", "C", "SPACE"}


def open_camera(indexes: tuple[int, ...] = (0, 1, 2), width: int = 640, height: int = 480):
    for index in indexes:
        print(f"[DEBUG] Trying camera index {index}...")
        capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        opened = capture.isOpened()
        print(f"[DEBUG] Camera {index} open status: {opened}")
        if not opened:
            capture.release()
            continue

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, _ = capture.read()
        print(f"[DEBUG] Camera {index} initial frame read status: {ok}")
        if ok:
            print(f"[INFO] Using camera index: {index}")
            return capture, index

        capture.release()

    raise RuntimeError("No working camera found on indexes 0, 1, or 2.")


def load_sign_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"[INFO] Loading model from: {model_path}")
    model = joblib.load(model_path)
    print("Model loaded:", type(model))

    classifier = model.named_steps.get("classifier", model) if hasattr(model, "named_steps") else model
    expected_features = int(getattr(classifier, "n_features_in_", LANDMARK_FEATURE_COUNT))
    if expected_features != LANDMARK_FEATURE_COUNT:
        raise ValueError(
            f"Loaded model expects {expected_features} features. "
            f"This runtime only supports the {LANDMARK_FEATURE_COUNT}-feature landmark model."
        )

    print("Test prediction:", model.predict([np.zeros(LANDMARK_FEATURE_COUNT, dtype=np.float32)]))
    return model


def compute_hand_bbox(hand_landmarks, frame_width: int, frame_height: int, padding: int = BOX_PADDING):
    xs = [int(lm.x * frame_width) for lm in hand_landmarks.landmark]
    ys = [int(lm.y * frame_height) for lm in hand_landmarks.landmark]

    x_min = max(0, min(xs) - padding)
    y_min = max(0, min(ys) - padding)
    x_max = min(frame_width, max(xs) + padding)
    y_max = min(frame_height, max(ys) + padding)
    return x_min, y_min, x_max, y_max


def crop_hand_region(frame: np.ndarray, hand_landmarks) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
    frame_height, frame_width = frame.shape[:2]
    x_min, y_min, x_max, y_max = compute_hand_bbox(hand_landmarks, frame_width, frame_height)
    if x_max <= x_min or y_max <= y_min:
        return None, None

    crop = frame[y_min:y_max, x_min:x_max]
    if crop.size == 0:
        return None, None

    return crop, (x_min, y_min, x_max, y_max)


def bbox_area(bbox: tuple[int, int, int, int] | None) -> int:
    if bbox is None:
        return 0
    x_min, y_min, x_max, y_max = bbox
    return max(0, x_max - x_min) * max(0, y_max - y_min)


def prepare_crop_for_display(crop: np.ndarray) -> np.ndarray:
    resized = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))
    normalized = resized.astype(np.float32) / 255.0
    return (normalized * 255.0).astype(np.uint8)


def extract_xy_features(hand_landmarks, handedness_label: str | None = None) -> list[float]:
    features: list[float] = []
    for lm in hand_landmarks.landmark:
        features.append(lm.x)
        features.append(lm.y)
    return features


def normalize_landmarks(landmarks: list[float], handedness_label: str | None = None) -> np.ndarray:
    normalized = shared_extract_features(landmarks, mirror=handedness_label == "Left")
    return np.asarray(normalized, dtype=np.float32).reshape(1, LANDMARK_FEATURE_COUNT)


def get_finger_states(hand_landmarks, handedness_label: str | None = None) -> list[int]:
    fingers: list[int] = []

    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    if handedness_label == "Left":
        fingers.append(1 if thumb_tip.x > thumb_ip.x else 0)
    else:
        fingers.append(1 if thumb_tip.x < thumb_ip.x else 0)

    for tip in FINGERTIPS[1:]:
        fingers.append(1 if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y else 0)

    return fingers


def count_fingers(hand_landmarks, handedness_label: str | None = None) -> int:
    return sum(get_finger_states(hand_landmarks, handedness_label))


def landmark_distance(hand_landmarks, index_a: int, index_b: int) -> float:
    point_a = hand_landmarks.landmark[index_a]
    point_b = hand_landmarks.landmark[index_b]
    return float(((point_a.x - point_b.x) ** 2 + (point_a.y - point_b.y) ** 2) ** 0.5)


def apply_gesture_rules(pred: str, finger_states: list[int], hand_landmarks) -> str:
    fingers = sum(finger_states)
    if fingers == 5:
        return "SPACE"
    if pred in ALLOWED_LABELS:
        return pred
    return "-"


def predict_sign(model, sample: np.ndarray) -> tuple[str, float, str, str, float]:
    probabilities = model.predict_proba(sample)[0]
    indices = probabilities.argsort()[::-1]

    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier")
        classes = getattr(classifier, "classes_", None)
    if classes is None:
        raise ValueError("Loaded model does not expose class labels.")

    top1 = str(classes[indices[0]])
    conf1 = float(probabilities[indices[0]])
    top2 = str(classes[indices[1]]) if len(indices) > 1 else top1
    conf2 = float(probabilities[indices[1]]) if len(indices) > 1 else conf1

    if conf1 < 0.12:
        pred = "-"
    elif abs(conf1 - conf2) < 0.05:
        pred = top2
    else:
        pred = top1

    print(f"Prediction: {pred} {conf1:.4f} | T1={top1}:{conf1:.4f} T2={top2}:{conf2:.4f}")
    return pred, conf1, top1, top2, conf2


def get_stable_prediction(buffer: deque[str]) -> str:
    valid = [item for item in buffer if item and item != "-"]
    if not valid:
        return "-"
    stable_label, count = Counter(valid).most_common(1)[0]
    if count / len(valid) >= STABLE_DOMINANCE_THRESHOLD:
        return stable_label
    return "-"


def append_label_to_sentence(sentence: str, label: str) -> str:
    if label == "SPACE":
        if not sentence.endswith(" "):
            return sentence + " "
        return sentence

    if len(label) == 1:
        return sentence + label

    return sentence


def confirm_letter(sentence: str, letter: str, last_confirmed: str | None) -> tuple[str, str | None, bool]:
    if not letter or letter == "-" or letter == last_confirmed:
        return sentence, last_confirmed, False

    updated_sentence = append_label_to_sentence(sentence, letter)
    return updated_sentence, letter, updated_sentence != sentence


def highlight_fingertips(frame: np.ndarray, hand_landmarks) -> None:
    height, width = frame.shape[:2]
    for tip in FINGERTIPS:
        x = int(hand_landmarks.landmark[tip].x * width)
        y = int(hand_landmarks.landmark[tip].y * height)
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def draw_overlay(
    frame: np.ndarray,
    letter: str,
    sentence: str,
    confidence: float,
    finger_count: int,
    hold_progress: float,
    required_hold: float,
) -> None:
    display_letter = "SPACE" if letter == "SPACE" else (letter or "-")

    cv2.putText(frame, f"Letter: {display_letter}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"Sentence: {sentence or '-'}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 255, 220), 2)
    cv2.putText(frame, f"Confidence: {confidence:.2f}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Fingers: {finger_count}", (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(
        frame,
        f"Hold: {hold_progress:.1f}/{required_hold:.1f}s",
        (10, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 200, 255),
        2,
    )


def main() -> None:
    model = load_sign_model(MODEL_PATH)
    capture, camera_index = open_camera()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    connection_spec = mp_drawing.DrawingSpec(color=(0, 200, 255), thickness=2)
    point_spec = mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1, circle_radius=2)

    try:
        detector = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        crop_refiner = mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except Exception as exc:
        raise RuntimeError(f"MediaPipe Hands initialization failed: {exc}") from exc

    prediction_buffer: deque[str] = deque(maxlen=PREDICTION_BUFFER_SIZE)
    sentence = ""
    stable_pred = "-"
    candidate_label = None
    last_prediction = None
    last_confirmed = None
    display_letter_state = "-"
    display_conf_state = 0.0
    hold_time = 0.0
    last_frame_time = time.monotonic()
    last_space_at = 0.0
    cooldown_until = 0.0
    fps = 0.0
    fps_counter = 0
    fps_start = time.monotonic()
    top1_label = "-"
    top1_conf = 0.0
    top2_label = "-"
    top2_conf = 0.0
    last_valid_pred = "-"

    print(f"[INFO] Sign typing started on camera index {camera_index}. Press Q to quit.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                continue

            frame = cv2.resize(frame, (640, 480))
            frame = cv2.flip(frame, 1)
            frame_display = frame.copy()

            fps_counter += 1
            now = time.monotonic()
            dt = now - last_frame_time
            last_frame_time = now
            elapsed = now - fps_start
            if elapsed >= 1.0:
                fps = fps_counter / elapsed
                fps_counter = 0
                fps_start = now

            current_label = "-"
            current_confidence = 0.0
            finger_count = 0
            hold_progress = 0.0
            required_hold = HOLD_SECONDS
            crop_preview = None

            try:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False
                results = detector.process(rgb_frame)
            except Exception as exc:
                print("MediaPipe error:", exc)
                cv2.imshow(WINDOW_NAME, frame_display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame_display,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=point_spec,
                        connection_drawing_spec=connection_spec,
                    )
                    highlight_fingertips(frame_display, hand_landmarks)

                primary_hand = results.multi_hand_landmarks[0]
                handedness_label = None
                if results.multi_handedness:
                    handedness_label = results.multi_handedness[0].classification[0].label

                primary_crop, primary_bbox = crop_hand_region(frame, primary_hand)
                secondary_crop = None
                if len(results.multi_hand_landmarks) > 1:
                    secondary_crop, _ = crop_hand_region(frame, results.multi_hand_landmarks[1])

                if primary_bbox is not None:
                    x_min, y_min, x_max, y_max = primary_bbox
                    cv2.rectangle(frame_display, (x_min, y_min), (x_max, y_max), (255, 200, 0), 2)

                if primary_crop is not None:
                    if bbox_area(primary_bbox) < MIN_HAND_BBOX_AREA:
                        prediction_buffer.clear()
                        stable_pred = "-"
                        candidate_label = None
                        last_prediction = None
                        display_letter_state = "-"
                        display_conf_state = 0.0
                        hold_time = 0.0
                        draw_overlay(
                            frame_display,
                            display_letter_state,
                            sentence,
                            display_conf_state,
                            finger_count,
                            hold_time,
                            required_hold,
                        )
                        cv2.putText(
                            frame_display,
                            f"FPS: {fps:.1f}",
                            (10, 225),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (220, 255, 220),
                            2,
                        )
                        cv2.imshow(WINDOW_NAME, frame_display)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                        continue

                    crop_preview = prepare_crop_for_display(primary_crop)

                    refine_crop = crop_preview
                    if secondary_crop is not None and secondary_crop.size > 0:
                        second_preview = prepare_crop_for_display(secondary_crop)
                        combined = np.hstack([crop_preview, second_preview])
                        refine_crop = cv2.resize(combined, (CROP_SIZE, CROP_SIZE))

                    try:
                        refine_rgb = cv2.cvtColor(refine_crop, cv2.COLOR_BGR2RGB)
                        refined = crop_refiner.process(refine_rgb)
                    except Exception as exc:
                        print("Crop refine error:", exc)
                        refined = None

                    refined_hand = None
                    if refined and refined.multi_hand_landmarks:
                        refined_hand = refined.multi_hand_landmarks[0]

                    if refined_hand is None:
                        features = extract_xy_features(primary_hand, handedness_label)
                        finger_source = primary_hand
                    else:
                        features = extract_xy_features(refined_hand, handedness_label)
                        finger_source = refined_hand

                    print("Feature length:", len(features))

                    if len(features) == LANDMARK_FEATURE_COUNT:
                        finger_states = get_finger_states(finger_source, handedness_label)
                        finger_count = sum(finger_states)

                        sample = normalize_landmarks(features, handedness_label)
                        predicted_label, predicted_confidence, top1_label, top2_label, top2_conf = predict_sign(model, sample)
                        top1_conf = predicted_confidence

                        current_confidence = predicted_confidence
                        if predicted_confidence >= CONFIDENCE_THRESHOLD:
                            current_label = predicted_label
                            last_valid_pred = predicted_label
                        else:
                            current_label = "-"

                        current_label = apply_gesture_rules(current_label, finger_states, finger_source)

                        if current_label and current_label != "-":
                            last_valid_pred = current_label

                    if current_label and current_label != "-" and current_confidence >= CONFIDENCE_THRESHOLD:
                        prediction_buffer.append(current_label)
                    stable_pred = get_stable_prediction(prediction_buffer)
                    display_letter_state = stable_pred
                    display_conf_state = current_confidence

                    required_hold = SPACE_HOLD_SECONDS if stable_pred == "SPACE" else HOLD_SECONDS

                    if now < cooldown_until:
                        candidate_label = None
                        hold_time = 0.0
                    elif stable_pred == "-" or stable_pred != last_prediction:
                        last_prediction = stable_pred if stable_pred != "-" else None
                        hold_time = 0.0
                    elif stable_pred != "-":
                        hold_time += dt
                        hold_progress = min(required_hold, hold_time)

                    candidate_label = stable_pred if stable_pred != "-" else None
                    if candidate_label and hold_time >= required_hold:
                        if candidate_label == "SPACE" and (now - last_space_at) < SPACE_COOLDOWN_SECONDS:
                            hold_time = 0.0
                        else:
                            sentence, last_confirmed, added = confirm_letter(
                                sentence,
                                candidate_label,
                                last_confirmed,
                            )
                            if added and candidate_label == "SPACE":
                                last_space_at = now
                            if added:
                                print("ADDING:", candidate_label)
                                cooldown_until = now + LETTER_COOLDOWN_SECONDS
                            hold_time = 0.0
                            prediction_buffer.clear()
                            last_prediction = None
                else:
                    prediction_buffer.clear()
                    stable_pred = "-"
                    candidate_label = None
                    last_prediction = None
                    display_letter_state = "-"
                    display_conf_state = 0.0
                    hold_time = 0.0
            else:
                prediction_buffer.clear()
                stable_pred = "-"
                candidate_label = None
                last_prediction = None
                display_letter_state = "-"
                display_conf_state = 0.0
                hold_time = 0.0

            if display_letter_state != "-":
                display_letter = display_letter_state
                display_conf = display_conf_state if display_conf_state > 0 else current_confidence
            else:
                display_letter = "-"
                display_conf = 0.0

            cv2.putText(
                frame_display,
                f"T1: {top1_label} ({top1_conf:.2f})",
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame_display,
                f"T2: {top2_label} ({top2_conf:.2f})",
                (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            draw_overlay(
                frame_display,
                display_letter,
                sentence,
                display_conf,
                finger_count,
                hold_progress,
                required_hold,
            )
            cv2.putText(
                frame_display,
                f"FPS: {fps:.1f}",
                (10, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (220, 255, 220),
                2,
            )

            if crop_preview is not None:
                preview = cv2.resize(crop_preview, (120, 120))
                frame_display[10:130, 500:620] = preview
                cv2.rectangle(frame_display, (500, 10), (620, 130), (255, 255, 255), 1)

            cv2.imshow(WINDOW_NAME, frame_display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\n[INFO] Keyboard interrupt received. Stopping inference.")
    finally:
        detector.close()
        crop_refiner.close()
        capture.release()
        cv2.destroyAllWindows()
        print("[INFO] Camera released and MediaPipe closed.")


if __name__ == "__main__":
    main()
