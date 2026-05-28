from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import joblib
import mediapipe as mp
import numpy as np

from config import MODEL_PATH
from model import V2_FEATURE_COUNT, extract_features_v2
from stabilizer import PredictionStabilizer
from word_builder import WordBuilder

WINDOW_NAME = "Sign AI"
DEBUG_PRINT_INTERVAL = 10
NEW_MODEL_FEATURE_COUNT = V2_FEATURE_COUNT
NEW_MODEL_PATH = Path("artifacts/model_v2.pkl")

if not hasattr(mp, "solutions"):
    raise RuntimeError(
        "This project requires the MediaPipe 'solutions' API (mp.solutions.*), but the currently "
        "imported 'mediapipe' package does not expose it.\n\n"
        "Fix:\n"
        "1) Use the project venv: `./venv/bin/python engine.py`\n"
        "2) Or install a compatible version: `pip install mediapipe==0.10.9`\n\n"
        f"Imported mediapipe from: {getattr(mp, '__file__', 'unknown')}\n"
        f"mediapipe version: {getattr(mp, '__version__', 'unknown')}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="High-performance terminal sign detection engine")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument(
        "--model",
        default=str(MODEL_PATH),
        help="Path to the trained joblib model",
    )
    parser.add_argument("--udp-host", default="127.0.0.1", help="Unity UDP host")
    parser.add_argument("--udp-port", type=int, default=5052, help="Unity UDP port")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print model loading, preprocessing, and prediction debug logs",
    )
    return parser.parse_args()


def build_feature_sample(hand_landmarks, debug: bool = False) -> np.ndarray | None:
    if len(hand_landmarks.landmark) != 21:
        if debug:
            print(f"\n[DEBUG] Landmark count mismatch: expected 21, got {len(hand_landmarks.landmark)}")
        return None

    points_xyz = np.array(
        [[landmark.x, landmark.y, landmark.z] for landmark in hand_landmarks.landmark],
        dtype=np.float32,
    )
    points_xy = points_xyz[:, :2]
    new_features = np.asarray(
        extract_features_v2(points_xy.flatten().tolist()),
        dtype=np.float32,
    )

    if len(new_features) != NEW_MODEL_FEATURE_COUNT:
        if debug:
            print(
                f"\n[DEBUG] New feature length mismatch: expected {NEW_MODEL_FEATURE_COUNT}, got {len(new_features)}"
            )
        return None

    new_sample = np.asarray(new_features, dtype=np.float32).reshape(1, NEW_MODEL_FEATURE_COUNT)

    if debug:
        print(f"[DEBUG] New raw landmarks length: {len(points_xy.flatten())}")
        print(f"[DEBUG] New processed input shape: {new_sample.shape}")

    return new_sample


def overlay_text(frame, lines: list[str]) -> None:
    y = 30
    for line in lines:
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        y += 26


def get_model_metadata(model) -> tuple[object | None, int | None, list[str] | None]:
    classifier = model
    if hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier", model)

    expected_features = getattr(classifier, "n_features_in_", None)
    classes = getattr(model, "classes_", None)
    if classes is None:
        classes = getattr(classifier, "classes_", None)

    class_labels = [str(item) for item in classes] if classes is not None else None
    return classifier, expected_features, class_labels


def predict_label(model, sample: np.ndarray, debug: bool = False) -> tuple[str, float]:
    raw_output = model.predict(sample)
    raw_label = str(raw_output[0])
    confidence = 1.0

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(sample)[0]
        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])

        classes = getattr(model, "classes_", None)
        if classes is None and hasattr(model, "named_steps"):
            classifier = model.named_steps.get("classifier")
            classes = getattr(classifier, "classes_", None)

        if classes is not None:
            raw_label = str(classes[best_index])

        if debug:
            print(f"[DEBUG] Raw prediction output: {raw_output}")
            print(f"[DEBUG] Model output shape: {probabilities.shape}")
            print(f"[DEBUG] Predicted class index: {best_index}")
            print(f"[DEBUG] Predicted class: {raw_label}")
            print(f"[DEBUG] Predicted confidence: {confidence:.4f}")
    elif debug:
        print(f"[DEBUG] Raw prediction output: {raw_output}")
        print(f"[DEBUG] Predicted class: {raw_label}")
        print(f"[DEBUG] Predicted confidence: {confidence:.4f}")

    confidence = float(min(max(confidence, 0.0), 1.0))
    return raw_label, confidence


def print_status(fps: float, label: str, confidence: float) -> None:
    display_label = label or "-"
    line = f"\rFPS: {fps:5.1f} | Stable: {display_label:<8} | Confidence: {confidence:0.2f}"
    print(line, end="", flush=True)


def send_udp(sock: socket.socket, address: tuple[str, int], label: str, confidence: float) -> None:
    payload = json.dumps({"pred": label, "conf": round(confidence, 4)}).encode("utf-8")
    sock.sendto(payload, address)


def main() -> None:
    args = parse_args()
    new_model_path = NEW_MODEL_PATH

    if not new_model_path.exists():
        raise FileNotFoundError(f"New model not found: {new_model_path}")

    print(f"[INFO] Loading new model from: {new_model_path}")
    model_new = joblib.load(new_model_path)
    print("[INFO] New model loaded successfully.")
    new_classifier, new_expected_features, new_class_labels = get_model_metadata(model_new)
    if new_expected_features is None:
        new_expected_features = NEW_MODEL_FEATURE_COUNT
    if new_expected_features != NEW_MODEL_FEATURE_COUNT:
        raise ValueError(
            f"Expected new model to use {NEW_MODEL_FEATURE_COUNT} features, "
            f"but loaded model expects {new_expected_features}."
        )
    print("New model features:", new_expected_features)

    if args.debug:
        print(f"[DEBUG] New model type: {type(model_new).__name__}")
        print(
            f"[DEBUG] New classifier type: "
            f"{type(new_classifier).__name__ if new_classifier is not None else 'unknown'}"
        )
        print(f"[DEBUG] New expected feature count: {new_expected_features}")
        print(
            f"[DEBUG] New class labels ({len(new_class_labels) if new_class_labels is not None else 0}): "
            f"{new_class_labels}"
        )
        print("[DEBUG] Preprocessing note: runtime builds old x,y samples and new x,y+distance samples.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    stabilizer = PredictionStabilizer(
        confidence_threshold=0.75,
        vote_window=12,
        min_stable_frames=9,
        cooldown_seconds=1.0,
        transition_threshold=0.12,
        transition_grace_frames=4,
    )
    word_builder = WordBuilder(word_pause_seconds=5.0, space_delay_seconds=8.0)

    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_address = (args.udp_host, args.udp_port)

    fps = 0.0
    frames = 0
    fps_start = time.monotonic()
    debug_counter = 0
    feature_shapes_printed = False
    accepted_letter = ""
    last_label = ""
    last_confidence = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if args.debug:
                    print("\n[DEBUG] Camera returned an empty frame.")
                print_status(fps, last_label, last_confidence)
                continue

            frame = cv2.resize(frame, (640, 480))
            frame = cv2.flip(frame, 1)
            if args.debug:
                print(f"\n[DEBUG] Frame shape before preprocessing: {frame.shape}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            try:
                results = hands.process(rgb)
            except Exception as exc:
                print(f"MediaPipe error: {exc}")
                print_status(fps, last_label, last_confidence)
                continue

            raw_prediction: tuple[str, float] | None = None
            sample_features: np.ndarray | None = None
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
            else:
                hand_landmarks = None

            if hand_landmarks is not None:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                        color=(0, 200, 255),
                        thickness=1,
                        circle_radius=2,
                    ),
                    connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                        color=(0, 255, 100),
                        thickness=1,
                    ),
                )
                sample = build_feature_sample(hand_landmarks, debug=args.debug)

                if sample is not None:
                    if not feature_shapes_printed:
                        print("Feature shape new:", sample.shape)
                        feature_shapes_printed = True

                    if sample.shape[1] != new_expected_features:
                        print(
                            f"\n[ERROR] New model expects {new_expected_features} features, "
                            f"but preprocessing produced {sample.shape[1]}."
                        )
                        raise ValueError("Feature shape mismatch between new preprocessing and new model.")

                    raw_prediction = predict_label(model_new, sample, debug=args.debug)
                    sample_features = sample[0]
                elif args.debug:
                    print("[DEBUG] Feature extraction failed; skipping prediction for this frame.")
            else:
                if args.debug:
                    print("[DEBUG] No hand detected in current frame.")
                accepted_letter = ""

            has_hand = hand_landmarks is not None
            accepted_letter = stabilizer.update(
                raw_prediction,
                features=sample_features,
                has_hand=has_hand,
            )
            overlay = stabilizer.overlay

            if accepted_letter:
                send_udp(udp_socket, udp_address, accepted_letter, overlay.vote_confidence or overlay.confidence)

            word_state = word_builder.update(accepted_letter=accepted_letter, has_hand=has_hand)

            # Overlay/debug output throttled.
            if args.debug and raw_prediction is not None:
                debug_counter += 1
                if debug_counter % DEBUG_PRINT_INTERVAL == 0:
                    print(
                        f"[PRED] raw={overlay.predicted or '-'} conf={overlay.confidence:.2f} "
                        f"vote={overlay.vote_label or '-'} stable={overlay.stable_frames} "
                        f"accepted={overlay.accepted or '-'}"
                    )

            frames += 1
            now = time.monotonic()
            elapsed = now - fps_start
            if elapsed >= 1.0:
                fps = frames / elapsed
                frames = 0
                fps_start = now

            h, w, _ = frame.shape
            if hand_landmarks is not None:
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]

                x1, x2 = int(min(x_coords) * w), int(max(x_coords) * w)
                y1, y2 = int(min(y_coords) * h), int(max(y_coords) * h)

                margin = 40
                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(w, x2 + margin)
                y2 = min(h, y2 + margin)

                hand_crop = frame[y1:y2, x1:x2]
                if hand_crop.size > 0:
                    hand_crop = cv2.resize(hand_crop, (120, 120))
                    frame[10:130, w - 130:w - 10] = hand_crop
                    cv2.rectangle(frame, (w - 130, 10), (w - 10, 130), (255, 255, 255), 1)

            last_label = overlay.vote_label or overlay.predicted or "-"
            last_confidence = overlay.vote_confidence or overlay.confidence or 0.0

            overlay_text(
                frame,
                [
                    f"raw: {overlay.predicted or '-'}  conf: {overlay.confidence * 100:5.1f}%",
                    f"vote: {overlay.vote_label or '-'} stable: {overlay.stable_frames:2d}  "
                    f"cooldown: {overlay.cooldown_left:0.2f}s",
                    f"accepted: {overlay.accepted or '-'}  transition_ready: {overlay.transition_ready}",
                    f"word: {word_state.current_word}",
                    f"sentence: {word_state.sentence[-40:]}",
                ],
            )
            cv2.imshow(WINDOW_NAME, frame)
            print_status(fps, last_label, last_confidence)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("c"):
                stabilizer.reset()
                word_builder.reset()
                print("\n[RESET]")
            if key == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        print()
        hands.close()
        cap.release()
        udp_socket.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


if __name__ == "__main__":
    main()
