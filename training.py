from __future__ import annotations

import argparse

import cv2

from config import CAMERA_INDEX, DATASET_PATH, DISPLAY_WINDOW_NAME
from hand_tracker import HandTracker
from model import SignLanguageModel, append_sample, ensure_dataset_file


def collect_samples(label: str, max_samples: int) -> None:
    ensure_dataset_file()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at camera index {CAMERA_INDEX} for data collection."
        )

    tracker = HandTracker()
    if not tracker.is_available:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
        raise RuntimeError(
            "Hand tracker could not initialize. "
            f"MediaPipe error: {tracker.initialization_error}"
        )

    saved = 0

    try:
        while saved < max_samples:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Camera read failed during data collection.")

            frame = cv2.flip(frame, 1)
            detection = tracker.process(frame)

            status = f"Label: {label} | Saved: {saved}/{max_samples}"
            cv2.putText(
                detection.frame,
                status,
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                detection.frame,
                "Press C to capture, ESC to exit",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 200, 255),
                2,
            )

            if not detection.has_hand:
                cv2.putText(
                    detection.frame,
                    "No hand detected",
                    (10, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow(f"{DISPLAY_WINDOW_NAME} - Data Collection", detection.frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                break
            if key == ord("c") and detection.has_hand:
                append_sample(label, detection.landmarks)
                saved += 1
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} samples for label '{label}' to {DATASET_PATH}")


def train_model() -> None:
    train_model_from_dataset(DATASET_PATH)


def train_model_from_dataset(dataset_path) -> None:
    model = SignLanguageModel()
    metrics = model.train(dataset_path)

    print("Training complete")
    print(f"Dataset: {dataset_path}")
    print(f"Labels: {', '.join(metrics['labels'])}")
    print(f"Train samples: {metrics['train_samples']}")
    print(f"Test samples: {metrics['test_samples']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the landmark-based sign model.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser("collect", help="Collect webcam landmark samples.")
    collect_parser.add_argument("--label", required=True, help="Label to save, such as A or hello.")
    collect_parser.add_argument(
        "--samples",
        type=int,
        default=50,
        help="Number of samples to collect for the label.",
    )

    train_parser = subparsers.add_parser("train", help="Train the sklearn model from the CSV dataset.")
    train_parser.add_argument(
        "--dataset",
        default=str(DATASET_PATH),
        help="CSV dataset path to use for training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "collect":
        collect_samples(args.label, args.samples)
    elif args.command == "train":
        train_model_from_dataset(args.dataset)


if __name__ == "__main__":
    main()
