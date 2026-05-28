from __future__ import annotations

import os

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import mediapipe as mp


def main() -> None:
    capture = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not capture.isOpened():
        raise RuntimeError("Unable to open camera index 0.")

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    drawing = mp.solutions.drawing_utils

    try:
        while True:
            ret, frame = capture.read()
            if not ret or frame is None:
                print("FRAME_FAIL")
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            try:
                results = hands.process(rgb)
            except Exception as exc:
                print(f"MEDIAPIPE_FAIL: {exc}")
                continue

            if results.multi_hand_landmarks:
                print("HAND")
                for hand_landmarks in results.multi_hand_landmarks:
                    drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp.solutions.hands.HAND_CONNECTIONS,
                    )
            else:
                print("NO HAND")

            cv2.imshow("MediaPipe Test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        hands.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
