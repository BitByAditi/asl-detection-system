from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import mediapipe as mp

from config import (
    HANDS_MAX_NUM_HANDS,
    HANDS_MIN_DETECTION_CONFIDENCE,
    HANDS_MIN_TRACKING_CONFIDENCE,
)

if not hasattr(mp, "solutions"):
    raise RuntimeError(
        "HandTracker requires MediaPipe 'solutions' (mp.solutions.*), but the imported 'mediapipe' "
        "package does not provide it. Use the project venv (`./venv/bin/python ...`) or install "
        "`mediapipe==0.10.9`.\n"
        f"Imported mediapipe from: {getattr(mp, '__file__', 'unknown')} "
        f"(version {getattr(mp, '__version__', 'unknown')})"
    )


@dataclass
class HandDetection:
    frame: object
    landmarks: list[float]
    has_hand: bool


class HandTracker:
    def __init__(self) -> None:
        self._drawing = mp.solutions.drawing_utils
        self._hands_module = mp.solutions.hands
        self._hands = None
        self.is_available = False
        self.initialization_error = ""

        try:
            self._hands = self._hands_module.Hands(
                static_image_mode=False,
                max_num_hands=HANDS_MAX_NUM_HANDS,
                min_detection_confidence=HANDS_MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=HANDS_MIN_TRACKING_CONFIDENCE,
            )
            self.is_available = True
        except Exception as exc:
            self.initialization_error = str(exc)

    def process(self, frame) -> HandDetection:
        output_frame = frame.copy()

        if not self.is_available or self._hands is None:
            return HandDetection(frame=output_frame, landmarks=[], has_hand=False)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            return HandDetection(frame=output_frame, landmarks=[], has_hand=False)

        hand_landmarks = results.multi_hand_landmarks[0]
        self._drawing.draw_landmarks(
            output_frame,
            hand_landmarks,
            self._hands_module.HAND_CONNECTIONS,
        )

        flattened_landmarks: list[float] = []
        for landmark in hand_landmarks.landmark:
            flattened_landmarks.extend([landmark.x, landmark.y])

        return HandDetection(
            frame=output_frame,
            landmarks=flattened_landmarks,
            has_hand=True,
        )

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None
