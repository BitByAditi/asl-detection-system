from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from time import monotonic


@dataclass
class StablePrediction:
    label: str
    confidence: float
    ready: bool


class StablePredictor:
    def __init__(
        self,
        window_size: int = 8,
        min_match_count: int = 6,
        confidence_threshold: float = 0.6,
        cooldown_seconds: float = 1.0,
    ) -> None:
        self.window_size = window_size
        self.min_match_count = min_match_count
        self.confidence_threshold = confidence_threshold
        self.cooldown_seconds = cooldown_seconds
        self.history: deque[tuple[str, float]] = deque(maxlen=window_size)
        self.last_emitted_label = ""
        self.last_emitted_at = 0.0

    def reset(self) -> None:
        self.history.clear()
        self.last_emitted_label = ""
        self.last_emitted_at = 0.0

    def update(self, prediction: tuple[str, float] | None) -> StablePrediction:
        if prediction is None:
            self.history.clear()
            return StablePrediction(label="", confidence=0.0, ready=False)

        label, confidence = prediction
        if not label or confidence < self.confidence_threshold:
            self.history.append(("", 0.0))
            return StablePrediction(label="", confidence=confidence, ready=False)

        self.history.append((label, confidence))
        matches = [item_conf for item_label, item_conf in self.history if item_label == label]
        if len(matches) < self.min_match_count:
            return StablePrediction(label="", confidence=confidence, ready=False)

        stable_confidence = sum(matches) / len(matches)
        now = monotonic()
        if label != self.last_emitted_label or (now - self.last_emitted_at) >= self.cooldown_seconds:
            self.last_emitted_label = label
            self.last_emitted_at = now
            return StablePrediction(label=label, confidence=stable_confidence, ready=True)

        return StablePrediction(label=label, confidence=stable_confidence, ready=False)
