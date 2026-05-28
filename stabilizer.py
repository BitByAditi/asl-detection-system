from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from time import monotonic

import numpy as np


@dataclass(frozen=True)
class StabilizerOverlay:
    predicted: str
    confidence: float
    vote_label: str
    vote_confidence: float
    stable_frames: int
    accepted: str
    cooldown_left: float
    transition_ready: bool


class PredictionStabilizer:
    """
    Turns per-frame model outputs into "human-speed" accepted letters.

    Design goals:
    - High FPS: O(window) operations with small deques; no heavy numpy ops.
    - Robustness: confidence gating + voting + consecutive stability requirement.
    - Duplicate suppression: after accepting a letter, require a meaningful hand change
      (or hand disappearance) before accepting again.
    """

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.75,
        vote_window: int = 12,
        min_stable_frames: int = 9,
        cooldown_seconds: float = 1.0,
        transition_threshold: float = 0.12,
        transition_grace_frames: int = 4,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.vote_window = int(vote_window)
        self.min_stable_frames = int(min_stable_frames)
        self.cooldown_seconds = float(cooldown_seconds)
        self.transition_threshold = float(transition_threshold)
        self.transition_grace_frames = int(transition_grace_frames)

        self._history: deque[tuple[str, float]] = deque(maxlen=self.vote_window)
        self._last_vote_label = ""
        self._last_stable_frames = 0

        self._last_accepted = ""
        self._last_accepted_at = 0.0

        self._last_features: np.ndarray | None = None
        self._transition_ready = True
        self._transition_counter = 0

        self._last_overlay = StabilizerOverlay(
            predicted="",
            confidence=0.0,
            vote_label="",
            vote_confidence=0.0,
            stable_frames=0,
            accepted="",
            cooldown_left=0.0,
            transition_ready=True,
        )

    def reset(self) -> None:
        self._history.clear()
        self._last_vote_label = ""
        self._last_stable_frames = 0
        self._last_accepted = ""
        self._last_accepted_at = 0.0
        self._last_features = None
        self._transition_ready = True
        self._transition_counter = 0

    @property
    def overlay(self) -> StabilizerOverlay:
        return self._last_overlay

    def _update_transition(self, features: np.ndarray | None) -> None:
        if features is None:
            self._last_features = None
            self._transition_ready = True
            self._transition_counter = 0
            return

        if self._last_features is None:
            self._last_features = features
            return

        # Mean absolute delta is fast and stable for normalized features.
        delta = float(np.mean(np.abs(features - self._last_features)))
        self._last_features = features

        if delta >= self.transition_threshold:
            self._transition_ready = True
            self._transition_counter = 0
            return

        # If we're "locked" after an accept, count a few stable frames before
        # declaring no transition yet; this reduces jitter-induced unlocks.
        if not self._transition_ready:
            self._transition_counter += 1
            if self._transition_counter >= self.transition_grace_frames:
                self._transition_counter = self.transition_grace_frames

    def update(
        self,
        prediction: tuple[str, float] | None,
        *,
        features: np.ndarray | None = None,
        has_hand: bool = True,
    ) -> str:
        """
        Returns accepted letter ("" if none) for this frame.
        """
        now = monotonic()
        accepted = ""

        if not has_hand:
            self._history.clear()
            self._update_transition(None)
            self._last_vote_label = ""
            self._last_stable_frames = 0
            self._transition_ready = True
            self._transition_counter = 0
            self._last_overlay = StabilizerOverlay(
                predicted="",
                confidence=0.0,
                vote_label="",
                vote_confidence=0.0,
                stable_frames=0,
                accepted="",
                cooldown_left=0.0,
                transition_ready=True,
            )
            return ""

        self._update_transition(features)

        predicted = ""
        confidence = 0.0
        if prediction is not None:
            predicted, confidence = prediction

        if prediction is None or not predicted or confidence < self.confidence_threshold:
            # Don't pollute history with low-confidence guesses.
            self._history.append(("", 0.0))
        else:
            self._history.append((predicted, float(confidence)))

        # Voting over the recent window. This is our smoothing buffer.
        labels = [label for label, _ in self._history if label]
        vote_label = ""
        vote_confidence = 0.0
        if labels:
            vote_label = Counter(labels).most_common(1)[0][0]
            vote_confidence_vals = [conf for label, conf in self._history if label == vote_label]
            vote_confidence = float(sum(vote_confidence_vals) / len(vote_confidence_vals)) if vote_confidence_vals else 0.0

        if vote_label and vote_label == self._last_vote_label:
            self._last_stable_frames += 1
        else:
            self._last_vote_label = vote_label
            self._last_stable_frames = 1 if vote_label else 0

        cooldown_left = max(0.0, self.cooldown_seconds - (now - self._last_accepted_at))

        if vote_label and self._last_stable_frames >= self.min_stable_frames:
            if cooldown_left <= 0.0:
                # Duplicate suppression: once a letter is accepted, require a meaningful
                # hand transition (or hand loss) before accepting the same letter again.
                if vote_label != self._last_accepted:
                    accepted = vote_label
                else:
                    if self._transition_ready:
                        accepted = vote_label

        if accepted:
            self._last_accepted = accepted
            self._last_accepted_at = now
            self._transition_ready = False
            self._transition_counter = 0

        self._last_overlay = StabilizerOverlay(
            predicted=predicted,
            confidence=float(confidence),
            vote_label=vote_label,
            vote_confidence=vote_confidence,
            stable_frames=self._last_stable_frames,
            accepted=accepted,
            cooldown_left=cooldown_left,
            transition_ready=self._transition_ready,
        )

        return accepted

