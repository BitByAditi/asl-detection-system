from __future__ import annotations

from dataclasses import dataclass
from time import monotonic


@dataclass
class WordState:
    current_word: str
    sentence: str
    last_accepted: str


class WordBuilder:
    """
    Builds words/sentences from accepted letters at human speed.

    Rules:
    - Append only when a stabilizer accepts a letter.
    - If no-hand lasts long enough, treat as a word boundary (space).
    - If there's a long pause since last accepted letter, also end the word.
    """

    def __init__(self, *, word_pause_seconds: float = 5.0, space_delay_seconds: float = 8.0) -> None:
        self.word_pause_seconds = float(word_pause_seconds)
        self.space_delay_seconds = float(space_delay_seconds)

        self.current_word = ""
        self.sentence = ""
        self.last_accepted = ""
        self._last_accepted_at = 0.0
        self._no_hand_since: float | None = None

    def reset(self) -> None:
        self.current_word = ""
        self.sentence = ""
        self.last_accepted = ""
        self._last_accepted_at = 0.0
        self._no_hand_since = None

    def update(self, *, accepted_letter: str, has_hand: bool) -> WordState:
        now = monotonic()

        if not has_hand:
            if self._no_hand_since is None:
                self._no_hand_since = now
            elif (now - self._no_hand_since) >= self.space_delay_seconds:
                self._flush_word(add_trailing_space=True)
                self._no_hand_since = None
            return WordState(self.current_word, self.sentence, self.last_accepted)

        self._no_hand_since = None

        if accepted_letter:
            self.current_word += accepted_letter
            self.last_accepted = accepted_letter
            self._last_accepted_at = now
        else:
            if self.current_word and self._last_accepted_at and (now - self._last_accepted_at) >= self.word_pause_seconds:
                self._flush_word(add_trailing_space=True)

        return WordState(self.current_word, self.sentence, self.last_accepted)

    def _flush_word(self, *, add_trailing_space: bool) -> None:
        if not self.current_word:
            return
        self.sentence += self.current_word
        if add_trailing_space:
            self.sentence += " "
        self.current_word = ""

