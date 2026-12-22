"""Confidence-weighted OCR observations in a track's sliding frame window."""
from __future__ import annotations

import math
import re
from collections import Counter, deque
from dataclasses import dataclass


def normalize_plate(text: str) -> str:
    """Compare OCR reads independently of spacing, punctuation and case."""
    return re.sub(r"[^A-Z0-9]", "", text.upper()) if text.strip().lower() not in {
        "unknown", "nan", "none",
    } else ""


@dataclass(frozen=True)
class PlateVote:
    plate: str
    confidence: float
    vote_count: int
    stability_score: float
    confirmed: bool


class PlateConsensus:
    def __init__(self, window: int = 7) -> None:
        if window < 1:
            raise ValueError("ALPR_VOTE_WINDOW must be positive")
        self.window = window
        self._reads: deque[tuple[int, str, float]] = deque()

    def observe(self, frame: int, text: str, confidence: float) -> PlateVote | None:
        while self._reads and self._reads[0][0] <= frame - self.window:
            self._reads.popleft()
        plate = normalize_plate(text)
        if plate and math.isfinite(confidence) and confidence > 0:
            self._reads.append((frame, plate, min(1.0, confidence)))
        if not self._reads:
            return None

        strings: Counter[str] = Counter()
        lengths: Counter[int] = Counter()
        for _, plate, weight in self._reads:
            strings[plate] += weight
            lengths[len(plate)] += weight

        length = lengths.most_common(1)[0][0]
        reads = [(plate, weight) for _, plate, weight in self._reads if len(plate) == length]
        positions = [Counter() for _ in range(length)]
        for plate, weight in reads:
            for column, char in zip(positions, plate):
                column[char] += weight
        character_winner = "".join(column.most_common(1)[0][0] for column in positions)
        total = sum(lengths.values())

        def score(plate: str) -> float:
            agreement = sum(column[char] for column, char in zip(positions, plate)) / (length * total)
            return 0.35 * strings[plate] / total + 0.65 * agreement

        candidates = {character_winner, *(plate for plate, _ in reads)}
        winner = max(sorted(candidates), key=score)
        stability = score(winner)
        column_support = min(sum(plate[i] == char for plate, _ in reads) for i, char in enumerate(winner))
        minimum = min(self.window, 3)
        confirmed = len(reads) >= minimum and column_support >= min(2, minimum) and stability >= 0.55
        confidence = sum(weight * sum(a == b for a, b in zip(plate, winner)) / length
                         for plate, weight in reads) / len(reads)
        return PlateVote(winner, confidence, column_support, stability, confirmed)
