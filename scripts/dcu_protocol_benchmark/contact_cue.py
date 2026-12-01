"""One-shot jaw-deflection cue using only finger positions and executed commands."""
from collections import deque
from statistics import median


class ContactCue:
    def __init__(self):
        self.history = deque(maxlen=7)
        self.positive_streak = 0
        self.done = False
        self.detected_at = None
        self.activated_at = None

    def observe(self, fingers, command, step):
        self.positive_streak = self.positive_streak + 1 if command > 0 else 0
        if self.positive_streak >= 3:
            self.done = True
        if self.done or self.detected_at is not None:
            return
        self.history.append((tuple(1000 * float(i) for i in fingers), float(command)))
        if len(self.history) < 7 or any(command >= -.08 for _, command in self.history):
            return
        plateau = list(self.history)[:4]
        gaps = [abs(fingers[0] - fingers[1]) for fingers, _ in plateau]
        if min(gaps) < 77 or max(gaps) - min(gaps) >= .55:
            return
        current = self.history[-1][0]
        deviation = max(abs(current[i] - median(row[0][i] for row in plateau)) for i in (0, 1))
        if deviation >= .22:
            self.detected_at = step

    def activate(self, boundary):
        if self.done or self.activated_at is not None or self.detected_at is None:
            return False
        if not 0 <= boundary - self.detected_at < 10:
            return False
        self.activated_at = boundary
        self.done = True
        return True
