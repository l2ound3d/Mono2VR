"""Overlap-clip blender matching Depth Pro 2's buffered video mode.

A clip is ``window`` frames. Consecutive clips share ``overlap`` frames.
The shared frames are mixed with the ramp from ``depth_pro_2.streaming.blend_ramp``:
the previous prediction is weighted ``linspace(1, 0, overlap + 2)[1:-1]`` and the new
prediction takes the rest. Blend inverse depth, not meters. Scene cuts call
``reset`` so a clip never crosses the cut.
"""

from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

Predict = Callable[[list], list]


def blend_ramp(length: int) -> np.ndarray:
    if length <= 0:
        return np.zeros((0,), dtype=np.float64)
    return np.linspace(1.0, 0.0, int(length) + 2)[1:-1]


class OverlapClipBlender:
    def __init__(self, window: int = 16, overlap: int = 4):
        if window < 2:
            raise ValueError("The clip window must be at least 2 frames.")
        if overlap < 0 or overlap >= window:
            raise ValueError("Overlap must be at least 0 and shorter than the window.")
        self.window = int(window)
        self.overlap = int(overlap)
        self._frames: deque = deque(maxlen=self.window)
        self._held: list = []
        self._new = 0

    def reset(self) -> None:
        self._frames.clear()
        self._held = []
        self._new = 0

    def push(self, frame, predict: Predict) -> list:
        self._frames.append(frame)
        self._new += 1
        if len(self._held) + self._new < self.window:
            return []
        return self._predict(len(self._frames), keep=self.overlap, predict=predict)

    def flush(self, predict: Predict) -> list:
        if self._new == 0:
            ready = list(self._held)
            self._held = []
            return ready
        length = len(self._frames) if self.overlap else self._new
        return self._predict(length, keep=0, predict=predict)

    def _predict(self, length: int, keep: int, predict: Predict) -> list:
        frames = list(self._frames)[-length:]
        predicted = list(predict(frames))
        if len(predicted) != len(frames):
            raise RuntimeError(
                f"The depth model returned {len(predicted)} frames for a clip of {len(frames)}."
            )
        start = length - len(self._held) - self._new
        if start < 0:
            start = 0
        fresh = list(predicted[start:])
        held_count = len(self._held)
        self._new = 0
        if held_count:
            if len(fresh) < held_count:
                raise RuntimeError("The new clip is shorter than the frames held for blending.")
            ramp = blend_ramp(held_count)
            blended = [
                float(weight) * self._held[index] + (1.0 - float(weight)) * fresh[index]
                for index, weight in enumerate(ramp)
            ]
            fresh = blended + fresh[held_count:]
        self._held = list(fresh)
        count = len(self._held) - keep
        if count < 0:
            raise RuntimeError("The clip finished fewer frames than it was asked to hold back.")
        ready, self._held = self._held[:count], self._held[count:]
        return ready
