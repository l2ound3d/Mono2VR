"""Progress object with the two methods iw3's video loop calls."""

from __future__ import annotations

from typing import Callable


class CallbackProgress:
    def __init__(self, callback: Callable[[int, int | None, str], None] | None, desc: str, total: int | None):
        self._callback = callback
        self._desc = desc
        self._total = total
        self._done = 0

    def update(self, n: int = 1) -> None:
        self._done += int(n)
        if self._callback is not None:
            self._callback(self._done, self._total, self._desc)

    def close(self) -> None:
        return None


def make_tqdm(callback: Callable[[int, int | None, str], None] | None):
    def tqdm_fn(*args, **kwargs):
        total = kwargs.get("total")
        desc = kwargs.get("desc") or "Converting"
        return CallbackProgress(callback, str(desc), total)

    return tqdm_fn
