"""Bounded queues shared by capture and synchronization."""

from collections import deque
from enum import Enum, auto
from math import isfinite
from threading import Condition

from .types import QueuePolicy


class QueueClosed(RuntimeError):
    """The queue is closed and has no remaining items."""


class PushResult(Enum):
    PUSHED = auto()
    DROPPED_OLDEST = auto()
    DROPPED_NEWEST = auto()
    CLOSED = auto()

    @property
    def accepted(self) -> bool:
        return self in (self.PUSHED, self.DROPPED_OLDEST)


class FrameQueue[T]:
    """A bounded FIFO. A closed queue remains available for draining."""

    def __init__(self, capacity: int = 4, policy: QueuePolicy = QueuePolicy.DROP_OLDEST):
        if capacity < 1:
            raise ValueError("Queue capacity must be positive")
        self.capacity = capacity
        self.policy = QueuePolicy(policy)
        self._condition = Condition()
        self._items: deque[T] = deque()
        self._closed = False
        self._drops = 0

    def put(self, value: T) -> PushResult:
        discarded = None
        with self._condition:
            if self._closed:
                return PushResult.CLOSED
            result = PushResult.PUSHED
            if len(self._items) >= self.capacity:
                self._drops += 1
                if self.policy == QueuePolicy.DROP_NEWEST:
                    return PushResult.DROPPED_NEWEST
                discarded = self._items.popleft()
                result = PushResult.DROPPED_OLDEST
            self._items.append(value)
            self._condition.notify()
        del discarded
        return result

    def get(self, timeout: float | None = None, *, latest: bool = False) -> T:
        if timeout is not None and (not isfinite(timeout) or timeout < 0):
            raise ValueError("Queue timeout must be finite and nonnegative")
        discarded = None
        with self._condition:
            if not self._condition.wait_for(lambda: self._items or self._closed, timeout):
                raise TimeoutError("Timed out waiting for a frame")
            if not self._items:
                raise QueueClosed("The frame queue is closed")
            if latest:
                result = self._items.pop()
                discarded, self._items = self._items, deque()
                self._drops += len(discarded)
            else:
                result = self._items.popleft()
        del discarded
        return result

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def clear(self) -> int:
        with self._condition:
            items, self._items = self._items, deque()
        return len(items)

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def drops(self) -> int:
        with self._condition:
            return self._drops

    def __len__(self) -> int:
        with self._condition:
            return len(self._items)
