"""Match camera timestamps and deliver shared frame sets to independent outputs."""

from collections import deque
from dataclasses import dataclass, field, replace
from enum import StrEnum
from math import isfinite
from threading import Event, RLock, Thread
from time import perf_counter_ns
from types import MappingProxyType
from typing import Mapping

from .frames import ReadOnlyFrame
from .queues import FrameQueue, PushResult, QueueClosed
from .sources import IndexedFrame
from .types import TimestampSource


@dataclass(frozen=True, slots=True)
class SyncConfig:
    camera_ids: tuple[int, ...]
    timestamp_source: TimestampSource = TimestampSource.HOST_RECEIVED
    max_timestamp_diff_ns: int = 1_000_000
    max_buffered_per_camera: int = 8
    group_timeout: float = 0.05

    def __post_init__(self):
        ids = tuple(self.camera_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("A synchronization domain requires unique camera IDs")
        if min(self.max_timestamp_diff_ns, self.max_buffered_per_camera) < 1:
            raise ValueError("Invalid timestamp tolerance or buffer capacity")
        if not isfinite(self.group_timeout) or self.group_timeout <= 0:
            raise ValueError("The group timeout must be finite and positive")
        object.__setattr__(self, "camera_ids", ids)
        object.__setattr__(self, "timestamp_source", TimestampSource(self.timestamp_source))


@dataclass(frozen=True, slots=True)
class OutputConfig:
    required_cameras: tuple[int, ...]
    fps: float | None = None
    priority: int = 0
    enabled: bool = True

    def __post_init__(self):
        ids = tuple(self.required_cameras)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("An output requires a nonempty set of unique camera IDs")
        if self.fps is not None and (not isfinite(self.fps) or not 0 < self.fps <= 1e9):
            raise ValueError("Output FPS must be finite, positive, and no greater than 1e9")
        object.__setattr__(self, "required_cameras", ids)


@dataclass(frozen=True, slots=True)
class FrameSet:
    group_id: int
    timestamp_ns: int
    completed_ns: int
    frames: Mapping[int, ReadOnlyFrame]

    def __post_init__(self):
        object.__setattr__(self, "frames", MappingProxyType(dict(self.frames)))

    def __getitem__(self, camera_id):
        return self.frames[camera_id]

    def __len__(self):
        return len(self.frames)


class OutputState(StrEnum):
    ACTIVE = "active"
    SUPPLY_STOPPED = "supply_stopped"
    FAULTED = "faulted"


@dataclass(slots=True)
class OutputStats:
    considered: int = 0
    skipped_by_fps: int = 0
    emitted: int = 0
    queue_drops: int = 0
    disabled_skips: int = 0
    dispatch_errors: int = 0
    closed_queue_pushes: int = 0


@dataclass(slots=True)
class SyncStats:
    input_frames: int = 0
    completed_sets: int = 0
    ignored_frames: int = 0
    dropped_frames: int = 0
    incomplete_sets: int = 0
    output_sets: int = 0
    output_queue_drops: int = 0


@dataclass(frozen=True, slots=True)
class OutputInfo:
    id: int
    config: OutputConfig
    state: OutputState


@dataclass(slots=True)
class _Output:
    config: OutputConfig
    queue: FrameQueue[FrameSet]
    state: OutputState = OutputState.ACTIVE
    stats: OutputStats = field(default_factory=OutputStats)
    next_timestamp_ns: int | None = None
    error: Exception | None = None

    def due(self, timestamp):
        if self.config.fps is None:
            return True
        interval = round(1e9 / self.config.fps)
        if self.next_timestamp_ns is None:
            self.next_timestamp_ns = timestamp + interval
            return True
        if timestamp < self.next_timestamp_ns:
            return False
        elapsed = timestamp - self.next_timestamp_ns
        self.next_timestamp_ns += (elapsed // interval + 1) * interval
        return True


class FrameSyncThread:
    """One timestamp matcher and output dispatcher per synchronization domain."""

    def __init__(self, ingress: FrameQueue[IndexedFrame], config: SyncConfig):
        self.ingress = ingress
        self.config = config
        self._buffers = {camera: deque() for camera in config.camera_ids}
        self._lock = RLock()
        self._stats = SyncStats()
        self._outputs: dict[int, _Output] = {}
        self._ordered_outputs: tuple[_Output, ...] = ()
        self._next_output_id = self._next_group_id = 1
        self._stop = Event()
        self._thread: Thread | None = None
        self.last_error: Exception | None = None

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            raise RuntimeError("Frame synchronization is already running")
        self.last_error = None
        self._stop.clear()
        self._thread = Thread(target=self._run, name="IC4ExtPy synchronization", daemon=True)
        self._thread.start()
        return self

    def request_stop(self):
        self._stop.set()

    def join(self, timeout: float | None = None):
        if self._thread is not None:
            self._thread.join(timeout)

    def stop(self):
        self.request_stop()
        self.join()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()

    def _validate_output(self, config):
        if not set(config.required_cameras).issubset(self._buffers):
            raise ValueError("Required cameras must belong to the synchronization domain")

    def _reorder(self):
        self._ordered_outputs = tuple(sorted(self._outputs.values(), key=lambda entry: -entry.config.priority))

    def register_output(self, queue: FrameQueue[FrameSet], config: OutputConfig) -> int:
        self._validate_output(config)
        with self._lock:
            if queue.closed or any(entry.queue is queue for entry in self._outputs.values()):
                raise ValueError("An output queue must be open and uniquely registered")
            output_id = self._next_output_id
            self._next_output_id += 1
            self._outputs[output_id] = _Output(config, queue)
            self._reorder()
            return output_id

    def update_output(self, output_id: int, config: OutputConfig):
        self._validate_output(config)
        with self._lock:
            entry = self._outputs[output_id]
            if entry.state != OutputState.ACTIVE:
                raise RuntimeError("Output supply has already ended")
            if entry.config.fps != config.fps or entry.config.enabled != config.enabled:
                entry.next_timestamp_ns = None
            entry.config = config
            self._reorder()

    def stop_output_supply(self, output_id: int):
        with self._lock:
            entry = self._outputs[output_id]
            if entry.state == OutputState.ACTIVE:
                entry.state = OutputState.SUPPLY_STOPPED

    def close_output_channel(self, output_id: int):
        with self._lock:
            entry = self._outputs[output_id]
            if entry.state == OutputState.ACTIVE:
                raise RuntimeError("Stop supply before closing an active output")
            entry.queue.close()
            del self._outputs[output_id]
            self._reorder()

    def outputs(self):
        with self._lock:
            return tuple(OutputInfo(id, entry.config, entry.state) for id, entry in self._outputs.items())

    def output_stats(self, output_id):
        with self._lock:
            return replace(self._outputs[output_id].stats)

    def output_error(self, output_id):
        with self._lock:
            return self._outputs[output_id].error

    def stats(self):
        with self._lock:
            return replace(self._stats)

    def _timestamp(self, frame):
        timing = frame.timing
        if self.config.timestamp_source != TimestampSource.HOST_RECEIVED and timing.device_timestamp_ns:
            return timing.device_timestamp_ns
        return timing.host_received_ns

    def _run(self):
        timeout = min(self.config.group_timeout, 0.02)
        try:
            while not self._stop.is_set():
                try:
                    item = self.ingress.get(timeout)
                except TimeoutError:
                    with self._lock:
                        self._expire()
                    continue
                except QueueClosed:
                    return
                with self._lock:
                    if not self._stop.is_set():
                        self._accept(item)
                del item
        except Exception as error:
            self.last_error = error.with_traceback(None)
        finally:
            with self._lock:
                for queue in self._buffers.values():
                    queue.clear()

    def _drop(self, queue):
        queue.popleft()
        self._stats.dropped_frames += 1
        self._stats.incomplete_sets += 1

    def _expire(self):
        cutoff = perf_counter_ns() - self.config.group_timeout * 1e9
        for queue in self._buffers.values():
            while queue and 0 < queue[0][1].timing.host_received_ns < cutoff:
                self._drop(queue)

    def _accept(self, item):
        self._stats.input_frames += 1
        queue = self._buffers.get(item.camera_id)
        if queue is None:
            self._stats.ignored_frames += 1
            return
        queue.append((self._timestamp(item.frame), item.frame))
        if len(queue) > self.config.max_buffered_per_camera:
            self._drop(queue)
        self._expire()

        while all(self._buffers.values()):
            oldest_id = min(self._buffers, key=lambda camera: self._buffers[camera][0][0])
            newest = max(queue[0][0] for queue in self._buffers.values())
            oldest = self._buffers[oldest_id]
            if newest - oldest[0][0] > self.config.max_timestamp_diff_ns:
                self._drop(oldest)
                continue
            self._dispatch(newest or perf_counter_ns())

    def _dispatch(self, timestamp):
        frames = {camera: queue.popleft()[1] for camera, queue in self._buffers.items()}
        now = perf_counter_ns()
        group_id = self._next_group_id
        self._next_group_id += 1
        self._stats.completed_sets += 1
        for entry in self._ordered_outputs:
            if entry.state != OutputState.ACTIVE:
                continue
            entry.stats.considered += 1
            if not entry.config.enabled:
                entry.stats.disabled_skips += 1
                continue
            if not entry.due(timestamp):
                entry.stats.skipped_by_fps += 1
                continue
            try:
                selected = {camera: frames[camera] for camera in entry.config.required_cameras}
                result = entry.queue.put(FrameSet(group_id, timestamp, now, selected))
                if result == PushResult.CLOSED:
                    entry.stats.closed_queue_pushes += 1
                    raise QueueClosed("Output queue closed while supply was active")
                if result.accepted:
                    entry.stats.emitted += 1
                    self._stats.output_sets += 1
                if result != PushResult.PUSHED:
                    entry.stats.queue_drops += 1
                    self._stats.output_queue_drops += 1
            except Exception as error:
                entry.stats.dispatch_errors += 1
                entry.state = OutputState.FAULTED
                entry.error = error.with_traceback(None)
