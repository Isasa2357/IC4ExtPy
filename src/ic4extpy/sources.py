"""Capture workers and deterministic, camera-free sources."""

from dataclasses import dataclass, field, replace
from threading import Event, Lock, Thread
from math import isfinite
from time import perf_counter_ns, sleep

from .camera import CameraCapture
from .frames import CudaUploader, FramePoolExhausted, ReadOnlyFrame
from .queues import FrameQueue, PushResult, QueueClosed
from .types import CameraConfig, DeviceSelector, FrameFormat, FrameTiming, OutputFormat, ReadMode, SyntheticConfig


@dataclass(frozen=True, slots=True)
class IndexedFrame:
    camera_id: int
    frame: ReadOnlyFrame


@dataclass(frozen=True, slots=True)
class CaptureThreadStats:
    frames: int = 0
    read_timeouts: int = 0
    read_errors: int = 0
    pool_drops: int = 0
    queue_drops: int = 0


class CameraCaptureThread:
    """Read from any camera or synthetic source into a shared ingress queue."""

    def __init__(self, camera_id: int, source, queue: FrameQueue[IndexedFrame],
                 *, mode: ReadMode = ReadMode.LATEST_FRAME):
        self.camera_id = camera_id
        self.source = source
        self.queue = queue
        self.mode = ReadMode(mode)
        self.last_error: Exception | None = None
        self._stop = Event()
        self._thread: Thread | None = None
        self._counts = [0] * 5

    def start(self):
        if self.running:
            raise RuntimeError("Capture worker is already running")
        self.last_error = None
        self._stop.clear()
        self._thread = Thread(target=self._run, name=f"IC4ExtPy camera {self.camera_id}", daemon=True)
        self._thread.start()
        return self

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def request_stop(self):
        self._stop.set()

    def join(self, timeout: float | None = None):
        if self._thread is not None:
            self._thread.join(timeout)

    def stop(self):
        self.request_stop()
        self.join()

    def stats(self):
        return CaptureThreadStats(*self._counts)

    def _run(self):
        while not self._stop.is_set():
            try:
                frame = self.source.read(self.mode, timeout=0.05)
            except TimeoutError:
                self._counts[1] += 1
                self._stop.wait(0.001)
                continue
            except FramePoolExhausted:
                self._counts[3] += 1
                continue
            except QueueClosed:
                return
            except Exception as error:
                self.last_error = error.with_traceback(None)
                self._counts[2] += 1
                return
            self._counts[0] += 1
            if self._stop.is_set():
                return
            pushed = self.queue.put(IndexedFrame(self.camera_id, frame))
            del frame
            if pushed == PushResult.CLOSED:
                return
            self._counts[4] += pushed != PushResult.PUSHED


class SyntheticFrameSource:
    """Generate paced RGBA8 images with deterministic device timestamps on CUDA."""

    def __init__(self, config: SyntheticConfig | None = None):
        self.config = config or SyntheticConfig()
        self._uploader = CudaUploader(self.config.device, self.config.pool, kernel="synthetic")
        self._stop = Event()
        self._lock = Lock()
        self._index = 0
        self._start_ns = None
        self._period_ns = max(1, round(1e9 / self.config.fps))
        self._format = FrameFormat(self.config.width, self.config.height, "Synthetic", OutputFormat.RGBA8, 0)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._stop.set()
        with self._lock:
            self._uploader.close()

    def frame_pool_stats(self):
        return self._uploader.pool.snapshot()

    def read(self, mode: ReadMode = ReadMode.NEXT_FRAME, timeout: float | None = 1.0):
        with self._lock:
            now = perf_counter_ns()
            if self._start_ns is None:
                self._start_ns = now
            if self._stop.is_set() or (self.config.frame_limit and self._index >= self.config.frame_limit):
                raise QueueClosed("Synthetic source ended")
            if ReadMode(mode) == ReadMode.LATEST_FRAME:
                latest = (now - self._start_ns) // self._period_ns
                if self.config.frame_limit:
                    latest = min(latest, self.config.frame_limit - 1)
                self._index = max(self._index, latest)

            due = self._start_ns + self._index * self._period_ns
            wait = max(0.0, (due - now) / 1e9)
            if timeout is not None and wait > timeout:
                if self._stop.wait(timeout):
                    raise QueueClosed("Synthetic source closed")
                raise TimeoutError("Synthetic frame is not due yet")
            if self._stop.wait(wait):
                raise QueueClosed("Synthetic source closed")
            cfg = self.config
            timing = FrameTiming(
                cfg.first_frame_number + self._index,
                cfg.device_timestamp_origin_ns + cfg.device_timestamp_offset_ns + self._index * self._period_ns,
                perf_counter_ns(),
            )
            self._index += 1
            return self._uploader.synthetic(timing, self._format, cfg.pattern, cfg.seed)


@dataclass(frozen=True, slots=True)
class CameraStartup:
    camera_id: int
    selector: DeviceSelector
    config: CameraConfig = field(default_factory=CameraConfig)
    ingress: FrameQueue[IndexedFrame] | None = None
    open_order: int = 0
    read_mode: ReadMode = ReadMode.LATEST_FRAME


@dataclass(slots=True)
class CameraGroup:
    cameras: dict[int, CameraCapture]
    workers: dict[int, CameraCaptureThread]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        errors = []
        for worker in self.workers.values():
            worker.request_stop()
        for worker in reversed(self.workers.values()):
            worker.join()
        for camera in reversed(self.cameras.values()):
            try:
                camera.close()
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("Failed to close camera group", errors)


def open_camera_group(requests, *, inter_camera_open_delay: float = 0.0) -> CameraGroup:
    if not isfinite(inter_camera_open_delay) or inter_camera_open_delay < 0:
        raise ValueError('The inter-camera open delay must be finite and nonnegative')
    ordered = sorted(requests, key=lambda request: request.open_order)
    if not ordered or len({request.camera_id for request in ordered}) != len(ordered):
        raise ValueError("A group requires at least one camera and unique camera IDs")
    if any(request.ingress is not None and request.ingress.closed for request in ordered):
        raise ValueError("Camera ingress queues must be open")
    group = CameraGroup({}, {})
    try:
        for index, request in enumerate(ordered):
            if index and inter_camera_open_delay:
                sleep(inter_camera_open_delay)
            camera = CameraCapture(request.selector, replace(request.config, deferred=True)).open()
            group.cameras[request.camera_id] = camera
            if request.ingress is not None:
                group.workers[request.camera_id] = CameraCaptureThread(
                    request.camera_id, camera, request.ingress, mode=request.read_mode,
                )
        for worker in group.workers.values():
            worker.start()
        for camera in group.cameras.values():
            camera.start_acquisition()
    except BaseException as error:
        try:
            group.close()
        except Exception as cleanup_error:
            error.add_note(str(cleanup_error))
        raise
    return group
