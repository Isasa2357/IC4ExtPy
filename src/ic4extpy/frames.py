"""CUDA upload, pooled allocation, and frame ownership."""

from collections import deque
from dataclasses import dataclass
from threading import Condition
from time import perf_counter, sleep

import numpy as np
import torch

from . import _kernels
from .types import ChunkMetadata, CpuFormat, FrameFormat, FramePoolConfig, FramePoolStats, FrameTiming, OutputFormat, PixelFormat


class FramePoolExhausted(RuntimeError):
    """All frame leases or upload slots are busy."""


@dataclass(frozen=True, slots=True)
class CpuFrame:
    format: CpuFormat
    data: np.ndarray
    timing: FrameTiming
    chunk_metadata: ChunkMetadata

    @property
    def width(self):
        return self.data.shape[1]

    @property
    def height(self):
        return self.data.shape[0]

    @property
    def row_pitch(self):
        return self.data.strides[0]


class _Lease:
    def __init__(self, pool):
        self.pool = pool

    def release(self):
        pool, self.pool = self.pool, None
        if pool is not None:
            pool.release()

    __del__ = release


class _FramePool:
    """Limit live frame leases and use PyTorch's stream-aware CUDA caching allocator."""

    def __init__(self, config):
        self.config = config
        self.condition = Condition()
        self.active = self.high_water = self.drops = 0

    def acquire(self):
        with self.condition:
            if not self.condition.wait_for(lambda: self.active < self.config.max_frames, self.config.wait_timeout):
                self.drops += 1
                raise FramePoolExhausted("CUDA frame pool is full")
            self.active += 1
            self.high_water = max(self.high_water, self.active)
        return _Lease(self)

    def release(self):
        with self.condition:
            self.active -= 1
            self.condition.notify()

    def snapshot(self):
        with self.condition:
            return FramePoolStats(self.active, self.high_water, self.drops, self.config.max_frames)


@dataclass(frozen=True, slots=True, eq=False)
class ReadOnlyFrame:
    """Shared frame. Treat the exported tensor as immutable or clone before writing."""

    _pixels: torch.Tensor
    _ready: torch.cuda.Event
    timing: FrameTiming
    format: FrameFormat
    chunk_metadata: ChunkMetadata = ChunkMetadata()

    @property
    def ready(self) -> bool:
        return self._ready.query()

    def wait_ready(self, timeout: float | None = None) -> bool:
        if timeout is None:
            self._ready.synchronize()
            return True
        deadline = perf_counter() + max(0.0, timeout)
        while not self.ready:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                return False
            sleep(min(remaining, 0.0005))
        return True

    def to_tensor(self, stream: torch.cuda.Stream | None = None) -> torch.Tensor:
        """Queue a producer wait and register use on the caller's CUDA stream."""
        if stream is None:
            stream = torch.cuda.current_stream(self._pixels.device)
        if stream.device != self._pixels.device:
            raise ValueError("The consumer stream must be on the frame's CUDA device")
        stream.wait_event(self._ready)
        self._pixels.record_stream(stream)
        return self._pixels

    @property
    def tensor(self) -> torch.Tensor:
        return self.to_tensor()

    def __dlpack_device__(self):
        return self._pixels.__dlpack_device__()

    def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
        if dl_device is not None and dl_device != self.__dlpack_device__():
            raise BufferError("DLPack export is limited to the frame's CUDA device")
        if stream == -1:
            if copy:
                raise BufferError("A copy requires a synchronized DLPack stream")
            return torch.utils.dlpack.to_dlpack(self._pixels)
        device = self._pixels.device
        if stream in (None, 1):
            consumer = torch.cuda.default_stream(device)
        else:
            consumer = torch.cuda.current_stream(device)
            if consumer.cuda_stream != stream:
                return self._export_to_foreign_stream(stream, copy)
        with torch.cuda.stream(consumer):
            pixels = self.to_tensor(consumer)
            return torch.utils.dlpack.to_dlpack(pixels.clone() if copy else pixels)

    def _export_to_foreign_stream(self, stream, copy):
        device = self._pixels.device
        consumer = torch.cuda.ExternalStream(stream, device=device)
        pixels, ready = self._pixels, self._ready
        if copy:
            owned_stream = torch.cuda.default_stream(device)
            with torch.cuda.stream(owned_stream):
                pixels = self.to_tensor(owned_stream).clone()
                ready = owned_stream.record_event()
        # An external stream can be destroyed before the DLPack tensor's deleter
        # runs. The DLPack consumer owns completion of its work on that stream.
        consumer.wait_event(ready)
        return torch.utils.dlpack.to_dlpack(pixels)

    def readback(self, format: CpuFormat | None = None) -> CpuFrame:
        monochrome = self.format.output_format == OutputFormat.R8
        format = CpuFormat(format or (CpuFormat.GRAY8 if monochrome else CpuFormat.RGBA8))
        pixels = self.tensor.cpu().numpy()
        if monochrome and format != CpuFormat.GRAY8:
            count = 4 if format == CpuFormat.RGBA8 else 3
            expanded = np.empty((*pixels.shape, count), dtype=np.uint8)
            expanded[..., :3] = pixels[..., None]
            if count == 4:
                expanded[..., 3] = 255
            pixels = expanded
        elif not monochrome and format != CpuFormat.RGBA8:
            if format == CpuFormat.GRAY8:
                r, g, b = (pixels[..., channel].astype(np.uint16) for channel in range(3))
                pixels = ((77 * r + 150 * g + 29 * b + 128) >> 8).astype(np.uint8)
            else:
                channels = pixels[..., :3]
                pixels = np.ascontiguousarray(channels if format == CpuFormat.RGB8 else channels[..., ::-1])
        pixels.setflags(write=False)
        return CpuFrame(format, pixels, self.timing, self.chunk_metadata)


class CudaUploader:
    def __init__(self, device: str, config: FramePoolConfig, *, kernel: str | None):
        target = torch.device(device)
        if target.type != "cuda":
            raise ValueError("A CUDA device is required")
        self.device = torch.device("cuda", torch.cuda.current_device() if target.index is None else target.index)
        self.stream = torch.cuda.Stream(device=self.device)
        self.pool = _FramePool(config)
        self._allocator = torch.cuda.MemPool()
        self._pending = deque()
        self._available_pinned = []
        self._config = config
        if kernel:
            _kernels.warm_up(kernel, self.device)

    def collect_uploads(self):
        while self._pending and self._pending[0][0].query():
            _, _, pinned = self._pending.popleft()
            if pinned is not None:
                self._available_pinned.append(pinned)

    def _wait_for_slot(self):
        deadline = perf_counter() + self._config.wait_timeout
        self.collect_uploads()
        while len(self._pending) >= self._config.upload_slots:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise FramePoolExhausted("All asynchronous upload slots are occupied")
            sleep(min(0.0005, remaining))
            self.collect_uploads()

    def upload(self, array, owner, timing, format, chunk):
        self._wait_for_slot()
        lease = self.pool.acquire()
        try:
            with torch.cuda.stream(self.stream), torch.cuda.use_mem_pool(self._allocator, device=self.device):
                pinned = None
                if self._config.pinned_upload:
                    if self._available_pinned:
                        pinned = self._available_pinned.pop()
                    if pinned is None or pinned.shape != array.shape:
                        pinned = torch.empty(array.shape, dtype=torch.uint8, pin_memory=True)
                    np.copyto(pinned.numpy(), array)
                    source = pinned
                else:
                    source = torch.from_numpy(array)
                staged = torch.empty(array.shape, dtype=torch.uint8, device=self.device)
                staged.copy_(source, non_blocking=True)
                uploaded = self.stream.record_event()
                self._pending.append((uploaded, (owner, source) if pinned is None else None, pinned))
                if format.output_format == OutputFormat.R8:
                    pixels = staged.squeeze(-1)
                    ready = uploaded
                else:
                    pixels = torch.empty((*array.shape[:2], 4), dtype=torch.uint8, device=self.device)
                    _kernels.convert_rgba(staged, pixels, PixelFormat(format.input_format), self.stream)
                    ready = self.stream.record_event()
                pixels._ic4ext_lease = lease
                return ReadOnlyFrame(pixels, ready, timing, format, chunk)
        except BaseException:
            lease.release()
            self.stream.synchronize()
            self.collect_uploads()
            raise

    def synthetic(self, timing, format, pattern, seed):
        lease = self.pool.acquire()
        try:
            with torch.cuda.stream(self.stream), torch.cuda.use_mem_pool(self._allocator, device=self.device):
                pixels = torch.empty((format.height, format.width, 4), dtype=torch.uint8, device=self.device)
                _kernels.generate_synthetic(pixels, pattern, timing.frame_number, seed, self.stream)
                ready = self.stream.record_event()
                pixels._ic4ext_lease = lease
            return ReadOnlyFrame(pixels, ready, timing, format)
        except BaseException:
            lease.release()
            raise

    def close(self):
        self.stream.synchronize()
        self._pending.clear()
        self._available_pinned.clear()
