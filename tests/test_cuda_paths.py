"""Functional checks for CUDA pixels, stream handoff and recovery, beyond Python line coverage."""

import weakref

import numpy as np
import pytest
import torch

import ic4extpy as ext
from ic4extpy import frames


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
TIMING = ext.FrameTiming(1, 100, 200)
CHUNK = ext.ChunkMetadata()


@pytest.mark.parametrize(("format", "pixels", "expected"), [
    (ext.PixelFormat.MONO8, [[[23], [123]]], [[[23, 23, 23, 255], [123, 123, 123, 255]]]),
    (ext.PixelFormat.BGR8, [[[8, 70, 20], [5, 0, 99]]], [[[20, 70, 8, 255], [99, 0, 5, 255]]]),
])
def test_rgba_channel_values_and_all_readback_options(format, pixels, expected):
    upload = frames.CudaUploader("cuda:0", ext.FramePoolConfig(), kernel="to_rgba")
    try:
        data = np.array(pixels, dtype=np.uint8)
        layout = ext.FrameFormat(2, 1, format, ext.OutputFormat.RGBA8, data.strides[0])
        frame = upload.upload(data, data, TIMING, layout, CHUNK)
        cpu = frame.readback()
        assert cpu.data.tolist() == expected and (cpu.width, cpu.height) == (2, 1)
        assert not cpu.data.flags.writeable
        assert frame.readback(ext.CpuFormat.RGB8).data.tolist() == [np.array(expected)[0, :, :3].tolist()]
    finally:
        upload.close()


def test_mono_readback_has_tight_rows_and_reuses_fixed_host_buffer():
    uploader = frames.CudaUploader("cuda", ext.FramePoolConfig(pinned_upload=True), kernel=None)
    layout = ext.FrameFormat(2, 2, ext.PixelFormat.MONO8, ext.OutputFormat.R8, 2)
    data = np.array([[[1], [2]], [[3], [4]]], dtype=np.uint8)
    try:
        first = uploader.upload(data, data, TIMING, layout, CHUNK)
        first.wait_ready()
        initial_host = uploader._pending[-1][2]
        assert initial_host.is_pinned()

        second = uploader.upload(data + 10, data, TIMING, layout, CHUNK)
        assert uploader._pending[-1][2] is initial_host
        for format in (ext.CpuFormat.RGB8, ext.CpuFormat.BGR8):
            cpu = second.readback(format)
            assert cpu.row_pitch == 6 and cpu.data[1, 1].tolist() == [14, 14, 14]
        assert first.readback().data.tolist() == [[1, 2], [3, 4]]
    finally:
        uploader.close()


@pytest.mark.parametrize("synthetic", [False, True])
def test_failed_cuda_work_returns_frame_lease_even_with_retained_error(monkeypatch, synthetic):
    uploader = frames.CudaUploader("cuda", ext.FramePoolConfig(max_frames=1), kernel=None)
    data = np.zeros((2, 2, 1), dtype=np.uint8)
    layout = ext.FrameFormat(2, 2, ext.PixelFormat.MONO8, ext.OutputFormat.RGBA8, 2)

    def fail(*args):
        raise RuntimeError("GPU launch failed")

    def submit():
        if synthetic:
            return uploader.synthetic(TIMING, layout, ext.SyntheticPattern.GRADIENT, 1)
        return uploader.upload(data, data, TIMING, layout, CHUNK)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(frames._kernels, "generate_synthetic" if synthetic else "convert_rgba", fail)
            with pytest.raises(RuntimeError, match="GPU launch failed") as failure:
                submit()
        assert failure.value.__traceback__ is not None
        assert uploader.pool.snapshot().in_use == 0
        assert submit().wait_ready(1)
    finally:
        uploader.close()


def test_upload_slots_wait_or_drop_without_releasing_unfinished_buffers():
    class Gate:
        def __init__(self, ready_at):
            self.polls = 0
            self.ready_at = ready_at

        def query(self):
            self.polls += 1
            return self.polls >= self.ready_at

    class BufferOwner:
        pass

    for wait, ready_at in ((0.0, 2), (0.1, 2)):
        uploader = frames.CudaUploader("cuda", ext.FramePoolConfig(upload_slots=1, wait_timeout=wait), kernel=None)
        try:
            owner = BufferOwner()
            reference = weakref.ref(owner)
            event = Gate(ready_at)
            uploader._pending.append((event, owner, None))
            del owner
            if wait == 0:
                with pytest.raises(ext.FramePoolExhausted, match="upload slots"):
                    uploader._wait_for_slot()
                assert reference() is not None
                uploader.collect_uploads()
            else:
                uploader._wait_for_slot()
            assert reference() is None
        finally:
            uploader.close()


def test_dlpack_copy_no_wait_and_device_guards():
    from types import SimpleNamespace

    with ext.SyntheticFrameSource(ext.SyntheticConfig(width=2, height=2)) as source:
        frame = source.read()
        frame.wait_ready()
        shared = torch.from_dlpack(frame.__dlpack__(stream=-1))
        copied = torch.from_dlpack(frame.__dlpack__(copy=True))
        assert shared.data_ptr() == frame.tensor.data_ptr()
        assert copied.data_ptr() != shared.data_ptr()
        assert torch.equal(shared, copied)
        with pytest.raises(BufferError, match="synchronized"):
            frame.__dlpack__(stream=-1, copy=True)
        with pytest.raises(BufferError, match="frame's CUDA device"):
            frame.__dlpack__(dl_device=(1, 0))
        with pytest.raises(ValueError, match="frame's CUDA device"):
            frame.to_tensor(SimpleNamespace(device=torch.device("cpu")))


def test_wait_ready_honors_timeout():
    class NeverReady:
        def query(self):
            return False

    layout = ext.FrameFormat(1, 1, ext.PixelFormat.MONO8, ext.OutputFormat.R8, 1)
    frame = ext.ReadOnlyFrame(torch.empty((1, 1), device="cuda"), NeverReady(), TIMING, layout)
    assert frame.wait_ready(timeout=0.001) is False


@pytest.mark.parametrize(("pattern", "corner"), [
    (ext.SyntheticPattern.GRADIENT, [255, 255, 1, 255]),
    (ext.SyntheticPattern.CHECKERBOARD, [20, 230, 13, 255]),
    (ext.SyntheticPattern.FRAME_COUNTER_BARS, [13, 255, 242, 255]),
])
def test_synthetic_pattern_pixels_and_end_of_stream(pattern, corner):
    config = ext.SyntheticConfig(width=17, height=3, pattern=pattern, frame_limit=1)
    with ext.SyntheticFrameSource(config) as source:
        assert source.read().tensor[-1, -1].tolist() == corner
        with pytest.raises(ext.QueueClosed):
            source.read()


def test_synthetic_wait_times_out_then_close_wakes_it():
    config = ext.SyntheticConfig(width=2, height=2, fps=0.1)
    with ext.SyntheticFrameSource(config) as source:
        assert source.read(ext.ReadMode.LATEST_FRAME).timing.frame_number == 1
        with pytest.raises(TimeoutError):
            source.read(ext.ReadMode.LATEST_FRAME, timeout=0)
        source.close()
        with pytest.raises(ext.QueueClosed):
            source.read()

def test_rejects_non_cuda_device():
    with pytest.raises(ValueError, match="CUDA device"):
        frames.CudaUploader("cpu", ext.FramePoolConfig(), kernel=None)


@pytest.mark.parametrize("copy", [False, True])
def test_cupy_interop_hands_off_to_its_stream(copy):
    import cupy

    with ext.SyntheticFrameSource(ext.SyntheticConfig(width=2, height=2)) as source:
        frame = source.read()
        with cupy.cuda.Stream(non_blocking=True):
            shared = cupy.from_dlpack(frame, copy=copy)
            assert (shared.data.ptr != frame.tensor.data_ptr()) == copy
            assert int(shared[0, 0, 3]) == 255


def test_synthetic_latest_does_not_skip_past_finite_end(monkeypatch):
    from ic4extpy import sources

    clock = [1_000_000_000]
    monkeypatch.setattr(sources, "perf_counter_ns", lambda: clock[0])
    with ext.SyntheticFrameSource(ext.SyntheticConfig(width=2, height=2, fps=10, frame_limit=3)) as source:
        assert source.read(ext.ReadMode.LATEST_FRAME).timing.frame_number == 1
        clock[0] += 1_000_000_000
        assert source.read(ext.ReadMode.LATEST_FRAME).timing.frame_number == 3
        with pytest.raises(ext.QueueClosed):
            source.read(ext.ReadMode.LATEST_FRAME)


@pytest.mark.parametrize("timeout", [None, 2])
def test_synthetic_close_wakes_consumer_waiting_on_future_frame(monkeypatch, timeout):
    from threading import Event, Thread

    waiting, errors = Event(), []
    with ext.SyntheticFrameSource(ext.SyntheticConfig(width=2, height=2, fps=0.1)) as source:
        source.read()
        original = source._stop.wait

        def wait(delay):
            waiting.set()
            return original(delay)

        def read():
            try:
                source.read(timeout=timeout)
            except Exception as error:
                errors.append(error)

        monkeypatch.setattr(source._stop, "wait", wait)
        thread = Thread(target=read, daemon=True)
        thread.start()
        try:
            assert waiting.wait(1)
        finally:
            source.close()
            thread.join(2)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], ext.QueueClosed)
