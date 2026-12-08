"""Thread shutdown, synchronization fan-out, and camera-group rollback."""

from collections import deque
from threading import Event, Thread
from time import perf_counter_ns
from types import SimpleNamespace

import pytest

import ic4extpy as ext
from ic4extpy import sources


def submit(queue, camera, number, *, host=None, device=0):
    frame = SimpleNamespace(timing=ext.FrameTiming(number, device, host or perf_counter_ns()))
    assert queue.put(ext.IndexedFrame(camera, frame)).accepted
    return frame


def test_sync_output_stop_waits_for_in_flight_dispatch():
    class GatedQueue(ext.FrameQueue):
        def put(self, frame):
            entered.set()
            if not finish_dispatch.wait(2):
                raise RuntimeError("The test never released the pending send")
            return super().put(frame)

    entered, finish_dispatch, stop_called, stopped = (Event() for _ in range(4))
    ingress, gated, observer = ext.FrameQueue(), GatedQueue(), ext.FrameQueue()
    with ext.FrameSyncThread(ingress, ext.SyncConfig((0,))) as sync:
        target = sync.register_output(gated, ext.OutputConfig((0,), priority=10))
        sync.register_output(observer, ext.OutputConfig((0,)))

        def stop():
            stop_called.set()
            sync.stop_output_supply(target)
            stopped.set()

        submit(ingress, 0, 1)
        assert entered.wait(1)
        thread = Thread(target=stop, daemon=True)
        thread.start()
        try:
            assert stop_called.wait(1)
            assert not stopped.wait(0.025)
        finally:
            finish_dispatch.set()
            thread.join(2)
        assert stopped.is_set()
        assert observer.get(1).group_id == 1
        submit(ingress, 0, 2)
        assert observer.get(1).group_id == 2
        assert sync.output_stats(target).emitted == 1
        sync.close_output_channel(target)
        assert gated.get(0).group_id == 1
        with pytest.raises(ext.QueueClosed):
            gated.get(0)


def test_sync_buffer_limits_unregistered_input_priority_and_output_overflow():
    class TrackingQueue(ext.FrameQueue):
        def put(self, frame):
            dispatch_order.append(self.policy)
            return super().put(frame)

    dispatch_order = []
    ingress, observed = ext.FrameQueue(10), ext.FrameQueue(2)
    fresh = TrackingQueue(1, ext.QueuePolicy.DROP_OLDEST)
    ordered = TrackingQueue(1, ext.QueuePolicy.DROP_NEWEST)
    sync = ext.FrameSyncThread(
        ingress, ext.SyncConfig((0, 1), ext.TimestampSource.AUTO, max_buffered_per_camera=1, group_timeout=0.5),
    )
    with sync:
        fresh_id = sync.register_output(fresh, ext.OutputConfig((0,), priority=5))
        ordered_id = sync.register_output(ordered, ext.OutputConfig((1,), priority=10))
        sync.register_output(observed, ext.OutputConfig((1, 0)))
        assert sync.outputs()[0].id == fresh_id
        with pytest.raises(ValueError, match="uniquely registered"):
            sync.register_output(fresh, ext.OutputConfig((0,)))
        with pytest.raises(ValueError, match="belong"):
            sync.register_output(ext.FrameQueue(), ext.OutputConfig((10,)))
        with pytest.raises(RuntimeError, match="Stop supply"):
            sync.close_output_channel(fresh_id)
        with pytest.raises(RuntimeError, match="already running"):
            sync.start()

        now = perf_counter_ns()
        submit(ingress, 8, 0)
        submit(ingress, 0, 1)
        left = submit(ingress, 0, 2, host=now)
        right = submit(ingress, 1, 2, host=now)
        group = observed.get(1)
        assert group.timestamp_ns == now
        assert len(group) == 2 and tuple(group.frames) == (1, 0)
        assert group[0] is left and group[1] is right

        submit(ingress, 0, 3, host=now + 100)
        submit(ingress, 1, 3, host=now + 100)
        assert observed.get(1).group_id == 2
        assert fresh.get(0)[0].timing.frame_number == 3
        assert ordered.get(0)[1].timing.frame_number == 2
        assert dispatch_order == [ext.QueuePolicy.DROP_NEWEST, ext.QueuePolicy.DROP_OLDEST] * 2
        assert sync.output_stats(fresh_id).queue_drops == 1
        assert sync.output_stats(ordered_id).queue_drops == 1
        assert sync.stats().output_queue_drops == 2
        assert sync.stats().ignored_frames == 1
        assert sync.stats().dropped_frames == 1
        sync.stop_output_supply(fresh_id)
        with pytest.raises(RuntimeError, match="already ended"):
            sync.update_output(fresh_id, ext.OutputConfig((0,)))
        ingress.close()
        sync.join(1)
        assert not sync.running


def test_fps_gate_resumes_after_large_gap():
    ingress, output, trace = ext.FrameQueue(8), ext.FrameQueue(8), ext.FrameQueue(8)
    with ext.FrameSyncThread(ingress, ext.SyncConfig((0,), ext.TimestampSource.DEVICE)) as sync:
        output_id = sync.register_output(output, ext.OutputConfig((0,), fps=10))
        sync.register_output(trace, ext.OutputConfig((0,)))
        for number, timestamp in enumerate((1, 100_000_001, 450_000_001, 499_999_999, 500_000_001)):
            submit(ingress, 0, number, device=timestamp)
        assert [trace.get(1).group_id for _ in range(5)] == [1, 2, 3, 4, 5]
        assert [output.get(0).group_id for _ in range(4)] == [1, 2, 3, 5]
        assert sync.output_stats(output_id).skipped_by_fps == 1


def test_worker_survives_timeout_and_exhaustion_and_reports_queue_drops():
    frames = deque([TimeoutError(), ext.FramePoolExhausted(), "first", "second", ext.QueueClosed()])

    def read(*args, **kwargs):
        item = frames.popleft()
        if isinstance(item, Exception):
            raise item
        return item

    queue = ext.FrameQueue(1)
    worker = ext.CameraCaptureThread(3, SimpleNamespace(read=read), queue).start()
    worker.join(1)
    assert not worker.running
    assert queue.get(0) == ext.IndexedFrame(3, "second")
    stats = worker.stats()
    assert (stats.frames, stats.read_timeouts, stats.pool_drops, stats.queue_drops) == (2, 1, 1, 1)
    assert stats.read_errors == 0 and worker.last_error is None


def test_worker_reports_fatal_read_failure():
    error = ValueError("invalid SDK buffer")

    def read(*args, **kwargs):
        raise error

    worker = ext.CameraCaptureThread(0, SimpleNamespace(read=read), ext.FrameQueue()).start()
    worker.join(1)
    assert worker.last_error is error
    assert worker.stats().read_errors == 1


def test_worker_exits_when_ingress_is_closed():
    queue = ext.FrameQueue()
    queue.close()
    worker = ext.CameraCaptureThread(0, SimpleNamespace(read=lambda *a, **kw: object()), queue).start()
    worker.join(1)
    assert not worker.running and worker.last_error is None


@pytest.mark.parametrize("failure", ["open", "start", "cleanup"])
def test_group_rolls_back_in_reverse_order_and_preserves_first_error(monkeypatch, failure):
    operations = []

    class Camera:
        def __init__(self, selector, config):
            self.index = selector.index
            assert config.deferred

        def open(self):
            operations.append(("open", self.index))
            if self.index == 1 and failure == "open":
                raise RuntimeError("open failed")
            return self

        def start_acquisition(self):
            operations.append(("start", self.index))
            if self.index == 1:
                raise RuntimeError("start failed")

        def close(self):
            operations.append(("close", self.index))
            if self.index == 1 and failure == "cleanup":
                raise RuntimeError("cleanup failed")

    monkeypatch.setattr(sources, "CameraCapture", Camera)
    monkeypatch.setattr(sources, "sleep", lambda delay: operations.append(("delay", delay)))
    requests = [ext.CameraStartup(i, ext.DeviceSelector(index=i), open_order=i) for i in (1, 0)]
    with pytest.raises(RuntimeError, match="open failed" if failure == "open" else "start failed") as error:
        ext.open_camera_group(requests, inter_camera_open_delay=0.1)
    assert operations[:3] == [("open", 0), ("delay", 0.1), ("open", 1)]
    if failure == "open":
        assert operations[3:] == [("close", 0)]
    else:
        assert operations[3:] == [("start", 0), ("start", 1), ("close", 1), ("close", 0)]
    if failure == "cleanup":
        assert any("Failed to close camera group" in note for note in error.value.__notes__)


def test_group_rejects_closed_ingress_before_accessing_hardware():
    queue = ext.FrameQueue()
    queue.close()
    with pytest.raises(ValueError, match="queues must be open"):
        ext.open_camera_group([ext.CameraStartup(0, ext.DeviceSelector(index=0), ingress=queue)])


@pytest.mark.parametrize(("factory", "options"), [
    (ext.FrameQueue, {"capacity": 0}),
    (ext.FramePoolConfig, {"max_frames": 0}),
    (ext.FramePoolConfig, {"wait_timeout": float("inf")}),
    (ext.CameraConfig, {"pending_buffers": 0}),
    (ext.CameraConfig, {"width": 0}),
    (ext.CameraConfig, {"offset_x": -1}),
    (ext.CameraConfig, {"fps": 0}),
    (ext.CameraConfig, {"output_format": ext.OutputFormat.R8, "pixel_format": ext.PixelFormat.BGR8}),
    (ext.SyncConfig, {"camera_ids": (0, 0)}),
    (ext.SyncConfig, {"camera_ids": (0,), "max_timestamp_diff_ns": 0}),
    (ext.SyncConfig, {"camera_ids": (0,), "group_timeout": 0}),
    (ext.OutputConfig, {"required_cameras": ()}),
    (ext.OutputConfig, {"required_cameras": (0,), "fps": float("nan")}),
    (ext.SyntheticConfig, {"fps": float("inf")}),
])
def test_invalid_configuration_reports_value_error(factory, options):
    with pytest.raises(ValueError):
        factory(**options)


def test_queue_rejects_negative_timeout():
    with pytest.raises(ValueError, match="timeout"):
        ext.FrameQueue().get(-1)

def test_faulted_output_does_not_keep_last_frame_alive():
    import weakref

    class Frame:
        timing = ext.FrameTiming(1, 0, perf_counter_ns())

    ingress, faulted, healthy = ext.FrameQueue(), ext.FrameQueue(), ext.FrameQueue()
    with ext.FrameSyncThread(ingress, ext.SyncConfig((0,))) as sync:
        output_id = sync.register_output(faulted, ext.OutputConfig((0,), priority=10))
        sync.register_output(healthy, ext.OutputConfig((0,)))
        faulted.close()
        frame = Frame()
        reference = weakref.ref(frame)
        ingress.put(ext.IndexedFrame(0, frame))
        del frame
        received = healthy.get(1)
        assert received[0] is reference()
        del received
        ingress.close()
        sync.join(1)
        sync.stop_output_supply(output_id)
        assert sync.outputs()[0].state == ext.OutputState.FAULTED
        assert isinstance(sync.output_error(output_id), ext.QueueClosed)
        assert reference() is None


def test_sync_records_fatal_input_error_and_releases_worker():
    ingress = ext.FrameQueue()
    with ext.FrameSyncThread(ingress, ext.SyncConfig((0,))) as sync:
        ingress.put(ext.IndexedFrame(0, object()))
        sync.join(1)
        assert not sync.running
        assert isinstance(sync.last_error, AttributeError)


def test_worker_cannot_be_started_twice_while_reading():
    reading, finish_read = Event(), Event()

    def read(*args, **kwargs):
        reading.set()
        if not finish_read.wait(2):
            raise RuntimeError("Test did not release the pending read")
        return object()

    queue = ext.FrameQueue()
    worker = ext.CameraCaptureThread(0, SimpleNamespace(read=read), queue).start()
    try:
        assert reading.wait(1)
        with pytest.raises(RuntimeError, match="already running"):
            worker.start()
    finally:
        worker.request_stop()
        finish_read.set()
        worker.join(1)
    assert not worker.running and not len(queue)

def test_group_rejects_invalid_open_delay():
    request = ext.CameraStartup(0, ext.DeviceSelector(index=0))
    with pytest.raises(ValueError, match="delay"):
        ext.open_camera_group([request], inter_camera_open_delay=-1)


def test_worker_and_sync_can_be_stopped_before_start():
    queue = ext.FrameQueue()
    worker = ext.CameraCaptureThread(0, object(), queue)
    sync = ext.FrameSyncThread(queue, ext.SyncConfig((0,)))
    worker.stop()
    sync.stop()
    assert not worker.running and not sync.running


def test_sync_does_not_publish_input_retrieved_after_stop_request():
    waiting, release = Event(), Event()

    class InputQueue(ext.FrameQueue):
        def get(self, timeout=None, *, latest=False):
            waiting.set()
            if not release.wait(2):
                raise RuntimeError("The test did not release the queue")
            return ext.IndexedFrame(0, SimpleNamespace(timing=ext.FrameTiming(0, 0, perf_counter_ns())))

    with ext.FrameSyncThread(InputQueue(), ext.SyncConfig((0,))) as sync:
        output = ext.FrameQueue()
        sync.register_output(output, ext.OutputConfig((0,)))
        try:
            assert waiting.wait(1)
            sync.request_stop()
        finally:
            release.set()
            sync.join(2)
        assert not sync.running
        assert not len(output)
        assert sync.stats().input_frames == 0


def test_changing_output_priority_preserves_existing_fps_gate():
    ingress, output, observer = ext.FrameQueue(), ext.FrameQueue(), ext.FrameQueue()
    with ext.FrameSyncThread(ingress, ext.SyncConfig((0,), ext.TimestampSource.DEVICE)) as sync:
        channel = sync.register_output(output, ext.OutputConfig((0,), fps=1))
        sync.register_output(observer, ext.OutputConfig((0,)))
        submit(ingress, 0, 1, device=1)
        assert output.get(1).group_id == 1
        observer.get(1)
        sync.update_output(channel, ext.OutputConfig((0,), fps=1, priority=20))
        submit(ingress, 0, 2, device=2)
        assert observer.get(1).group_id == 2
        assert sync.output_stats(channel).skipped_by_fps == 1
        assert not len(output)
