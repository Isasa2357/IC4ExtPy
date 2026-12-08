import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns, sleep
from types import SimpleNamespace

import imagingcontrol4 as ic4
import numpy as np
import torch

import ic4extpy as ext
from ic4extpy.camera import _apply_json
from ic4extpy.frames import CudaUploader


class QueueTests(unittest.TestCase):
    def test_overflow_latest_and_drain(self):
        queue = ext.FrameQueue(2)
        queue.put(1)
        queue.put(2)
        self.assertEqual(queue.put(3), ext.PushResult.DROPPED_OLDEST)
        self.assertEqual(queue.get(latest=True), 3)
        self.assertEqual(queue.drops, 2)
        with self.assertRaises(TimeoutError):
            queue.get(0)
        queue.put(4)
        queue.close()
        self.assertEqual(queue.put(5), ext.PushResult.CLOSED)
        self.assertEqual(queue.get(), 4)
        with self.assertRaises(ext.QueueClosed):
            queue.get()

    def test_drop_newest_keeps_backlog(self):
        queue = ext.FrameQueue(1, ext.QueuePolicy.DROP_NEWEST)
        queue.put(1)
        self.assertEqual(queue.put(2), ext.PushResult.DROPPED_NEWEST)
        self.assertEqual(queue.get(), 1)


class ConfigurationTests(unittest.TestCase):
    def test_camera_json_applies_nested_options_and_restores_selector(self):
        settings = []
        props = SimpleNamespace(set_value=lambda name, value: settings.append((name, value)))
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory, "state.json")
            file.write_text(
                '{"devices":[{"state":{"Gain":3,"BalanceRatioSelector":{"(Value)":"Red",'
                '"Blue":{"BalanceRatio":1.2}},"LUT":[0,1]}}]}',
                encoding="utf-8",
            )
            _apply_json(props, file, 0, True, True)
        self.assertEqual(settings, [
            ("Gain", 3), ("BalanceRatioSelector", "Blue"), ("BalanceRatio", 1.2),
            ("BalanceRatioSelector", "Red"),
        ])

    def test_duplicate_camera_ids_are_rejected_before_open(self):
        startup = ext.CameraStartup(0, ext.DeviceSelector(index=0))
        with self.assertRaises(ValueError):
            ext.open_camera_group([startup, startup])


class DispatchTests(unittest.TestCase):
    def test_matching_filters_lifecycle_and_fault_isolation(self):
        ingress = ext.FrameQueue(16)
        config = ext.SyncConfig((0, 1), ext.TimestampSource.DEVICE, max_timestamp_diff_ns=10)
        with ext.FrameSyncThread(ingress, config) as sync:
            full, subset, faulty = (ext.FrameQueue(8) for _ in range(3))
            full_id = sync.register_output(full, ext.OutputConfig((0, 1)))
            partial_id = sync.register_output(subset, ext.OutputConfig((1,), fps=1, priority=10))
            fault_id = sync.register_output(faulty, ext.OutputConfig((0,)))
            faulty.close()

            def send(camera, time):
                image = SimpleNamespace(timing=ext.FrameTiming(time, time, perf_counter_ns()))
                ingress.put(ext.IndexedFrame(camera, image))
                return image

            send(0, 20)
            right = send(1, 41)
            left = send(0, 42)
            pair = full.get(1)
            filtered = subset.get(1)
            self.assertIs(pair[0], left)
            self.assertIs(pair[1], right)
            self.assertIs(filtered[1], right)
            self.assertEqual(pair.group_id, filtered.group_id)
            self.assertEqual(pair.timestamp_ns, 42)
            self.assertEqual(sync.stats().dropped_frames, 1)
            self.assertIsNotNone(sync.output_error(fault_id))
            sync.close_output_channel(fault_id)

            send(0, 51)
            send(1, 52)
            full.get(1)
            self.assertEqual(sync.output_stats(partial_id).skipped_by_fps, 1)
            sync.update_output(partial_id, ext.OutputConfig((0,), enabled=False))
            send(0, 61)
            send(1, 62)
            full.get(1)
            self.assertEqual(sync.output_stats(partial_id).disabled_skips, 1)

            replacement = ext.FrameQueue(1)
            replacement_id = sync.register_output(replacement, ext.OutputConfig((1,)))
            sync.stop_output_supply(full_id)
            send(0, 71)
            send(1, 72)
            self.assertEqual(replacement.get(1)[1].timing.frame_number, 72)
            self.assertEqual(len(full), 0)
            sync.close_output_channel(full_id)
            sync.stop_output_supply(partial_id)
            sync.close_output_channel(partial_id)
            sync.stop_output_supply(replacement_id)
            sync.close_output_channel(replacement_id)
            self.assertEqual(sync.outputs(), ())

    def test_unmatched_frames_expire(self):
        ingress = ext.FrameQueue()
        with ext.FrameSyncThread(ingress, ext.SyncConfig((0, 1), group_timeout=0.02)) as sync:
            image = SimpleNamespace(timing=ext.FrameTiming(1, 1, perf_counter_ns() - 25_000_000))
            ingress.put(ext.IndexedFrame(0, image))
            for _ in range(20):
                if sync.stats().incomplete_sets:
                    break
                sleep(0.005)
            self.assertEqual(sync.stats().incomplete_sets, 1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class CudaTests(unittest.TestCase):
    def test_pooled_rgba_mono_and_bgra(self):
        uploader = CudaUploader("cuda", ext.FramePoolConfig(pinned_upload=True), kernel="to_rgba")
        self.addCleanup(uploader.close)
        timing = ext.FrameTiming(7, 8, 9)
        chunk = ext.ChunkMetadata(exposure_time_us=100.0)
        bgra = np.array([[[3, 2, 1, 123], [24, 12, 6, 77]]], dtype=np.uint8)
        format = ext.FrameFormat(2, 1, ext.PixelFormat.BGRA8, ext.OutputFormat.RGBA8, 8)
        frame = uploader.upload(bgra, bgra, timing, format, chunk)
        self.assertEqual(frame.tensor.tolist(), [[[1, 2, 3, 123], [6, 12, 24, 77]]])
        readback = frame.readback(ext.CpuFormat.BGR8)
        self.assertEqual(readback.data.tolist(), [[[3, 2, 1], [24, 12, 6]]])
        self.assertEqual(readback.row_pitch, 6)
        self.assertEqual(readback.timing, timing)
        self.assertEqual(readback.chunk_metadata, chunk)
        self.assertEqual(frame.readback(ext.CpuFormat.GRAY8).data.tolist(), [[2, 12]])

        padded = np.arange(12, dtype=np.uint8).reshape(3, 4)[:, :2, None]
        format = ext.FrameFormat(2, 3, ext.PixelFormat.MONO8, ext.OutputFormat.R8, 4)
        frame = uploader.upload(padded, padded, timing, format, chunk)
        self.assertEqual(frame.tensor.tolist(), [[0, 1], [4, 5], [8, 9]])
        self.assertEqual(frame.readback(ext.CpuFormat.RGBA8).data[2, 1].tolist(), [9, 9, 9, 255])

    def test_all_bayer_patterns_at_borders(self):
        # Center colours and the clamped left/right nearest-neighbor pair of the D3D12 reference.
        raw = np.array([[20, 80, 40], [100, 140, 160], [32, 48, 64]], dtype=np.uint8)
        raw_values = raw[..., None]
        uploader = CudaUploader("cuda", ext.FramePoolConfig(), kernel="to_rgba")
        self.addCleanup(uploader.close)
        for fmt, (rx, ry) in zip(
            (ext.PixelFormat.BAYER_RG8, ext.PixelFormat.BAYER_GR8, ext.PixelFormat.BAYER_GB8, ext.PixelFormat.BAYER_BG8),
            ((0, 0), (1, 0), (0, 1), (1, 1)),
        ):
            with self.subTest(fmt=fmt):
                def gray(x, y):
                    return int(raw[max(0, min(y, 2)), max(0, min(x, 2))])

                expected = []
                for y in range(3):
                    row = []
                    for x in range(3):
                        across = (gray(x - 1, y) + gray(x + 1, y)) / 2
                        down = (gray(x, y - 1) + gray(x, y + 1)) / 2
                        c = gray(x, y)
                        dx, dy = (x % 2) ^ rx, (y % 2) ^ ry
                        if dx == dy:
                            diagonal = sum(gray(x + dx, y + dy) for dx in (-1, 1) for dy in (-1, 1)) / 4
                            green = (across + down) / 2
                            rgb = (c, green, diagonal) if dx == 0 else (diagonal, green, c)
                        else:
                            horizontal_red = dy == 0 and any(
                                max(0, min(pos, 2)) % 2 == rx for pos in (x - 1, x + 1)
                            )
                            rgb = (across, c, down) if horizontal_red else (down, c, across)
                        row.append([*map(round, rgb), 255])
                    expected.append(row)
                format = ext.FrameFormat(3, 3, fmt, ext.OutputFormat.RGBA8, 3)
                frame = uploader.upload(raw_values, raw, ext.FrameTiming(0, 0, 0), format, ext.ChunkMetadata())
                self.assertEqual(frame.tensor.tolist(), expected)

    def test_pool_uses_device_storage_safely_across_streams(self):
        with ext.SyntheticFrameSource(ext.SyntheticConfig(
            width=16, height=8, fps=500, pattern=ext.SyntheticPattern.GRADIENT,
            pool=ext.FramePoolConfig(max_frames=2),
        )) as source:
            frame = source.read()
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                shared = torch.from_dlpack(frame)
                self.assertEqual(shared.data_ptr(), frame.tensor.data_ptr())
                alias = shared[..., 2]
                snapshot = alias.clone()
            del shared
            second = source.read()
            with self.assertRaises(ext.FramePoolExhausted):
                source.read()
            del frame, second
            for _ in range(4):
                source.read()
            stream.synchronize()
            self.assertTrue(torch.equal(alias, snapshot))
            self.assertEqual(source.frame_pool_stats().exhaustion_drops, 1)

    def test_synthetic_group_shares_frames(self):
        ingress = ext.FrameQueue(16)
        output, second = ext.FrameQueue(4), ext.FrameQueue(4)
        with ExitStack() as stack:
            sync = stack.enter_context(ext.FrameSyncThread(
                ingress, ext.SyncConfig((0, 1), ext.TimestampSource.DEVICE, max_timestamp_diff_ns=100),
            ))
            sync.register_output(output, ext.OutputConfig((0, 1)))
            sync.register_output(second, ext.OutputConfig((1,)))
            for camera in (0, 1):
                source = stack.enter_context(ext.SyntheticFrameSource(ext.SyntheticConfig(
                    width=16, height=8, fps=60, device_timestamp_offset_ns=camera,
                )))
                worker = ext.CameraCaptureThread(camera, source, ingress, mode=ext.ReadMode.NEXT_FRAME).start()
                stack.callback(worker.stop)
            for _ in range(3):
                a = output.get(2)
                b = second.get(2)
                self.assertEqual(a.group_id, b.group_id)
                self.assertIs(a[1], b[1])
                self.assertTrue(a[1].wait_ready(1))


@unittest.skipUnless(os.environ.get("IC4EXTPY_TEST_CAMERAS") == "1", "Set IC4EXTPY_TEST_CAMERAS=1 for hardware")
class HardwareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.devices = ext.list_devices()
        if len(cls.devices) < 2:
            raise RuntimeError("Connect two IC4 cameras for the hardware tests")
        cls.devices = cls.devices[:2]

    @staticmethod
    def restore(grabber_info):
        for device, mode, source in grabber_info:
            cam = ic4.Grabber(device)
            try:
                props = cam.device_property_map
                if props.get_value_str("TriggerSource") != source:
                    props.set_value("TriggerSource", source)
                if props.get_value_str("TriggerMode") != mode:
                    props.set_value("TriggerMode", mode)
            finally:
                cam.device_close()

    def run_group(self, trigger):
        original = []
        for device in ic4.DeviceEnum.devices():
            if device.serial not in {chosen.serial for chosen in self.devices}:
                continue
            cam = ic4.Grabber(device)
            try:
                props = cam.device_property_map
                original.append((device, props.get_value_str("TriggerMode"), props.get_value_str("TriggerSource")))
            finally:
                cam.device_close()

        ingress = ext.FrameQueue(24)
        output, secondary = ext.FrameQueue(4), ext.FrameQueue(4)
        with ExitStack() as stack:
            stack.callback(self.restore, original)
            sync = stack.enter_context(ext.FrameSyncThread(
                ingress, ext.SyncConfig((0, 1), max_timestamp_diff_ns=40_000_000, group_timeout=0.15),
            ))
            output_id = sync.register_output(output, ext.OutputConfig((0, 1)))
            sync.register_output(secondary, ext.OutputConfig((1,)))
            requests = [
                ext.CameraStartup(camera, ext.DeviceSelector(serial=device.serial),
                                  ext.CameraConfig(trigger=trigger), ingress, open_order=camera)
                for camera, device in enumerate(self.devices)
            ]
            group = stack.enter_context(ext.open_camera_group(requests))
            if trigger == ext.TriggerMode.SOFTWARE:
                with self.assertRaises(TimeoutError):
                    output.get(0.15)
            for _ in range(4):
                if trigger == ext.TriggerMode.SOFTWARE:
                    for camera in group.cameras.values():
                        camera.software_trigger()
                first = output.get(3)
                other = secondary.get(3)
                self.assertEqual(first.group_id, other.group_id)
                self.assertIs(first[1], other[1])
                for frame in first.frames.values():
                    image = frame.tensor
                    self.assertTrue(image.is_cuda)
                    self.assertEqual(image.shape[-1], 4)
                    self.assertTrue(frame.wait_ready(2))
            sync.stop_output_supply(output_id)
            sync.close_output_channel(output_id)
            for camera in group.cameras.values():
                self.assertGreaterEqual(camera.stats().read_frames, 4)
                self.assertEqual(camera.stats().conversion_failures, 0)
                self.assertIsNotNone(camera.performance()["stream"])
            self.assertTrue(all(worker.last_error is None for worker in group.workers.values()))

    def test_two_cameras_free_run(self):
        self.run_group(ext.TriggerMode.FREE_RUN)

    def test_two_cameras_software_trigger(self):
        self.run_group(ext.TriggerMode.SOFTWARE)

    def test_stream_reconfiguration_keeps_capture_worker_running(self):
        ingress = ext.FrameQueue(2)
        request = ext.CameraStartup(0, ext.DeviceSelector(serial=self.devices[0].serial), ingress=ingress)
        with ext.open_camera_group([request]) as group:
            initial = ingress.get(2).frame
            self.assertTrue(initial.wait_ready(2))
            camera = group.cameras[0]
            width = int(camera.get_device_property("Width"))
            camera.set_property("Width", width)
            ingress.clear()
            frame = ingress.get(2).frame
            self.assertTrue(frame.wait_ready(2))
            self.assertEqual(frame.format.width, width)
            self.assertTrue(group.workers[0].running)
            self.assertIsNone(group.workers[0].last_error)


if __name__ == "__main__":
    unittest.main()
