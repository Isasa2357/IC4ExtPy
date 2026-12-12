"""Acquire frames from IC Imaging Control 4 and publish CUDA tensors."""

import json
import os
from collections import Counter
from pathlib import Path
from threading import Event, Lock, RLock
from time import perf_counter_ns

import imagingcontrol4 as ic4

from .frames import CudaUploader, FramePoolExhausted
from .queues import FrameQueue, QueueClosed
from .types import (
    CameraConfig, CaptureStats, ChunkMetadata, Device, DeviceSelector, FrameFormat,
    FrameTiming, OutputFormat, PixelFormat, ReadMode, TriggerMode,
)


_init_lock = Lock()
_chunk_fields = (
    ("block_id", "ChunkBlockId", "int"),
    ("exposure_time_us", "ChunkExposureTime", "float"),
    ("gain", "ChunkGain", "float"),
    ("imx174_frame_id", "ChunkIMX174FrameId", "int"),
    ("imx174_frame_set", "ChunkIMX174FrameSet", "int"),
    ("multi_frame_set_id", "ChunkMultiFrameSetId", "int"),
    ("multi_frame_set_frame_id", "ChunkMultiFrameSetFrameId", "int"),
)


def _init_ic4():
    with _init_lock:
        try:
            ic4.Library.core
        except RuntimeError:
            if os.name == "nt" and not os.environ.get("GENICAM_GENTL64_PATH"):
                import winreg

                try:
                    with winreg.OpenKey(
                        winreg.HKEY_LOCAL_MACHINE,
                        r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
                    ) as key:
                        path, _ = winreg.QueryValueEx(key, "GENICAM_GENTL64_PATH")
                except OSError:
                    pass
                else:
                    os.environ["GENICAM_GENTL64_PATH"] = winreg.ExpandEnvironmentStrings(path)
            ic4.Library.init()


def list_devices() -> tuple[Device, ...]:
    _init_ic4()
    return tuple(Device(device.model_name, device.serial, device.unique_name) for device in ic4.DeviceEnum.devices())


def _select(selector):
    _init_ic4()
    devices = ic4.DeviceEnum.devices()
    if selector.serial:
        matches = [device for device in devices if device.serial == selector.serial]
        criterion = f"serial {selector.serial}"
    elif selector.unique_name:
        matches = [device for device in devices if device.unique_name == selector.unique_name]
        criterion = f"unique name {selector.unique_name}"
    else:
        index = 0 if selector.index is None else selector.index
        matches = [devices[index]] if 0 <= index < len(devices) else []
        criterion = f"index {index}"
    if len(matches) != 1:
        raise LookupError(f"Expected one IC4 camera for {criterion}, found {len(matches)}")
    return matches[0]


def _apply_json(props, path, device_index, strict, nested_selectors):
    state = json.loads(Path(path).read_text(encoding="utf-8-sig"))["devices"][device_index]["state"]
    if not isinstance(state, dict):
        raise ValueError("IC Capture state must be a JSON object")

    def assign(name, value):
        if type(value) not in (bool, int, float, str):
            return False
        try:
            props.set_value(name, value)
        except ic4.IC4Exception:
            if strict:
                raise
            return False
        return True

    for name, value in state.items():
        if not isinstance(value, dict):
            assign(name, value)
        elif nested_selectors:
            selected = value.get("(Value)")
            try:
                for entry, child in value.items():
                    if isinstance(child, dict) and assign(name, entry):
                        for prop, setting in child.items():
                            assign(prop, setting)
            finally:
                if isinstance(selected, str):
                    assign(name, selected)


def _read_chunk(props, image):
    try:
        props.connect_chunkdata(image)
    except ic4.IC4Exception:
        return ChunkMetadata()
    try:
        fields = {}
        for field, name, kind in _chunk_fields:
            try:
                getter = props.get_value_int if kind == "int" else props.get_value_float
                fields[field] = getter(name)
            except ic4.IC4Exception:
                pass
        return ChunkMetadata(**fields)
    finally:
        props.connect_chunkdata(None)


class _PendingFrames(ic4.QueueSinkListener):
    def __init__(self, queue, count, buffers):
        self.queue = queue
        self.count = count
        self.buffers = buffers

    def sink_connected(self, sink, image_type, min_buffers_required):
        sink.alloc_and_queue_buffers(min_buffers_required + self.buffers)
        return True

    def frames_queued(self, sink):
        while (image := sink.try_pop_output_buffer()) is not None:
            self.count["received_buffers"] += 1
            self.queue.put((image, perf_counter_ns()))


class CameraCapture:
    """One IC4 camera. Acquisition may be paused independently of its stream."""

    def __init__(self, selector: DeviceSelector = DeviceSelector(), config: CameraConfig | None = None):
        self.config = config or CameraConfig()
        self.selector = selector
        self._control = RLock()
        self._read_lock = Lock()
        self._reconfiguring = Event()
        self._grabber = self._uploader = self._pending = self._device_lost = None
        self._counts = Counter()
        self._dropped_before_restart = 0
        self._last_timing = self._previous_timing = None
        self._estimated_drops = 0
        self._chunk_enabled = False
        self.device: Device | None = None

    def open(self):
        with self._control:
            if self._grabber is not None:
                raise RuntimeError("Camera is already open")
            device = _select(self.selector)
            self._counts.clear()
            self._last_timing = self._previous_timing = None
            self._dropped_before_restart = self._estimated_drops = 0
            self._grabber = ic4.Grabber(device)
            try:
                config = self.config
                props = self._grabber.device_property_map
                if config.state_json is not None:
                    _apply_json(
                        props, config.state_json, config.state_device_index,
                        config.state_strict, config.state_nested_selectors,
                    )
                if config.pixel_format is not None:
                    props.set_value("PixelFormat", str(config.pixel_format))
                if config.offset_x is not None or config.offset_y is not None:
                    props.try_set_value("OffsetAutoCenter", "Off")
                for name, value in (
                    ("Width", config.width), ("Height", config.height), ("OffsetX", config.offset_x),
                    ("OffsetY", config.offset_y), ("AcquisitionFrameRate", config.fps),
                ):
                    if value is not None:
                        props.set_value(name, value)
                self._configure_trigger(props)
                kernel = "to_rgba" if config.output_format == OutputFormat.RGBA8 else None
                self._uploader = CudaUploader(config.device, config.pool, kernel=kernel)
                self.device = Device(device.model_name, device.serial, device.unique_name)
                self._setup_stream(start=not config.deferred)
            except BaseException:
                self.close()
                raise
        return self

    def __enter__(self):
        return self if self.is_open else self.open()

    def __exit__(self, *_):
        self.close()

    def _configure_trigger(self, props):
        config = self.config
        if config.trigger != TriggerMode.HARDWARE:
            props.try_set_value("TriggerSelector", "FrameStart")
            props.set_value("TriggerMode", "On" if config.trigger == TriggerMode.SOFTWARE else "Off")
            if config.trigger == TriggerMode.SOFTWARE:
                props.set_value("TriggerSource", "Software")
            self._assign(props, config.properties.items())
            return

        # Configure any model-specific GPIO direction before selecting a trigger source.
        self._assign(props, config.properties.items())
        if config.trigger_selector is not None:
            props.set_value("TriggerSelector", config.trigger_selector)
        previous_mode = props.get_value_str("TriggerMode")
        props.set_value("TriggerMode", "On")
        try:
            previous_source = props.get_value_str("TriggerSource")
            props.set_value("TriggerSource", config.trigger_source)
            if config.trigger_activation is not None:
                try:
                    props.set_value("TriggerActivation", config.trigger_activation)
                except ic4.IC4Exception:
                    props.try_set_value("TriggerSource", previous_source)
                    raise
        except ic4.IC4Exception:
            props.try_set_value("TriggerMode", previous_mode)
            raise

    def _setup_stream(self, *, start):
        config = self.config
        props = self._grabber.device_property_map
        self._device_format = props.get_value_str("PixelFormat")
        try:
            self._chunk_enabled = config.chunk_metadata and props.get_value_bool("ChunkModeActive")
        except ic4.IC4Exception:
            self._chunk_enabled = False

        if config.output_format == OutputFormat.R8:
            if self._device_format != PixelFormat.MONO8:
                raise ValueError("R8 output requires a Mono8 camera stream")
            formats = []
        elif self._device_format in PixelFormat._value2member_map_:
            formats = []
        else:
            formats = [ic4.PixelFormat.BGR8]

        pending = FrameQueue(config.pending_buffers, config.pending_policy)
        listener = _PendingFrames(pending, self._counts, config.pending_buffers + config.pool.upload_slots + 2)
        sink = ic4.QueueSink(listener, accepted_pixel_formats=formats)
        self._device_lost = self._grabber.event_add_device_lost(lambda _: pending.close())
        option = ic4.StreamSetupOption.ACQUISITION_START if start else ic4.StreamSetupOption.DEFER_ACQUISITION_START
        try:
            self._grabber.stream_setup(sink, setup_option=option)
        except BaseException:
            pending.close()
            pending.clear()
            self._grabber.event_remove_device_lost(self._device_lost)
            self._device_lost = None
            raise
        self._pending = pending

    def _stop_stream(self):
        if self._pending is not None:
            self._pending.close()
        with self._read_lock:
            try:
                if self._uploader is not None:
                    self._uploader.close()
            finally:
                try:
                    if self._grabber.is_streaming:
                        self._grabber.stream_stop()
                finally:
                    if self._pending is not None:
                        self._dropped_before_restart += self._pending.drops
                        self._pending.clear()
                        self._pending = None
                    if self._device_lost is not None:
                        self._grabber.event_remove_device_lost(self._device_lost)
                        self._device_lost = None

    def close(self):
        with self._control:
            if self._grabber is None:
                return
            try:
                self._stop_stream()
            finally:
                self._grabber, grabber = None, self._grabber
                self._uploader = None
                grabber.device_close()

    def _require_camera(self):
        if self._grabber is None:
            raise RuntimeError("Camera is closed")
        return self._grabber

    @property
    def is_open(self):
        return self._grabber is not None

    @property
    def is_acquiring(self):
        with self._control:
            return self.is_open and self._grabber.is_acquisition_active

    def start_acquisition(self):
        with self._control:
            grabber = self._require_camera()
            if not grabber.is_acquisition_active:
                grabber.acquisition_start()

    def stop_acquisition(self):
        with self._control:
            grabber = self._require_camera()
            if grabber.is_acquisition_active:
                grabber.acquisition_stop()
            if self._pending is not None:
                self._pending.clear()

    def software_trigger(self, command: str = "TriggerSoftware"):
        with self._control:
            self._require_camera().device_property_map.execute_command(command)

    def read(self, mode: ReadMode = ReadMode.LATEST_FRAME, timeout: float | None = 1.0):
        mode = ReadMode(mode)
        with self._read_lock:
            if self._pending is None:
                if self._reconfiguring.is_set():
                    raise TimeoutError("Camera stream is being reconfigured")
                raise QueueClosed("Camera has no active stream")
            try:
                image, received = self._pending.get(timeout, latest=mode == ReadMode.LATEST_FRAME)
            except QueueClosed:
                if self._reconfiguring.is_set():
                    raise TimeoutError("Camera stream is being reconfigured") from None
                raise
            except TimeoutError:
                self._counts["read_timeouts"] += 1
                self._uploader.collect_uploads()
                raise
            try:
                meta = image.meta_data
                timing = FrameTiming(meta.device_frame_number, meta.device_timestamp_ns, received)
                image_type = image.image_type
                format = FrameFormat(
                    image_type.width, image_type.height, PixelFormat(image_type.pixel_format.name),
                    self.config.output_format, image.pitch, self._device_format,
                )
                chunk = (
                    _read_chunk(self._grabber.device_property_map, image)
                    if self._chunk_enabled else ChunkMetadata()
                )
                frame = self._uploader.upload(image.numpy_wrap(), image, timing, format, chunk)
            except FramePoolExhausted:
                self._counts["pool_drops"] += 1
                image.release()
                raise
            except Exception:
                self._counts["conversion_failures"] += 1
                image.release()
                raise
            if self._last_timing is not None:
                self._estimated_drops += max(0, timing.frame_number - self._last_timing.frame_number - 1)
            self._previous_timing, self._last_timing = self._last_timing, timing
            self._counts["read_frames"] += 1
            return frame

    def _set_props(self, settings, *, restart=False):
        with self._control:
            grabber = self._require_camera()
            props = grabber.device_property_map
            if not restart:
                for name, value in settings:
                    props.set_value(name, value)
                return
            self._restart_stream(lambda: self._assign(props, settings))

    @staticmethod
    def _assign(props, settings):
        for name, value in settings:
            props.set_value(name, value)

    def _restart_stream(self, action):
        active = self._grabber.is_acquisition_active
        self._reconfiguring.set()
        try:
            self._stop_stream()
            try:
                action()
            finally:
                self._setup_stream(start=active)
        finally:
            self._reconfiguring.clear()

    def set_property(self, name, value):
        restart = name in {"PixelFormat", "Width", "Height", "OffsetX", "OffsetY", "ChunkModeActive"}
        if name == "PixelFormat" and self.config.output_format == OutputFormat.R8 and value != PixelFormat.MONO8:
            raise ValueError("R8 output requires a Mono8 camera stream")
        self._set_props(((name, value),), restart=restart)

    def get_device_property(self, name):
        with self._control:
            return self._require_camera().device_property_map.get_value_str(name)

    def set_pixel_format(self, format):
        self.set_property("PixelFormat", str(PixelFormat(format)))

    def set_roi(self, width, height, offset_x=0, offset_y=0):
        self._set_props(
            (("OffsetAutoCenter", "Off"), ("Width", width), ("Height", height),
             ("OffsetX", offset_x), ("OffsetY", offset_y)), restart=True,
        )

    def set_offset(self, x, y):
        self._set_props((("OffsetAutoCenter", "Off"), ("OffsetX", x), ("OffsetY", y)), restart=True)

    def set_frame_rate(self, fps):
        self.set_property("AcquisitionFrameRate", float(fps))

    def set_exposure_auto(self, mode):
        self.set_property("ExposureAuto", mode)

    def set_exposure_time(self, microseconds):
        self.set_property("ExposureTime", float(microseconds))

    def set_gain_auto(self, mode):
        self.set_property("GainAuto", mode)

    def set_gain(self, gain):
        self.set_property("Gain", float(gain))

    def set_gamma(self, gamma):
        self.set_property("Gamma", float(gamma))

    def apply_state_json(self, path, device_index=0, *, strict=False, nested_selectors=True):
        with self._control:
            grabber = self._require_camera()
            props = grabber.device_property_map
            self._restart_stream(lambda: _apply_json(props, path, device_index, strict, nested_selectors))

    def stats(self):
        with self._control:
            counts = self._counts.copy()
            counts["dropped_pending_buffers"] = self._dropped_before_restart
            if self._pending is not None:
                counts["dropped_pending_buffers"] += self._pending.drops
            return CaptureStats(**counts)

    def frame_pool_stats(self):
        with self._control:
            self._require_camera()
            return self._uploader.pool.snapshot()

    def performance(self):
        with self._control:
            grabber = self._require_camera()
            props = grabber.device_property_map
            try:
                temperature = props.get_value_float("DeviceTemperature")
            except ic4.IC4Exception:
                temperature = None
            first, last = self._previous_timing, self._last_timing
            host_interval = last.host_received_ns - first.host_received_ns if first and last else None
            device_interval = (
                last.device_timestamp_ns - first.device_timestamp_ns
                if first and last and first.device_timestamp_ns else None
            )
            return {
                "sampled_ns": perf_counter_ns(),
                "capture": self.stats(),
                "stream": grabber.stream_statistics,
                "host_frame_interval_ns": host_interval,
                "device_frame_interval_ns": device_interval,
                "host_fps": 1e9 / host_interval if host_interval and host_interval > 0 else None,
                "device_fps": 1e9 / device_interval if device_interval and device_interval > 0 else None,
                "estimated_dropped_frames": self._estimated_drops,
                "temperature_celsius": temperature,
            }
