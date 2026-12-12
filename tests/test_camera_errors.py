"""Camera SDK boundary tests with controllable failures and no physical cameras."""

from collections import deque
from threading import Event, Thread
from types import SimpleNamespace

import imagingcontrol4 as ic4
import pytest

import ic4extpy as ext
from ic4extpy import camera as camera_module


def sdk_error(message):
    return ic4.IC4Exception(ic4.ErrorCode.InvalidParamVal, message)


class Properties:
    def __init__(self):
        self.values = {
            "PixelFormat": "BayerRG8", "ChunkModeActive": False, "DeviceTemperature": 37.5,
            "TriggerMode": "Off", "TriggerSource": "Any",
        }
        self.rejected = set()
        self.assignments = []
        self.chunk_connections = []
        self.commands = []

    def _get(self, name):
        if name not in self.values:
            raise sdk_error(name)
        return self.values[name]

    def get_value_str(self, name):
        return str(self._get(name))

    def get_value_bool(self, name):
        return bool(self._get(name))

    def get_value_int(self, name):
        return int(self._get(name))

    def get_value_float(self, name):
        return float(self._get(name))

    def set_value(self, name, value):
        if name in self.rejected:
            raise sdk_error(name)
        self.assignments.append((name, value))
        self.values[name] = value

    def try_set_value(self, name, value):
        self.set_value(name, value)
        return True

    def connect_chunkdata(self, image):
        self.chunk_connections.append(image)
        if image is not None and "ChunkData" in self.rejected:
            raise sdk_error("Missing chunk data")

    def execute_command(self, name):
        self.commands.append(name)


class Grabber:
    def __init__(self):
        self.device_property_map = Properties()
        self.is_streaming = self.is_acquisition_active = False
        self.stream_statistics = object()
        self.lost = None
        self.closed = False
        self.fail_setup = False

    def stream_setup(self, sink, setup_option):
        self.sink = sink
        if self.fail_setup:
            raise sdk_error("stream setup failed")
        self.is_streaming = True
        self.is_acquisition_active = setup_option == ic4.StreamSetupOption.ACQUISITION_START

    def event_add_device_lost(self, callback):
        self.lost = callback
        return callback

    def event_remove_device_lost(self, callback):
        assert self.lost is callback
        self.lost = None

    def stream_stop(self):
        self.is_streaming = self.is_acquisition_active = False

    def acquisition_start(self):
        self.is_acquisition_active = True

    def acquisition_stop(self):
        self.is_acquisition_active = False

    def device_close(self):
        self.closed = True


class Uploader:
    def __init__(self):
        self.error = None
        self.collected = 0
        self.closed = 0
        self.pool = SimpleNamespace(snapshot=lambda: "pool snapshot")

    def upload(self, pixels, owner, timing, format, chunk):
        if self.error:
            raise self.error
        assert pixels is owner.pixels
        return SimpleNamespace(timing=timing, format=format, chunk_metadata=chunk)

    def collect_uploads(self):
        self.collected += 1

    def close(self):
        self.closed += 1


class Buffer:
    def __init__(self, number):
        self.meta_data = SimpleNamespace(device_frame_number=number, device_timestamp_ns=number * 100)
        self.image_type = SimpleNamespace(width=2, height=2, pixel_format=SimpleNamespace(name="Mono8"))
        self.pitch = 2
        self.pixels = object()
        self.released = False

    def numpy_wrap(self):
        return self.pixels

    def release(self):
        self.released = True


@pytest.fixture
def camera_sdk(monkeypatch):
    devices = [ext.Device("Camera 1", "first", "usb-first"), ext.Device("Camera 2", "second", "usb-second")]
    grabber = Grabber()
    uploader = Uploader()
    monkeypatch.setattr(camera_module, "_init_ic4", lambda: None)
    monkeypatch.setattr(camera_module.ic4.DeviceEnum, "devices", lambda: devices)
    monkeypatch.setattr(camera_module.ic4, "Grabber", lambda device: grabber)
    monkeypatch.setattr(
        camera_module.ic4, "QueueSink",
        lambda listener, accepted_pixel_formats: SimpleNamespace(listener=listener, formats=accepted_pixel_formats),
    )
    monkeypatch.setattr(camera_module, "CudaUploader", lambda *args, **kwargs: uploader)
    return devices, grabber, uploader


def push_buffers(grabber, *numbers):
    buffers = [Buffer(number) for number in numbers]
    source = deque([*buffers, None])
    grabber.sink.listener.frames_queued(SimpleNamespace(try_pop_output_buffer=source.popleft))
    return buffers


@pytest.mark.parametrize(("selector", "index"), [
    (ext.DeviceSelector(), 0),
    (ext.DeviceSelector(index=1), 1),
    (ext.DeviceSelector(unique_name="usb-second"), 1),
    (ext.DeviceSelector(serial="first", index=1, unique_name="usb-second"), 0),
])
def test_device_selection(camera_sdk, selector, index):
    devices, _, _ = camera_sdk
    assert ext.list_devices() == tuple(devices)
    with ext.CameraCapture(selector) as camera:
        assert camera.device == devices[index]


@pytest.mark.parametrize("selector", [
    ext.DeviceSelector(index=-1),
    ext.DeviceSelector(index=2),
    ext.DeviceSelector(serial="missing", index=0),
    ext.DeviceSelector(unique_name="missing"),
])
def test_invalid_selector_does_not_fall_back(camera_sdk, selector):
    with pytest.raises(LookupError, match="found 0"):
        ext.CameraCapture(selector).open()


def test_properties_json_and_deferred_stream_restart(camera_sdk, tmp_path):
    _, grabber, _ = camera_sdk
    props = grabber.device_property_map
    props.rejected.add("Unknown")
    state = tmp_path / "state.json"
    state.write_text('{"devices":[{"state":{"Gain":2,"Unknown":1}},{"state":{"Gamma":1.5}}]}', encoding="utf-8")
    config = ext.CameraConfig(
        pixel_format=ext.PixelFormat.MONO8, output_format=ext.OutputFormat.R8,
        width=8, height=4, offset_x=2, offset_y=2, fps=20, deferred=True,
        state_json=state, properties={"Gain": 3}, chunk_metadata=False,
    )
    camera = ext.CameraCapture(config=config).open()
    with camera:
        assert not camera.is_acquiring
        assert props.values["Gain"] == 3
        assert props.values["AcquisitionFrameRate"] == 20
        assert props.values["OffsetAutoCenter"] == "Off"
        assert grabber.sink.formats == []
        with pytest.raises(RuntimeError, match="already open"):
            camera.open()
        camera.start_acquisition()
        camera.start_acquisition()
        assert camera.is_acquiring
        camera.set_roi(6, 4, 2, 1)
        camera.set_offset(0, 0)
        assert camera.get_device_property("Width") == "6"
        assert props.values["OffsetY"] == 0
        camera.set_pixel_format(ext.PixelFormat.MONO8)
        with pytest.raises(ValueError, match="Mono8"):
            camera.set_pixel_format(ext.PixelFormat.BAYER_RG8)
        camera.set_frame_rate(25)
        camera.set_exposure_auto("Off")
        camera.set_exposure_time(125.0)
        camera.set_gain_auto("Off")
        camera.set_gain(4.0)
        camera.set_gamma(1.0)
        assert {key: props.values[key] for key in (
            "AcquisitionFrameRate", "ExposureAuto", "ExposureTime", "GainAuto", "Gain", "Gamma",
        )} == {"AcquisitionFrameRate": 25, "ExposureAuto": "Off", "ExposureTime": 125,
              "GainAuto": "Off", "Gain": 4, "Gamma": 1}
        camera.apply_state_json(state, device_index=1, strict=True)
        assert camera.get_device_property("Gamma") == "1.5"
        with pytest.raises(ic4.IC4Exception, match="Unknown"):
            camera.apply_state_json(state, strict=True)
        assert camera.is_acquiring
        push_buffers(grabber, 1)
        camera.stop_acquisition()
        camera.stop_acquisition()
        assert not camera.is_acquiring
        with pytest.raises(TimeoutError):
            camera.read(timeout=0)
    camera.close()
    assert grabber.closed
    assert not camera.is_open and not camera.is_acquiring
    with pytest.raises(RuntimeError, match="closed"):
        camera.software_trigger()


@pytest.mark.parametrize("setup_failure", [False, True])
def test_open_failure_releases_camera_and_allows_retry(camera_sdk, setup_failure):
    _, grabber, uploader = camera_sdk
    config = ext.CameraConfig(output_format=ext.OutputFormat.R8)
    if setup_failure:
        grabber.device_property_map.values["PixelFormat"] = "Mono8"
        grabber.fail_setup = True
    camera = ext.CameraCapture(config=config)
    error = ic4.IC4Exception if setup_failure else ValueError
    with pytest.raises(error):
        camera.open()
    assert not camera.is_open
    assert grabber.closed and grabber.lost is None and uploader.closed == 1
    grabber.fail_setup = False
    grabber.device_property_map.values["PixelFormat"] = "Mono8"
    with camera:
        assert camera.is_acquiring


def test_chunk_metadata_overflow_and_recovery_after_upload_failure(camera_sdk):
    _, grabber, uploader = camera_sdk
    props = grabber.device_property_map
    props.values.update(PixelFormat="Mono8", ChunkModeActive=True, ChunkBlockId=15, ChunkGain=2.5)
    with ext.CameraCapture(config=ext.CameraConfig(pending_buffers=2)) as camera:
        push_buffers(grabber, 5, 6, 7)
        first = camera.read(ext.ReadMode.NEXT_FRAME)
        assert first.timing.frame_number == 6
        assert first.chunk_metadata == ext.ChunkMetadata(block_id=15, gain=2.5)
        assert props.chunk_connections[-1] is None
        camera.read()
        props.rejected.add("ChunkData")
        push_buffers(grabber, 9)
        assert camera.read().chunk_metadata == ext.ChunkMetadata()
        assert camera.performance()["estimated_dropped_frames"] == 1
        assert camera.performance()["device_frame_interval_ns"] == 200
        assert camera.frame_pool_stats() == "pool snapshot"

        for error in (ext.FramePoolExhausted("pool exhausted"), RuntimeError("conversion failed")):
            image, = push_buffers(grabber, 10)
            uploader.error = error
            with pytest.raises(type(error), match=str(error)):
                camera.read()
            assert image.released
        uploader.error = None
        push_buffers(grabber, 11)
        assert camera.read().timing.frame_number == 11
        stats = camera.stats()
        assert (stats.dropped_pending_buffers, stats.pool_drops, stats.conversion_failures) == (1, 1, 1)


@pytest.mark.parametrize("lost", [False, True])
def test_waiting_read_is_released_on_stop_or_device_loss(camera_sdk, monkeypatch, lost):
    _, grabber, _ = camera_sdk
    started = Event()
    camera = ext.CameraCapture().open()
    queue = camera._pending
    original_get = queue.get
    errors = []

    def wait(*args, **kwargs):
        started.set()
        return original_get(*args, **kwargs)

    def read():
        try:
            camera.read(timeout=None)
        except Exception as error:
            errors.append(error)

    monkeypatch.setattr(queue, "get", wait)
    thread = Thread(target=read, daemon=True)
    thread.start()
    try:
        assert started.wait(1)
        if lost:
            grabber.lost(grabber)
        else:
            camera.close()
        thread.join(2)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], ext.QueueClosed)
    finally:
        camera.close()


def test_state_requires_object_and_can_skip_nested_selectors(tmp_path):
    props = Properties()
    state = tmp_path / "state.json"
    state.write_text('{"devices":[{"state":{"Gain":8,"TriggerSelector":{"FrameStart":{"TriggerMode":"On"}}}},'
                     '{"state":[1,2]}]}', encoding="utf-8")
    camera_module._apply_json(props, state, 0, True, False)
    assert props.assignments == [("Gain", 8)]
    with pytest.raises(ValueError, match="JSON object"):
        camera_module._apply_json(props, state, 1, True, True)

def test_optional_camera_properties_can_be_unavailable(camera_sdk):
    _, grabber, _ = camera_sdk
    props = grabber.device_property_map
    del props.values["ChunkModeActive"], props.values["DeviceTemperature"]
    with ext.CameraCapture() as camera:
        push_buffers(grabber, 1)
        assert camera.read().chunk_metadata == ext.ChunkMetadata()
        assert camera.performance()["temperature_celsius"] is None


def test_reads_during_reconfiguration_can_retry(camera_sdk, monkeypatch):
    _, grabber, _ = camera_sdk
    setting, resume, reader_started = Event(), Event(), Event()
    props = grabber.device_property_map
    original_set = props.set_value
    errors = []

    def set_value(name, value):
        if name == "Width":
            setting.set()
            if not resume.wait(2):
                raise RuntimeError("Test did not release the SDK setter")
        original_set(name, value)

    def reconfigure():
        try:
            camera.set_property("Width", 4)
        except Exception as error:
            errors.append(error)

    with ext.CameraCapture() as camera:
        def read():
            try:
                camera.read(timeout=None)
            except Exception as error:
                reader_errors.append(error)

        queue = camera._pending
        original_get = queue.get
        reader_errors = []

        def wait(*args, **kwargs):
            reader_started.set()
            return original_get(*args, **kwargs)

        monkeypatch.setattr(props, "set_value", set_value)
        monkeypatch.setattr(queue, "get", wait)
        reader = Thread(target=read, daemon=True)
        reader.start()
        assert reader_started.wait(1)
        thread = Thread(target=reconfigure, daemon=True)
        thread.start()
        try:
            assert setting.wait(1)
            reader.join(1)
            assert len(reader_errors) == 1 and isinstance(reader_errors[0], TimeoutError)
            with pytest.raises(TimeoutError, match="reconfigured"):
                camera.read(timeout=0)
        finally:
            resume.set()
            thread.join(2)
            reader.join(2)
        assert not thread.is_alive()
        assert not errors and camera.is_acquiring


@pytest.mark.parametrize("has_configured_path", [False, True])
def test_gen_tl_initialization_without_registry_value_and_with_process_override(
    monkeypatch, has_configured_path,
):
    import winreg

    class Library:
        initialized = False

        @property
        def core(self):
            raise RuntimeError("not initialized")

        def init(self):
            self.initialized = True

    def missing_registry(*args, **kwargs):
        lookups.append(True)
        raise FileNotFoundError

    library, lookups = Library(), []
    process_env = {"GENICAM_GENTL64_PATH": "configured"} if has_configured_path else {}
    monkeypatch.setattr(camera_module, "os", SimpleNamespace(name="nt", environ=process_env))
    monkeypatch.setattr(camera_module.ic4, "Library", library)
    monkeypatch.setattr(winreg, "OpenKey", missing_registry)
    camera_module._init_ic4()
    assert library.initialized
    assert len(lookups) == (0 if has_configured_path else 1)

def test_failed_uploader_initialization_closes_device(camera_sdk, monkeypatch):
    _, grabber, _ = camera_sdk

    def fail(*args, **kwargs):
        raise RuntimeError("CUDA initialization failed")

    monkeypatch.setattr(camera_module, "CudaUploader", fail)
    camera = ext.CameraCapture()
    with pytest.raises(RuntimeError, match="CUDA initialization failed"):
        camera.open()
    assert grabber.closed and not camera.is_open
    assert camera.stats() == ext.CaptureStats()
    with pytest.raises(ext.QueueClosed, match="no active stream"):
        camera.read(timeout=0)


def test_failed_restart_can_be_retried_after_cleanup(camera_sdk):
    _, grabber, _ = camera_sdk
    with ext.CameraCapture() as camera:
        grabber.fail_setup = True
        with pytest.raises(ic4.IC4Exception, match="stream setup failed"):
            camera.set_property("Width", 4)
        assert not grabber.is_streaming and grabber.lost is None
        camera.stop_acquisition()
        grabber.fail_setup = False
        camera.set_property("Width", 2)
        assert not camera.is_acquiring
        camera.start_acquisition()
        push_buffers(grabber, 1)
        assert camera.read().timing.frame_number == 1


def test_nested_json_without_selected_value_uses_last_applied_entry(tmp_path):
    props = Properties()
    state = tmp_path / "state.json"
    state.write_text('{"devices":[{"state":{"TriggerSelector":{"FrameStart":{"TriggerMode":"Off"}}}}]}',
                     encoding="utf-8")
    camera_module._apply_json(props, state, 0, True, True)
    assert props.assignments == [("TriggerSelector", "FrameStart"), ("TriggerMode", "Off")]

def test_gen_tl_initialization_imports_path_from_machine_registry(monkeypatch):
    from contextlib import nullcontext
    import winreg

    class Library:
        initialized = False

        @property
        def core(self):
            raise RuntimeError("not initialized yet")

        def init(self):
            self.initialized = True

    library = Library()
    process_env = {}
    monkeypatch.setattr(camera_module, "os", SimpleNamespace(name="nt", environ=process_env))
    monkeypatch.setattr(camera_module.ic4, "Library", library)
    monkeypatch.setattr(winreg, "OpenKey", lambda *args: nullcontext("registry-key"))
    monkeypatch.setattr(winreg, "QueryValueEx", lambda key, name: (r"C:\GenTL", winreg.REG_SZ))
    camera_module._init_ic4()
    assert library.initialized
    assert process_env["GENICAM_GENTL64_PATH"] == r"C:\GenTL"


@pytest.mark.parametrize("deferred", [False, True])
def test_external_trigger_arms_before_receiving_any_frame(camera_sdk, monkeypatch, deferred):
    _, grabber, _ = camera_sdk
    props = grabber.device_property_map
    setup = grabber.stream_setup
    settings = [
        ("TriggerSelector", "FrameStart"),
        ("TriggerMode", "On"),
        ("TriggerSource", "Line1"),
        ("TriggerActivation", "RisingEdge"),
    ]

    def verify_setup(sink, setup_option):
        assert props.assignments == settings
        assert setup_option == (
            ic4.StreamSetupOption.DEFER_ACQUISITION_START if deferred else ic4.StreamSetupOption.ACQUISITION_START
        )
        setup(sink, setup_option)

    monkeypatch.setattr(grabber, "stream_setup", verify_setup)
    with ext.CameraCapture(config=ext.CameraConfig(trigger=ext.TriggerMode.HARDWARE, deferred=deferred)) as camera:
        assert camera.is_acquiring == (not deferred)
        if deferred:
            camera.start_acquisition()
        assert camera.is_acquiring
        with pytest.raises(TimeoutError):
            camera.read(timeout=0)
        push_buffers(grabber, 7)  # A simulated external pulse produces a frame.
        assert camera.read(timeout=0).timing.frame_number == 7
        assert not props.commands


def test_external_trigger_applies_gpio_properties_and_custom_values(camera_sdk, tmp_path):
    _, grabber, _ = camera_sdk
    props = grabber.device_property_map
    profile = tmp_path / "camera.json"
    profile.write_text('{"devices":[{"state":{"TriggerMode":"Off","TriggerSource":"Software"}}]}', encoding="utf-8")
    config = ext.CameraConfig(
        trigger="hardware", state_json=profile, trigger_source="Line2", trigger_selector="ExposureStart",
        trigger_activation="FallingEdge", properties={"LineSelector": "Line2", "LineMode": "Input"},
    )
    with ext.CameraCapture(config=config):
        assert props.assignments == [
            ("TriggerMode", "Off"), ("TriggerSource", "Software"),
            ("LineSelector", "Line2"), ("LineMode", "Input"),
            ("TriggerSelector", "ExposureStart"), ("TriggerMode", "On"),
            ("TriggerSource", "Line2"), ("TriggerActivation", "FallingEdge"),
        ]


def test_external_trigger_can_keep_fixed_camera_selector_and_activation(camera_sdk):
    _, grabber, _ = camera_sdk
    props = grabber.device_property_map
    props.rejected.update(("TriggerSelector", "TriggerActivation"))
    config = ext.CameraConfig(trigger=ext.TriggerMode.HARDWARE, trigger_selector=None, trigger_activation=None)
    with ext.CameraCapture(config=config) as camera:
        assert camera.is_acquiring
        assert props.assignments == [("TriggerMode", "On"), ("TriggerSource", "Line1")]


@pytest.mark.parametrize("property_name", ["TriggerSelector", "TriggerMode", "TriggerSource", "TriggerActivation"])
def test_trigger_configuration_failure_rolls_back_before_stream_setup(camera_sdk, property_name):
    _, grabber, _ = camera_sdk
    props = grabber.device_property_map
    props.rejected.add(property_name)
    camera = ext.CameraCapture(config=ext.CameraConfig(trigger=ext.TriggerMode.HARDWARE))
    with pytest.raises(ic4.IC4Exception, match=property_name):
        camera.open()
    assert grabber.closed
    assert not camera.is_open and not grabber.is_streaming
    assert not hasattr(grabber, "sink")
    assert props.values["TriggerSource"] == "Any"
    assert props.values["TriggerMode"] == "Off"


@pytest.mark.parametrize("overrides", [
    {"trigger_source": ""},
    {"trigger_source": "Software"},
    {"trigger_selector": " "},
    {"trigger_activation": ""},
])
def test_external_trigger_rejects_empty_and_software_input(overrides):
    with pytest.raises(ValueError, match="trigger_"):
        ext.CameraConfig(trigger=ext.TriggerMode.HARDWARE, **overrides)


def test_two_camera_group_arms_both_before_external_pulse(camera_sdk, monkeypatch):
    devices, first, _ = camera_sdk
    grabbers = {devices[0].serial: first, devices[1].serial: Grabber()}
    monkeypatch.setattr(camera_module.ic4, "Grabber", lambda device: grabbers[device.serial])
    starts = []

    def record_start(grabber):
        assert all(item.is_streaming for item in grabbers.values())
        starts.append(grabber)
        Grabber.acquisition_start(grabber)

    for grabber in grabbers.values():
        monkeypatch.setattr(grabber, "acquisition_start", lambda grabber=grabber: record_start(grabber))

    ingress, output = ext.FrameQueue(4), ext.FrameQueue(2)
    requests = [
        ext.CameraStartup(
            i, ext.DeviceSelector(serial=device.serial),
            ext.CameraConfig(trigger=ext.TriggerMode.HARDWARE, trigger_source=f"Line{i + 1}"),
            ingress=ingress, open_order=i,
        )
        for i, device in enumerate(devices)
    ]
    with ext.FrameSyncThread(ingress, ext.SyncConfig((0, 1), ext.TimestampSource.DEVICE, group_timeout=1)) as sync:
        sync.register_output(output, ext.OutputConfig((0, 1)))
        with ext.open_camera_group(requests) as group:
            assert starts == list(grabbers.values())
            assert all(camera.is_acquiring for camera in group.cameras.values())
            with pytest.raises(TimeoutError):
                output.get(0)
            for i, grabber in enumerate(grabbers.values()):
                assert grabber.device_property_map.values["TriggerSource"] == f"Line{i + 1}"
                assert not grabber.device_property_map.commands
                push_buffers(grabber, 11)
            frames = output.get(2)
            assert [frames[i].timing.frame_number for i in (0, 1)] == [11, 11]


def test_camera_sample_forwards_hardware_configuration_and_waits_without_software_trigger(monkeypatch):
    from argparse import ArgumentParser
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from samples import common

    parser = ArgumentParser()
    common.add_camera_arguments(parser)
    args = parser.parse_args(["--trigger-mode", "hardware", "--trigger-source", "Line2",
                              "--trigger-selector", "ExposureStart", "--trigger-activation", "FallingEdge"])
    config = common.camera_config(args)
    assert config.trigger == ext.TriggerMode.HARDWARE
    assert (config.trigger_source, config.trigger_selector, config.trigger_activation) == (
        "Line2", "ExposureStart", "FallingEdge",
    )
    args.timeout_ms = 3000
    calls = []
    source = SimpleNamespace(read=lambda mode, timeout: calls.append((mode, timeout)))
    common.read_frame(source, args)
    assert calls == [(ext.ReadMode.LATEST_FRAME, 3)]


@pytest.mark.parametrize(("mode", "settings"), [
    (ext.TriggerMode.FREE_RUN, [("TriggerSelector", "FrameStart"), ("TriggerMode", "Off")]),
    (ext.TriggerMode.SOFTWARE, [
        ("TriggerSelector", "FrameStart"), ("TriggerMode", "On"), ("TriggerSource", "Software"),
    ]),
])
def test_existing_trigger_modes_keep_their_settings(camera_sdk, mode, settings):
    _, grabber, _ = camera_sdk
    with ext.CameraCapture(config=ext.CameraConfig(trigger=mode)) as camera:
        assert camera.is_acquiring
        assert grabber.device_property_map.assignments == settings
        if mode == ext.TriggerMode.SOFTWARE:
            camera.software_trigger()
            assert grabber.device_property_map.commands == ["TriggerSoftware"]
