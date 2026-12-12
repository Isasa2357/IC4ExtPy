"""Public configuration and value types for the IC4 camera pipeline."""

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from math import isfinite
from pathlib import Path
from typing import Mapping


class PixelFormat(StrEnum):
    MONO8 = "Mono8"
    BAYER_RG8 = "BayerRG8"
    BAYER_GR8 = "BayerGR8"
    BAYER_GB8 = "BayerGB8"
    BAYER_BG8 = "BayerBG8"
    BGR8 = "BGR8"
    BGRA8 = "BGRa8"


class OutputFormat(StrEnum):
    R8 = "R8"
    RGBA8 = "RGBA8"


class CpuFormat(StrEnum):
    GRAY8 = "Gray8"
    RGBA8 = "RGBA8"
    RGB8 = "RGB8"
    BGR8 = "BGR8"


class ReadMode(StrEnum):
    LATEST_FRAME = "latest"
    NEXT_FRAME = "next"


class TriggerMode(StrEnum):
    FREE_RUN = "free_run"
    SOFTWARE = "software"
    HARDWARE = "hardware"


class TimestampSource(StrEnum):
    AUTO = "auto"
    HOST_RECEIVED = "host_received"
    DEVICE = "device"


class QueuePolicy(StrEnum):
    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"


class SyntheticPattern(IntEnum):
    HASH_NOISE = 0
    GRADIENT = 1
    CHECKERBOARD = 2
    FRAME_COUNTER_BARS = 3


@dataclass(frozen=True, slots=True)
class Device:
    model_name: str
    serial: str
    unique_name: str


@dataclass(frozen=True, slots=True)
class DeviceSelector:
    serial: str | None = None
    unique_name: str | None = None
    index: int | None = None


@dataclass(frozen=True, slots=True)
class FramePoolConfig:
    max_frames: int = 32
    upload_slots: int = 4
    wait_timeout: float = 0.0
    pinned_upload: bool = False

    def __post_init__(self):
        if min(self.max_frames, self.upload_slots) < 1:
            raise ValueError("Frame pool and upload capacities must be positive")
        if not isfinite(self.wait_timeout) or self.wait_timeout < 0:
            raise ValueError("Frame pool wait time must be finite and nonnegative")


type PropertyValue = bool | int | float | str


@dataclass(frozen=True, slots=True)
class CameraConfig:
    pixel_format: PixelFormat | None = None
    output_format: OutputFormat = OutputFormat.RGBA8
    width: int | None = None
    height: int | None = None
    offset_x: int | None = None
    offset_y: int | None = None
    fps: float | None = None
    trigger: TriggerMode = TriggerMode.FREE_RUN
    deferred: bool = False
    pending_buffers: int = 4
    pending_policy: QueuePolicy = QueuePolicy.DROP_OLDEST
    chunk_metadata: bool = True
    state_json: Path | str | None = None
    state_device_index: int = 0
    state_strict: bool = False
    state_nested_selectors: bool = True
    properties: Mapping[str, PropertyValue] = field(default_factory=dict)
    device: str = "cuda"
    pool: FramePoolConfig = field(default_factory=FramePoolConfig)
    trigger_source: str = "Line1"
    trigger_activation: str | None = "RisingEdge"
    trigger_selector: str | None = "FrameStart"

    def __post_init__(self):
        object.__setattr__(self, "trigger", TriggerMode(self.trigger))
        if self.trigger == TriggerMode.HARDWARE:
            if not self.trigger_source.strip() or self.trigger_source.strip().casefold() == "software":
                raise ValueError("Hardware trigger_source must name an external input")
            for name in ("trigger_activation", "trigger_selector"):
                value = getattr(self, name)
                if value is not None and not value.strip():
                    raise ValueError(f"{name} must be nonempty or None")
        if self.pending_buffers < 1 or self.state_device_index < 0:
            raise ValueError("Invalid pending buffer count or JSON device index")
        if any(value is not None and value <= 0 for value in (self.width, self.height)):
            raise ValueError("ROI dimensions must be positive")
        if any(value is not None and value < 0 for value in (self.offset_x, self.offset_y)):
            raise ValueError("ROI offsets must be nonnegative")
        if self.fps is not None and (not isfinite(self.fps) or self.fps <= 0):
            raise ValueError("FPS must be finite and positive")
        if self.output_format == OutputFormat.R8 and self.pixel_format not in (None, PixelFormat.MONO8):
            raise ValueError("R8 output requires a Mono8 stream")


@dataclass(frozen=True, slots=True)
class FrameTiming:
    frame_number: int
    device_timestamp_ns: int
    host_received_ns: int


@dataclass(frozen=True, slots=True)
class ChunkMetadata:
    block_id: int | None = None
    exposure_time_us: float | None = None
    gain: float | None = None
    imx174_frame_id: int | None = None
    imx174_frame_set: int | None = None
    multi_frame_set_id: int | None = None
    multi_frame_set_frame_id: int | None = None


@dataclass(frozen=True, slots=True)
class FrameFormat:
    width: int
    height: int
    input_format: PixelFormat | str
    output_format: OutputFormat
    input_row_pitch: int
    device_format: str | None = None


@dataclass(frozen=True, slots=True)
class CaptureStats:
    received_buffers: int = 0
    dropped_pending_buffers: int = 0
    read_frames: int = 0
    read_timeouts: int = 0
    conversion_failures: int = 0
    pool_drops: int = 0


@dataclass(frozen=True, slots=True)
class FramePoolStats:
    in_use: int
    high_water: int
    exhaustion_drops: int
    max_frames: int


@dataclass(frozen=True, slots=True)
class SyntheticConfig:
    width: int = 640
    height: int = 480
    fps: float = 60.0
    pattern: SyntheticPattern = SyntheticPattern.HASH_NOISE
    seed: int = 1
    first_frame_number: int = 1
    device_timestamp_origin_ns: int = 1_000_000_000
    device_timestamp_offset_ns: int = 0
    frame_limit: int = 0
    device: str = "cuda"
    pool: FramePoolConfig = field(default_factory=FramePoolConfig)

    def __post_init__(self):
        if (
            min(self.width, self.height, self.first_frame_number) < 1
            or not isfinite(self.fps)
            or not 0 < self.fps <= 1_000_000_000
            or self.frame_limit < 0
            or self.device_timestamp_origin_ns + self.device_timestamp_offset_ns <= 0
        ):
            raise ValueError("Invalid synthetic frame configuration")
