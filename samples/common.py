"""サンプル共通の引数、取得開始、終了処理。"""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import math
import sys
from threading import Event, Thread
from time import perf_counter, sleep

from imagingcontrol4 import IC4Exception

import ic4extpy as ic4


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("正の整数を指定してください")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("0 以上の整数を指定してください")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("正の有限値を指定してください")
    return number


def device_list(value):
    devices = []
    for field in value.split(","):
        field = field.strip()
        if field.isdecimal():
            devices.append(ic4.DeviceSelector(index=int(field)))
        elif field.startswith("serial:") and field[7:]:
            devices.append(ic4.DeviceSelector(serial=field[7:]))
        else:
            raise argparse.ArgumentTypeError("0,1 または serial:番号,serial:番号 の形式で指定してください")
    if len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("同じカメラを複数回指定しています")
    return tuple(devices)


def add_camera_arguments(parser, *, multiple=False, external=True):
    if multiple:
        parser.add_argument("--devices", type=device_list, default="0,1", help="カンマ区切りのカメラ指定")
        parser.add_argument("--camera-setup-delay-ms", type=nonnegative_int, default=0)
        parser.add_argument("--camera-open-retries", type=positive_int, default=1)
        parser.add_argument("--camera-retry-delay-ms", type=nonnegative_int, default=1000)
    else:
        selectors = parser.add_mutually_exclusive_group()
        selectors.add_argument("--device-index", type=nonnegative_int, default=0)
        selectors.add_argument("--serial")
        selectors.add_argument("--unique-name")
    parser.add_argument("--synthetic", action="store_true", help="カメラなしで合成画像を使用")
    parser.add_argument("--width", type=positive_int)
    parser.add_argument("--height", type=positive_int)
    parser.add_argument("--offset-x", type=nonnegative_int)
    parser.add_argument("--offset-y", type=nonnegative_int)
    parser.add_argument("--fps", type=positive_float)
    parser.add_argument("--format", type=ic4.PixelFormat, choices=list(ic4.PixelFormat))
    parser.add_argument("--output", type=ic4.OutputFormat, choices=list(ic4.OutputFormat), default=ic4.OutputFormat.RGBA8)
    parser.add_argument("--ic4-json")
    parser.add_argument("--json-device-index", type=nonnegative_int, default=0)
    if multiple:
        for index in (0, 1):
            parser.add_argument(f"--ic4-json{index}")
            parser.add_argument(f"--json-device-index{index}", type=nonnegative_int)
    parser.add_argument("--pool-max", type=positive_int, default=32)
    parser.add_argument("--pinned-upload", action="store_true")
    parser.add_argument("--trigger-mode", choices=("none", "software", "hardware") if external else ("none", "software"),
                        default="none")
    if external:
        parser.add_argument("--trigger-source", default="Line1")
        parser.add_argument("--trigger-activation", default="RisingEdge")


def add_sync_arguments(parser, *, allow_frame_number=False):
    if allow_frame_number:
        parser.add_argument("--sync-policy", choices=("timestamp", "frame-number"), default="timestamp")
    parser.add_argument("--timestamp-source", choices=("auto", "host", "device"), default="host")
    parser.add_argument("--max-timestamp-diff-ns", type=positive_int, default=20_000_000)
    parser.add_argument("--input-queue", type=positive_int, default=32)
    parser.add_argument("--group-timeout-ms", type=positive_int, default=150)


def camera_config(args, index=0):
    json_path = getattr(args, f"ic4_json{index}", None) or args.ic4_json
    json_index = getattr(args, f"json_device_index{index}", None)
    properties = {}
    if args.trigger_mode == "hardware":
        properties.update(TriggerMode="On", TriggerSource=args.trigger_source,
                          TriggerActivation=args.trigger_activation)
    return ic4.CameraConfig(
        width=args.width, height=args.height, offset_x=args.offset_x, offset_y=args.offset_y,
        fps=args.fps, pixel_format=args.format, output_format=args.output, state_json=json_path,
        state_device_index=args.json_device_index if json_index is None else json_index,
        trigger=ic4.TriggerMode.SOFTWARE if args.trigger_mode == "software" else ic4.TriggerMode.FREE_RUN,
        properties=properties,
        pool=ic4.FramePoolConfig(max_frames=args.pool_max, pinned_upload=args.pinned_upload),
    )


def synthetic_config(args, camera_id=0):
    if args.output != ic4.OutputFormat.RGBA8 or args.trigger_mode != "none":
        raise ValueError("合成画像には RGBA8 と --trigger-mode none を指定してください")
    return ic4.SyntheticConfig(
        width=args.width or 640, height=args.height or 480, fps=args.fps or 30, seed=1 + camera_id,
        device_timestamp_offset_ns=camera_id, pool=ic4.FramePoolConfig(max_frames=args.pool_max),
    )


@contextmanager
def single_source(args):
    if args.synthetic:
        with ic4.SyntheticFrameSource(synthetic_config(args)) as source:
            yield source
    else:
        selector = ic4.DeviceSelector(serial=args.serial, unique_name=args.unique_name, index=args.device_index)
        with ic4.CameraCapture(selector, camera_config(args)) as source:
            yield source


def read_frame(source, args, mode=ic4.ReadMode.LATEST_FRAME):
    if args.trigger_mode == "software":
        source.software_trigger()
    return source.read(mode, timeout=args.timeout_ms / 1000)


class _FrameNumberIngress:
    """旧サンプル用に、同期キーだけをフレーム番号に置き換える。"""

    def __init__(self, queue):
        self.queue = queue

    @property
    def closed(self):
        return self.queue.closed

    def put(self, item):
        frame = item.frame
        key = (frame.timing.frame_number + 1) * 2
        timing = replace(frame.timing, device_timestamp_ns=key)
        return self.queue.put(ic4.IndexedFrame(item.camera_id, replace(frame, timing=timing)))


@contextmanager
def _software_triggers(cameras, fps):
    stop = Event()
    errors = []
    period = 1 / fps

    def trigger():
        next_pulse = perf_counter()
        try:
            while not stop.wait(max(0, next_pulse - perf_counter())):
                for camera in cameras:
                    camera.software_trigger()
                next_pulse = max(next_pulse + period, perf_counter())
        except Exception as error:
            errors.append(error)

    thread = Thread(target=trigger, name="sample software trigger", daemon=True)
    thread.start()
    try:
        yield errors
    finally:
        stop.set()
        thread.join()


@contextmanager
def synchronized_sources(args, outputs, *, all_frames=False):
    """outputs は (キュー, OutputConfig) の辞書。出力を閉じてから取得を停止する。"""
    ids = tuple(range(len(args.devices)))
    ingress = ic4.FrameQueue(args.input_queue)
    number_mode = getattr(args, "sync_policy", "") == "frame-number"
    timestamps = {"host": ic4.TimestampSource.HOST_RECEIVED, "auto": ic4.TimestampSource.AUTO,
                  "device": ic4.TimestampSource.DEVICE}
    timestamp_source = ic4.TimestampSource.DEVICE if number_mode or args.synthetic else timestamps[args.timestamp_source]
    sync_config = ic4.SyncConfig(
        ids, timestamp_source, max_timestamp_diff_ns=1 if number_mode else args.max_timestamp_diff_ns,
        group_timeout=args.group_timeout_ms / 1000,
    )
    destination = _FrameNumberIngress(ingress) if number_mode else ingress
    mode = ic4.ReadMode.NEXT_FRAME if all_frames else ic4.ReadMode.LATEST_FRAME
    with ExitStack() as stack:
        sync = stack.enter_context(ic4.FrameSyncThread(ingress, sync_config))
        channels = {name: sync.register_output(queue, config) for name, (queue, config) in outputs.items()}
        trigger_errors = []
        if args.synthetic:
            sources, workers = {}, {}
            for camera_id in ids:
                source = stack.enter_context(ic4.SyntheticFrameSource(synthetic_config(args, camera_id)))
                worker = ic4.CameraCaptureThread(camera_id, source, destination, mode=mode).start()
                stack.callback(worker.stop)
                sources[camera_id], workers[camera_id] = source, worker
        else:
            requests = [
                ic4.CameraStartup(camera_id, selector, camera_config(args, camera_id), destination,
                                  open_order=camera_id, read_mode=mode)
                for camera_id, selector in enumerate(args.devices)
            ]
            for attempt in range(args.camera_open_retries):
                try:
                    group = ic4.open_camera_group(requests, inter_camera_open_delay=args.camera_setup_delay_ms / 1000)
                    break
                except Exception:
                    if attempt + 1 == args.camera_open_retries:
                        raise
                    sleep(args.camera_retry_delay_ms / 1000)
            stack.enter_context(group)
            sources, workers = group.cameras, group.workers
            if args.trigger_mode == "software":
                trigger_errors = stack.enter_context(_software_triggers(tuple(sources.values()), args.fps or 15))
            elif args.trigger_mode == "hardware":
                print("取得準備完了。外部トリガーを開始してください。", flush=True)

        try:
            yield sync, channels, ingress, sources, workers, trigger_errors
        finally:
            for channel in channels.values():
                sync.stop_output_supply(channel)
                sync.close_output_channel(channel)


def check_capture(sync, workers, trigger_errors):
    errors = [sync.last_error, *(worker.last_error for worker in workers.values()), *trigger_errors]
    if failure := next((error for error in errors if error is not None), None):
        raise RuntimeError(f"取得または同期に失敗しました。{failure}") from failure


def sample_main(main):
    try:
        return main()
    except KeyboardInterrupt:
        return 130
    except (IC4Exception, OSError, LookupError, RuntimeError, ValueError) as error:
        print(f"エラー {error}", file=sys.stderr)
        return 1
