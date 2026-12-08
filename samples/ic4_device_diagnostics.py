"""IC4 SDK でデバイス識別情報、GenICam プロパティ、ストリームを確認する。"""

from argparse import ArgumentParser
from threading import Event
from time import sleep

import imagingcontrol4 as sdk

import ic4extpy as ic4
from .common import nonnegative_int, positive_int, sample_main


PROPERTIES = (
    "Width", "Height", "PixelFormat", "AcquisitionFrameRate", "PayloadSize",
    "DeviceStreamChannelCount", "DeviceStreamChannelPacketSize", "DeviceLinkThroughputLimit",
    "DeviceLinkThroughputLimitMode", "DeviceTLType",
)


class _Probe(sdk.QueueSinkListener):
    def __init__(self):
        self.received = Event()
        self.image = None

    def sink_connected(self, sink, image_type, min_buffers_required):
        sink.alloc_and_queue_buffers(min_buffers_required + 2)
        return True

    def frames_queued(self, sink):
        while (buffer := sink.try_pop_output_buffer()) is not None:
            try:
                if self.image is None:
                    self.image = buffer.image_type
                    self.received.set()
            finally:
                buffer.release()


def _info(read):
    try:
        return read()
    except sdk.IC4Exception as error:
        return f"取得不可 ({error})"


def print_devices(devices):
    for index, device in enumerate(devices):
        transport = device.interface
        fields = {
            "model": device.model_name, "serial": device.serial, "unique_name": device.unique_name,
            "version": _info(lambda: device.version), "user_id": _info(lambda: device.user_id),
            "interface": _info(lambda: transport.display_name),
            "transport": _info(lambda: transport.transport_layer_name),
            "transport_version": _info(lambda: transport.transport_layer_version),
            "transport_type": _info(lambda: transport.transport_layer_type.name),
        }
        print(f"[{index}] " + " ".join(f"{key}={value}" for key, value in fields.items()))
    if not devices:
        print("IC4 カメラが見つかりません")


def probe(device, args):
    grabber = sdk.Grabber(device)
    try:
        props = grabber.device_property_map
        print(f"deviceOpen=success serial={device.serial}")
        if args.load_default_userset:
            try:
                props.set_value("UserSetSelector", "Default")
                props.execute_command("UserSetLoad")
            except sdk.IC4Exception as error:
                print(f"Default UserSet のロードに失敗しました。{error}")
                return 3
            sleep(0.5)
            print("Default UserSet を読み込みました")
        payload_ok = False
        for name in PROPERTIES:
            try:
                value = props.get_value_str(name)
            except sdk.IC4Exception as error:
                print(f"{name}=取得不可 ({error})")
            else:
                print(f"{name}={value}")
                if name == "PayloadSize":
                    payload_ok = True
        if not payload_ok:
            return 2
        if args.probe_stream:
            listener = _Probe()
            sink = sdk.QueueSink(listener)
            try:
                grabber.stream_setup(sink)
                if not listener.received.wait(args.stream_wait_ms / 1000):
                    print("streamSetup 後にフレームを受信できませんでした")
                    return 4
                image = listener.image
                print(f"streamSetup=success first_frame={image.width}x{image.height} "
                      f"format={image.pixel_format.name}")
            except sdk.IC4Exception as error:
                print(f"streamSetup に失敗しました。{error}")
                return 4
        return 0
    finally:
        if grabber.is_streaming:
            grabber.stream_stop()
        grabber.device_close()


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument("--device-index", type=nonnegative_int)
    selectors.add_argument("--serial")
    parser.add_argument("--load-default-userset", action="store_true", help="現在のカメラ設定を Default に切り替える")
    parser.add_argument("--probe-stream", action="store_true")
    parser.add_argument("--stream-wait-ms", type=positive_int, default=3000)
    args = parser.parse_args(argv)
    ic4.list_devices()  # IC4 SDK と GenTL パスを初期化する。
    devices = tuple(sdk.DeviceEnum.devices())
    if args.serial is not None:
        selected = next((device for device in devices if device.serial == args.serial), None)
    elif args.device_index is not None or args.probe_stream or args.load_default_userset:
        index = args.device_index or 0
        selected = devices[index] if index < len(devices) else None
    else:
        print_devices(devices)
        return 0
    if selected is None:
        raise LookupError("指定された IC4 カメラが見つかりません")
    return probe(selected, args)


if __name__ == "__main__":
    raise SystemExit(sample_main(main))
