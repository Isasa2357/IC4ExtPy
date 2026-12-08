"""フレーム番号、時刻、画像形式、GPU 準備状態を表示する。"""

from argparse import ArgumentParser
from dataclasses import asdict

from .common import add_camera_arguments, nonnegative_int, positive_int, read_frame, sample_main, single_source


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_camera_arguments(parser)
    parser.add_argument("--frames", type=nonnegative_int, default=300, help="0 は中断まで取得")
    parser.add_argument("--timeout-ms", type=positive_int, default=2000)
    args = parser.parse_args(argv)
    with single_source(args) as source:
        count = 0
        while args.frames == 0 or count < args.frames:
            frame = read_frame(source, args)
            if not frame.wait_ready(args.timeout_ms / 1000):
                raise TimeoutError("CUDA フレームの準備がタイムアウトしました")
            size = f"{frame.format.width}x{frame.format.height}"
            chunk = {name: value for name, value in asdict(frame.chunk_metadata).items() if value is not None}
            print(f"frame={frame.timing.frame_number} device_ns={frame.timing.device_timestamp_ns} "
                  f"host_ns={frame.timing.host_received_ns} size={size} "
                  f"input={frame.format.input_format} output={frame.format.output_format} ready={frame.ready} "
                  f"chunk={chunk}", flush=True)
            count += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(sample_main(main))
