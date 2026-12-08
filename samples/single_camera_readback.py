"""CUDA フレームを CPU に読み戻し、最後のフレームを PGM または PPM に保存する。"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import ic4extpy as ic4
from .common import add_camera_arguments, positive_int, read_frame, sample_main, single_source


def save_netpbm(frame, path):
    pixels = frame.data
    if frame.format == ic4.CpuFormat.GRAY8:
        magic = "P5"
    else:
        magic = "P6"
        if frame.format == ic4.CpuFormat.BGR8:
            pixels = pixels[..., ::-1]
        else:
            pixels = pixels[..., :3]
    with path.open("wb") as file:
        file.write(f"{magic}\n{frame.width} {frame.height}\n255\n".encode("ascii"))
        file.write(np.ascontiguousarray(pixels).tobytes())


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_camera_arguments(parser)
    parser.add_argument("--frames", type=positive_int, default=1)
    parser.add_argument("--timeout-ms", type=positive_int, default=5000)
    parser.add_argument("--cpu-format", type=ic4.CpuFormat, choices=list(ic4.CpuFormat), default=ic4.CpuFormat.BGR8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    path = args.out or Path("frame.pgm" if args.cpu_format == ic4.CpuFormat.GRAY8 else "frame.ppm")
    with single_source(args) as source:
        for index in range(args.frames):
            mode = ic4.ReadMode.NEXT_FRAME if index else ic4.ReadMode.LATEST_FRAME
            frame = read_frame(source, args, mode)
        if not frame.wait_ready(args.timeout_ms / 1000):
            raise TimeoutError("CUDA フレームの準備がタイムアウトしました")
        cpu_frame = frame.readback(args.cpu_format)
        save_netpbm(cpu_frame, path)
        print(f"saved={path} frame={cpu_frame.timing.frame_number} timestamp_ns={cpu_frame.timing.device_timestamp_ns} "
              f"size={cpu_frame.width}x{cpu_frame.height} format={cpu_frame.format} "
              f"pool={source.frame_pool_stats()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(sample_main(main))
