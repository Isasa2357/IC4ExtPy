"""同期したペアとカメラ別出力を受け取り、時刻差と取得統計を表示する。"""

from argparse import ArgumentParser
from dataclasses import asdict
from time import perf_counter

import ic4extpy as ic4
from .common import (
    add_camera_arguments, add_sync_arguments, check_capture, nonnegative_int, positive_float, positive_int,
    sample_main, synchronized_sources,
)


def drain(queue):
    count = 0
    while True:
        try:
            queue.get(0)
        except TimeoutError:
            return count
        count += 1


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_camera_arguments(parser, multiple=True)
    add_sync_arguments(parser)
    parser.add_argument("--duration-sec", type=positive_float, default=10)
    parser.add_argument("--report-ms", type=positive_int, default=1000)
    parser.add_argument("--sets", type=nonnegative_int, default=0, help="0 は時間指定のみ")
    parser.add_argument("--output-queue", type=positive_int, default=16)
    parser.add_argument("--single-output-fps", type=positive_float, default=30)
    args = parser.parse_args(argv)
    if len(args.devices) != 2:
        parser.error("このサンプルはカメラ2台を使用します")
    pair, first, second = (ic4.FrameQueue(args.output_queue) for _ in range(3))
    outputs = {
        "pair": (pair, ic4.OutputConfig((0, 1), priority=100)),
        "camera0": (first, ic4.OutputConfig((0,), args.single_output_fps, priority=50)),
        "camera1": (second, ic4.OutputConfig((1,), args.single_output_fps, priority=50)),
    }
    with synchronized_sources(args, outputs) as (sync, channels, _, sources, workers, trigger_errors):
        start = perf_counter()
        report = start + args.report_ms / 1000
        paired = first_count = second_count = max_delta = 0
        while (remaining := args.duration_sec - (perf_counter() - start)) > 0:
            check_capture(sync, workers, trigger_errors)
            try:
                frames = pair.get(min(remaining, 0.1))
            except TimeoutError:
                pass
            else:
                times = [frame.timing for frame in frames.frames.values()]
                use_device = args.synthetic or (
                    args.timestamp_source != "host" and all(t.device_timestamp_ns for t in times)
                )
                stamps = [t.device_timestamp_ns if use_device else t.host_received_ns for t in times]
                max_delta = max(max_delta, abs(stamps[0] - stamps[1]))
                paired += 1
                del frames
            first_count += drain(first)
            second_count += drain(second)
            now = perf_counter()
            if now >= report:
                print(f"pairs={paired} camera0={first_count} camera1={second_count} "
                      f"pair_fps={paired / (now - start):.2f} max_delta_us={max_delta / 1000:.2f}", flush=True)
                report = now + args.report_ms / 1000
            if args.sets and paired >= args.sets:
                break
        check_capture(sync, workers, trigger_errors)
        for name, channel in channels.items():
            print(f"{name} {asdict(sync.output_stats(channel))}")
        for camera_id, worker in workers.items():
            print(f"camera{camera_id} {asdict(worker.stats())} pool={sources[camera_id].frame_pool_stats()}")
        print(f"pairs={paired} camera0={first_count} camera1={second_count} "
              f"max_delta_us={max_delta / 1000:.2f} sync={asdict(sync.stats())}")
        if not paired or (args.sets and paired < args.sets):
            raise TimeoutError("指定時間内に必要な同期セットが揃いませんでした")
    return 0


if __name__ == "__main__":
    raise SystemExit(sample_main(main))
