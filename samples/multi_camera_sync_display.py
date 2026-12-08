"""同期フレームをグリッド表示し、同じ合成画像を動画へ保存する。"""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import asdict
from time import perf_counter

import ic4extpy as ic4
from .common import (
    add_camera_arguments, add_sync_arguments, check_capture, positive_int, sample_main, synchronized_sources,
)
from .video import MotionAnalysis, VideoOutput, add_display_arguments, close_requested, require_opencv, tile_images


def display_main(argv=None, *, analyze=False):
    description = "同期画像の輝度と動領域を表示・録画する。" if analyze else __doc__
    parser = ArgumentParser(description=description)
    add_camera_arguments(parser, multiple=True)
    add_sync_arguments(parser, allow_frame_number=not analyze)
    add_display_arguments(parser)
    if analyze:
        parser.add_argument("--motion-threshold", type=positive_int, default=24)
        parser.add_argument("--min-motion-area", type=positive_int, default=400)
    args = parser.parse_args(argv)
    cv2 = require_opencv()
    cameras = tuple(range(len(args.devices)))
    queue = ic4.FrameQueue(2)
    outputs = {"display": (queue, ic4.OutputConfig(cameras))}
    title = "IC4ExtPy Analysis" if analyze else "IC4ExtPy Sync"
    analysis = {camera_id: MotionAnalysis() for camera_id in cameras} if analyze else {}
    with ExitStack() as stack:
        writer = (
            stack.enter_context(VideoOutput(
                cv2, args.record, args.record_fps or args.fps or 30, args.record_codec, args.record_bitrate,
            ))
            if args.record else None
        )
        if not args.headless:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            stack.callback(cv2.destroyAllWindows)
        sync, _, _, _, workers, triggers = stack.enter_context(synchronized_sources(args, outputs))
        deadline = perf_counter() + args.timeout_ms / 1000
        count = 0
        while not args.sets or count < args.sets:
            check_capture(sync, workers, triggers)
            try:
                frames = queue.get(timeout=0.05, latest=True)
            except TimeoutError:
                if perf_counter() >= deadline:
                    raise TimeoutError("同期セットを取得できませんでした")
            else:
                images = []
                for camera_id, frame in frames.frames.items():
                    image = frame.readback(ic4.CpuFormat.BGR8).data
                    if analyze:
                        image = analysis[camera_id].annotate(
                            cv2, image, camera_id, frame.timing.frame_number, args.motion_threshold, args.min_motion_area,
                        )
                    images.append(image)
                del frames, frame
                canvas = tile_images(cv2, images, args.canvas_width, args.canvas_height)
                if writer:
                    writer.write(canvas)
                if not args.headless:
                    cv2.imshow(title, canvas)
                count += 1
                deadline = perf_counter() + args.timeout_ms / 1000
            if not args.headless and close_requested(cv2, title):
                break
        print(f"sets={count} display_drops={queue.drops} sync={asdict(sync.stats())}")
        for camera_id, worker in workers.items():
            print(f"camera{camera_id} {asdict(worker.stats())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(sample_main(display_main))
