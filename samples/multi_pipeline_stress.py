"""同期フレームを表示、録画、CUDA と OpenCV の計10出力に同時配送する。"""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Thread
from time import perf_counter, sleep

import torch
from torch.nn import functional as F

import ic4extpy as ic4
from .common import (
    add_camera_arguments, add_sync_arguments, check_capture, nonnegative_int, positive_float, positive_int,
    sample_main, synchronized_sources,
)
from .video import VideoOutput, close_requested, require_opencv, tile_images


@dataclass(frozen=True)
class Pipeline:
    name: str
    cameras: tuple[int, ...]
    operation: str
    latest: bool = False


PIPELINES = (
    Pipeline("pair_display", (0, 1), "display", True),
    Pipeline("id0_display", (0,), "display", True),
    Pipeline("id1_display", (1,), "display", True),
    Pipeline("pair_video", (0, 1), "video"),
    Pipeline("id0_video", (0,), "video"),
    Pipeline("id1_video", (1,), "video"),
    Pipeline("cuda_sobel", (0, 1), "cuda"),
    Pipeline("opencv_canny_id0", (0,), "canny"),
    Pipeline("opencv_sobel_id1", (1,), "sobel"),
    Pipeline("opencv_pair_display", (0, 1), "clahe", True),
)


class CudaSobel:
    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(self.stream):
            horizontal = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=torch.float32)
            self.kernel = torch.stack((horizontal, horizontal.T)).unsqueeze(1)

    def apply(self, frame):
        with torch.cuda.stream(self.stream):
            pixels = frame.tensor
            gray = pixels.float() if pixels.ndim == 2 else (
                (77 * pixels[..., 0].float() + 150 * pixels[..., 1].float() + 29 * pixels[..., 2].float()) / 256
            )
            gradients = F.conv2d(gray[None, None], self.kernel, padding=1)
            return gradients.square().sum(dim=1).sqrt().clamp_(0, 255).to(torch.uint8)[0]


class Consumer:
    def __init__(self, spec, args, cv2):
        self.spec, self.args, self.cv2 = spec, args, cv2
        policy = ic4.QueuePolicy.DROP_OLDEST if spec.latest else ic4.QueuePolicy.DROP_NEWEST
        self.queue = ic4.FrameQueue(1 if spec.latest else args.queue, policy)
        self.preview = ic4.FrameQueue(1)
        self.thread = Thread(target=self._consume, name=spec.name, daemon=True)
        self.processed = self.high_water = 0
        self.error = None
        self.last_sobel = None
        self.cuda_sobel = None

    def _consume(self):
        cv2 = self.cv2
        try:
            with ExitStack() as stack:
                video = None
                if self.spec.operation == "video":
                    filename = self.spec.name.replace("_video", ".avi")
                    video = stack.enter_context(VideoOutput(
                        cv2, self.args.output_dir / filename, self.args.record_fps or self.args.fps or 30,
                    ))
                clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)) if self.spec.operation == "clahe" else None
                while True:
                    self.high_water = max(self.high_water, len(self.queue))
                    try:
                        frames = self.queue.get(latest=self.spec.latest)
                    except ic4.QueueClosed:
                        return
                    self._process(frames, video, clahe)
                    self.processed += 1
                    del frames
        except Exception as error:
            self.error = error.with_traceback(None)

    def _process(self, frames, video, clahe):
        cv2 = self.cv2
        operation = self.spec.operation
        if operation == "cuda":
            if self.cuda_sobel is None:
                self.cuda_sobel = CudaSobel(next(iter(frames.frames.values())).tensor.device)
            self.last_sobel = tuple(self.cuda_sobel.apply(frame) for frame in frames.frames.values())
            self.cuda_sobel.stream.synchronize()
            return
        if operation in ("canny", "sobel"):
            frame = frames[self.spec.cameras[0]].readback(ic4.CpuFormat.GRAY8)
            blurred = cv2.GaussianBlur(frame.data, (5, 5), 0)
            if operation == "canny":
                cv2.Canny(blurred, 50, 150)
            else:
                horizontal = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
                vertical = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
                cv2.convertScaleAbs(cv2.magnitude(horizontal, vertical))
            return

        images = [frame.readback(ic4.CpuFormat.BGR8).data for frame in frames.frames.values()]
        if clahe is not None:
            for index, image in enumerate(images):
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                enhanced = clahe.apply(gray)
                edges = cv2.Canny(enhanced, 50, 150)
                overlay = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                overlay[edges > 0] = (0, 180, 255)
                images[index] = overlay
        if len(images) == 1:
            result = images[0]
        else:
            cell_width, height = images[0].shape[1], images[0].shape[0]
            result = tile_images(cv2, images, cell_width * 2, height)
        if video:
            video.write(result)
        elif not self.args.headless:
            self.preview.put(result)

    def stats(self, output_stats, elapsed):
        return {
            "pipeline": self.spec.name,
            "mode": "latest" if self.spec.latest else "all",
            "processed": self.processed,
            "fps": round(self.processed / elapsed, 2),
            "received": output_stats.emitted,
            "dispatch_drops": output_stats.queue_drops,
            "queue_drops": self.queue.drops,
            "queue_max": self.high_water,
            "error": str(self.error or ""),
        }


def show_windows(cv2, consumers, windows):
    for consumer in consumers:
        if not consumer.spec.latest:
            continue
        name = consumer.spec.name
        try:
            image = consumer.preview.get(timeout=0, latest=True)
        except TimeoutError:
            continue
        if name not in windows:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            windows.add(name)
        cv2.imshow(name, image)
    return bool(windows) and close_requested(cv2, *windows)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_camera_arguments(parser, multiple=True)
    add_sync_arguments(parser)
    parser.set_defaults(pool_max=64)
    parser.add_argument("--duration-sec", type=positive_float, default=10)
    parser.add_argument("--sets", type=nonnegative_int, default=0, help="0 は時間指定のみ")
    parser.add_argument("--report-ms", type=positive_int, default=1000)
    parser.add_argument("--queue", type=positive_int, default=16, help="全フレーム処理の出力キュー容量")
    parser.add_argument("--min-sync-sets", type=positive_int, default=1)
    parser.add_argument("--min-sync-fps", type=positive_float)
    parser.add_argument("--output-dir", type=Path, default=Path("out/stress"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--record-fps", type=positive_float)
    parser.add_argument("--headless", "--no-display-windows", action="store_true")
    args = parser.parse_args(argv)
    if len(args.devices) != 2:
        parser.error("このサンプルはカメラ2台を使用します")
    cv2 = require_opencv()
    consumers = [Consumer(spec, args, cv2) for spec in PIPELINES]
    outputs = {
        item.spec.name: (item.queue, ic4.OutputConfig(item.spec.cameras, priority=10 if item.spec.latest else 0))
        for item in consumers
    }
    windows = set()
    try:
        with synchronized_sources(args, outputs, all_frames=True) as (
            sync, channels, ingress, sources, workers, triggers,
        ):
            for consumer in consumers:
                consumer.thread.start()
            started = perf_counter()
            next_report = started + args.report_ms / 1000
            while (elapsed := perf_counter() - started) < args.duration_sec:
                check_capture(sync, workers, triggers)
                count = sync.stats().completed_sets
                if args.sets and count >= args.sets:
                    break
                if any(item.error for item in consumers):
                    break
                if not args.headless and show_windows(cv2, consumers, windows):
                    break
                now = perf_counter()
                if now >= next_report:
                    print(f"sync={asdict(sync.stats())} "
                          f"processed={dict((item.spec.name, item.processed) for item in consumers)}", flush=True)
                    next_report = now + args.report_ms / 1000
                sleep(0.005)
            elapsed = max(perf_counter() - started, 0.001)
            for channel in channels.values():
                sync.stop_output_supply(channel)
            sync_stats = sync.stats()
            snapshots = {name: sync.output_stats(channel) for name, channel in channels.items()}
            capture = {camera: worker.stats() for camera, worker in workers.items()}
            pools = {camera: source.frame_pool_stats() for camera, source in sources.items()}
            check_capture(sync, workers, triggers)
    finally:
        for consumer in consumers:
            consumer.queue.close()
        for consumer in consumers:
            if consumer.thread.ident is not None:
                consumer.thread.join()
        if not args.headless:
            cv2.destroyAllWindows()

    rows = [item.stats(snapshots[item.spec.name], elapsed) for item in consumers]
    for row in rows:
        print(" ".join(f"{name}={value}" for name, value in row.items()))
    print(f"sync={asdict(sync_stats)} ingress_drops={ingress.drops} capture={capture} pools={pools}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    if any(row["error"] for row in rows):
        return 1
    count = sync_stats.completed_sets
    minimum = max(args.min_sync_sets, args.sets, (args.min_sync_fps or 0) * elapsed)
    all_received = all(row["processed"] and (
        row["mode"] == "latest" or (
            row["processed"] == row["received"] and not row["dispatch_drops"] and not row["queue_drops"]
        )
    ) for row in rows)
    if all_received and count >= minimum and not ingress.drops and all(
        not stats.read_errors and not stats.pool_drops for stats in capture.values()
    ) and all(not pool.exhaustion_drops for pool in pools.values()):
        print("PASS")
        return 0
    print("FAIL")
    return 2


if __name__ == "__main__":
    raise SystemExit(sample_main(main))
