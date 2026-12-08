"""カメラの CUDA テンソルから YOLO で物体を検出し、矩形とクラス名を表示する。"""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import ic4extpy as ic4
from .common import add_camera_arguments, nonnegative_int, positive_float, positive_int, read_frame, sample_main, single_source
from .video import VideoOutput, close_requested, require_opencv


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    def original_box(self, coordinates):
        x0, y0, x1, y1 = coordinates
        sx, sy = self.width / self.resized_width, self.height / self.resized_height
        return (
            min(self.width - 1, max(0, (x0 - self.left) * sx)),
            min(self.height - 1, max(0, (y0 - self.top) * sy)),
            min(self.width - 1, max(0, (x1 - self.left) * sx)),
            min(self.height - 1, max(0, (y1 - self.top) * sy)),
        )


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]


def prepare_tensor(pixels, size):
    height, width = pixels.shape[:2]
    scale = min(size / width, size / height)
    scaled_width, scaled_height = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - scaled_width) // 2, (size - scaled_height) // 2
    rgb = pixels[..., :3].permute(2, 0, 1) if pixels.ndim == 3 else pixels.expand(3, height, width)
    batch = rgb[None].float().div_(255)
    if (scaled_height, scaled_width) != (height, width):
        batch = F.interpolate(batch, size=(scaled_height, scaled_width), mode="bilinear", align_corners=False)
    batch = F.pad(batch, (left, size - scaled_width - left, top, size - scaled_height - top), value=114 / 255)
    return batch.contiguous(), Letterbox(width, height, scaled_width, scaled_height, left, top)


class Detector:
    def __init__(self, weights, size, confidence):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("YOLO サンプルは uv run --extra yolo で実行してください") from error
        self.model = YOLO(weights)
        if self.model.task != "detect":
            raise ValueError("物体検出用の YOLO モデルを指定してください")
        self.size, self.confidence = size, confidence

    def predict(self, pixels):
        batch, geometry = prepare_tensor(pixels, self.size)
        prediction = self.model.predict(
            source=batch, device=str(batch.device), imgsz=self.size, conf=self.confidence, verbose=False,
        )[0]
        boxes = prediction.boxes
        if boxes is None or not len(boxes):
            return []
        rows = torch.cat((boxes.xyxy, boxes.conf[:, None], boxes.cls[:, None]), dim=1).cpu().tolist()
        results = []
        for x0, y0, x1, y1, confidence, class_id in rows:
            coords = geometry.original_box((x0, y0, x1, y1))
            if coords[2] > coords[0] and coords[3] > coords[1]:
                results.append(Detection(int(class_id), prediction.names[int(class_id)], confidence, coords))
        return results


def annotate(cv2, image, detections):
    canvas = image.copy()
    for detection in detections:
        x0, y0, x1, y1 = map(round, detection.xyxy)
        label = f"{detection.label} {detection.confidence:.2f}"
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 200, 255), 2)
        cv2.putText(canvas, label, (x0, max(12, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 200, 255), 1, cv2.LINE_AA)
    return canvas


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_camera_arguments(parser, external=False)
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics のモデル名、またはローカルの検出用重み")
    parser.add_argument("--imgsz", type=positive_int, default=640)
    parser.add_argument("--confidence", type=positive_float, default=0.25)
    parser.add_argument("--frames", type=nonnegative_int, default=0, help="0 は終了操作まで取得")
    parser.add_argument("--timeout-ms", type=positive_int, default=3000)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--jsonl", type=Path, help="フレームごとの検出結果を JSON Lines で保存")
    parser.add_argument("--record", type=Path, help="検出枠を描画した動画を保存。H.264 MP4 は --extra display も必要")
    parser.add_argument("--record-fps", type=positive_float)
    args = parser.parse_args(argv)
    if args.imgsz % 32:
        parser.error("--imgsz は32の倍数で指定してください")
    if args.confidence > 1:
        parser.error("--confidence は0より大きく1以下で指定してください")
    detector = Detector(args.model, args.imgsz, args.confidence)
    cv2 = require_opencv() if not args.headless or args.record else None
    title = "IC4ExtPy YOLO"
    with ExitStack() as stack:
        writer = stack.enter_context(VideoOutput(cv2, args.record, args.record_fps or args.fps or 30)) if args.record else None
        if not args.headless:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            stack.callback(cv2.destroyAllWindows)
        log = None
        if args.jsonl:
            args.jsonl.parent.mkdir(parents=True, exist_ok=True)
            log = stack.enter_context(args.jsonl.open("w", encoding="utf-8"))
        source = stack.enter_context(single_source(args))
        index = 0
        while not args.frames or index < args.frames:
            frame = read_frame(source, args)
            detections = detector.predict(frame.tensor)
            result = {
                "frame_number": frame.timing.frame_number, "device_timestamp_ns": frame.timing.device_timestamp_ns,
                "width": frame.format.width, "height": frame.format.height,
                "detections": [asdict(item) for item in detections],
            }
            if log is not None:
                print(json.dumps(result, ensure_ascii=False), file=log, flush=True)
            print(f"frame={result['frame_number']} detected={len(detections)} "
                  f"classes={','.join(item.label for item in detections)}", flush=True)
            if writer or not args.headless:
                canvas = annotate(cv2, frame.readback(ic4.CpuFormat.BGR8).data, detections)
                if writer:
                    writer.write(canvas)
                if not args.headless:
                    cv2.imshow(title, canvas)
                    if close_requested(cv2, title):
                        break
            del frame
            index += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(sample_main(main))
