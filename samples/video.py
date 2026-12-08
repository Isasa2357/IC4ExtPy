"""OpenCV で表示・録画するサンプル内の共通処理。"""

from dataclasses import dataclass
from math import ceil, sqrt
from pathlib import Path

import numpy as np

from .common import nonnegative_int, positive_float, positive_int


def require_opencv():
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("表示・録画サンプルは uv run --extra display で実行してください") from error
    return cv2


def add_display_arguments(parser):
    parser.add_argument("--headless", "--no-display-windows", action="store_true")
    parser.add_argument("--canvas-width", type=positive_int, default=1280)
    parser.add_argument("--canvas-height", type=positive_int, default=720)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--record-fps", type=positive_float)
    parser.add_argument("--record-codec", help="例 h264, mp4v, MJPG")
    parser.add_argument("--record-bitrate", type=positive_int, help="H.264 のビットレート (bit/s)")
    parser.add_argument("--sets", type=nonnegative_int, default=0, help="0 は終了操作まで表示")
    parser.add_argument("--timeout-ms", type=positive_int, default=5000, help="同期セット待ち期限")


def tile_images(cv2, images, width, height):
    count = len(images)
    columns = 2 if count == 2 else ceil(sqrt(count))
    rows = ceil(count / columns)
    canvas = np.full((height, width, 3), 16, dtype=np.uint8)
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        x0, x1 = column * width // columns, (column + 1) * width // columns
        y0, y1 = row * height // rows, (row + 1) * height // rows
        ratio = min((x1 - x0) / image.shape[1], (y1 - y0) / image.shape[0])
        if ratio <= 0:
            raise ValueError("キャンバスを大きくしてください")
        w, h = max(1, int(image.shape[1] * ratio)), max(1, int(image.shape[0] * ratio))
        resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
        x, y = (x0 + x1 - w) // 2, (y0 + y1 - h) // 2
        canvas[y:y + h, x:x + w] = resized
    return canvas


class VideoOutput:
    """MP4 は FFmpeg、AVI は OpenCV の VideoWriter で書き出す。"""

    def __init__(self, cv2, path, fps, codec=None, bitrate=None):
        self.cv2, self.path, self.fps, self.codec, self.bitrate = cv2, path, fps, codec, bitrate
        self.writer = self.encoder = None
        self.size = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.encoder is not None:
            self.encoder.close()
        if self.writer is not None:
            self.writer.release()

    def _open(self, size):
        extension = self.path.suffix.lower()
        if extension not in (".avi", ".mp4"):
            raise ValueError("録画ファイルの拡張子は .avi または .mp4 を指定してください")
        if any(dimension % 2 for dimension in size):
            raise ValueError("録画する画像の幅と高さは偶数にしてください")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if extension == ".mp4" and self.codec in (None, "h264", "avc1", "libx264"):
            try:
                import imageio_ffmpeg
            except ImportError as error:
                raise RuntimeError("H.264 録画には --extra display が必要です") from error
            codec = "libx264"
            bitrate = str(self.bitrate) if self.bitrate else None
            self.encoder = imageio_ffmpeg.write_frames(
                str(self.path), size, pix_fmt_in="bgr24", fps=self.fps, codec=codec,
                bitrate=bitrate, macro_block_size=1, output_params=["-preset", "veryfast", "-movflags", "+faststart"],
            )
            self.encoder.send(None)
        else:
            if self.bitrate:
                raise ValueError("--record-bitrate は H.264 MP4 に指定してください")
            codec = self.codec or "MJPG"
            if len(codec) != 4:
                raise ValueError("録画コーデックには4文字の fourcc を指定してください")
            self.writer = self.cv2.VideoWriter(
                str(self.path), self.cv2.VideoWriter_fourcc(*codec), self.fps, size,
            )
            if not self.writer.isOpened():
                raise RuntimeError(f"録画を開始できません。{self.path}")
        self.size = size
        print(f"record={self.path} codec={codec} size={size} fps={self.fps}", flush=True)

    def write(self, image):
        size = (image.shape[1], image.shape[0])
        if self.size is None:
            self._open(size)
        if size != self.size:
            raise ValueError("録画中に画像サイズが変わりました")
        if self.encoder is not None:
            self.encoder.send(np.ascontiguousarray(image))
        else:
            self.writer.write(image)


def close_requested(cv2, *titles):
    if (cv2.waitKey(1) & 0xff) in (27, ord("q"), ord("Q")):
        return True
    try:
        return any(cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1 for title in titles)
    except cv2.error:
        # Win32 HighGUI can report a destroyed window as an error.
        return True


@dataclass
class MotionAnalysis:
    previous: np.ndarray | None = None

    def annotate(self, cv2, image, camera_id, frame_number, threshold, minimum_area):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = image.copy()
        ratio = 0.0
        regions = 0
        if self.previous is not None and self.previous.shape == gray.shape:
            delta = cv2.absdiff(gray, self.previous)
            _, mask = cv2.threshold(delta, threshold, 255, cv2.THRESH_BINARY)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
            ratio = cv2.countNonZero(mask) / mask.size
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if w * h >= minimum_area:
                    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 255), 2)
                    regions += 1
        self.previous = gray
        cv2.rectangle(result, (0, 0), (result.shape[1], 25), (0, 0, 0), cv2.FILLED)
        cv2.putText(result, f"id={camera_id} frame={frame_number} mean={gray.mean():.1f} "
                    f"delta={ratio:.1%} motion={regions}", (4, 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 0), 1, cv2.LINE_AA)
        return result
