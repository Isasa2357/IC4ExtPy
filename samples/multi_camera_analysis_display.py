"""同期画像の平均輝度、前フレームとの差分率、動領域を表示・録画する。"""

from functools import partial

from .common import sample_main
from .multi_camera_sync_display import display_main


if __name__ == "__main__":
    raise SystemExit(sample_main(partial(display_main, analyze=True)))
