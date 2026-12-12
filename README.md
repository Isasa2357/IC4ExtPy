# IC4ExtPy

The Imaging Source の IC Imaging Control 4 カメラを Python から制御し、フレームを **CUDA 上の PyTorch テンソル**として受け取るライブラリです。複数カメラの画像を時刻で揃え、同期したフレームを複数の出力へ配信できます。

- カメラの選択、IC Capture 4 の設定 JSON の適用、露光・ゲイン・ROI の設定
- フリーラン、ソフトウェアトリガー、外部信号によるハードウェアトリガーとフレーム取得
- タイムスタンプ同期、出力ごとのカメラ選択・FPS・優先度、実行中の出力追加と停止
- CUDA 上の R8／RGBA8 フレーム、CPU への読み戻し、合成フレームによる動作確認

## 動作環境とセットアップ

Windows x64、Python 3.12、NVIDIA GPU、CUDA 12 または 13 に対応するドライバーと [uv](https://docs.astral.sh/uv/) が必要です。実カメラには対応する [The Imaging Source の GenTL Producer](https://www.theimagingsource.com/en-us/support/download/) を導入してください。

リポジトリのルートで実行します。スクリプトが GPU 環境に合う PyTorch を選び、`.venv` を構築します。

```powershell
uv run --no-project --python 3.12 setup_env.py
```

## カメラ1台から取得する

```python
import ic4extpy as ic4

print(ic4.list_devices())
with ic4.CameraCapture(ic4.DeviceSelector(index=0)) as camera:
    frame = camera.read(ic4.ReadMode.LATEST_FRAME, timeout=2)
    pixels = frame.tensor
    print(pixels.shape, pixels.dtype, pixels.device, frame.timing)
```

実運用では、接続順で変わるインデックスの代わりに `DeviceSelector(serial="…")` でカメラを指定できます。複数の処理へ渡したフレームは同じメモリを共有します。書き換えるときは `pixels.clone()` を使います。

## サンプル

| サンプル | 機能 |
|---|---|
| [デバイス診断](samples/ic4_device_diagnostics.py) | カメラ列挙、GenICam プロパティ確認、IC4 SDK でのフレーム受信確認 |
| [フレームログ](samples/single_camera_log.py) | フレーム番号、時刻、画像形式、GPU の準備状態 |
| [画像の読み戻し](samples/single_camera_readback.py) | GPU から CPU に読み戻し、PGM／PPM に保存 |
| [複数カメラの同期](samples/multi_camera_readonly_sync.py) | 同期ペアとカメラ別出力、FPS とタイムスタンプ差の表示 |
| [同期表示・録画](samples/multi_camera_sync_display.py) | 複数カメラのグリッド表示、同じ画面の H.264 MP4 録画 |
| [動きの解析](samples/multi_camera_analysis_display.py) | 平均輝度、フレーム差分、動領域の表示・録画 |
| [10出力の負荷サンプル](samples/multi_pipeline_stress.py) | 表示、AVI 録画、CUDA Sobel、OpenCV 処理を独立した出力で同時実行 |
| [YOLO 物体検出](samples/yolo_detection.py) | カメラの CUDA テンソルから物体を検出し、検出枠の表示と JSONL 出力 |

```powershell
uv run --locked python -m samples.ic4_device_diagnostics
uv run --locked python -m samples.single_camera_readback --synthetic --out frame.ppm
uv run --locked --extra display python -m samples.multi_camera_sync_display --devices 0,1
uv run --locked --extra yolo python -m samples.yolo_detection --device-index 0
```

表示・録画には `--extra display`、YOLO には `--extra yolo` を指定します。YOLO はサンプル側で Ultralytics を使います。

## ドキュメント

- [使用ガイド](docs/usage.md) — カメラ制御、同期配信、フレームの寿命、終了処理、トラブルシューティング
- [サンプルガイド](docs/samples.md) — C++ 版との対応、オプション、実行例、保存ファイル
- [元の C++ ライブラリ IC4Ext](https://github.com/Isasa2357/IC4Ext)
