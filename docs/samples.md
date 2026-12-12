# サンプルガイド

リポジトリのルートで `uv run --locked python -m samples.<名前>` を実行します。各コマンドの `--help` にオプション一覧があります。表示、エンコード、YOLO はサンプル側で行います。

## C++ 版との対応

| [IC4Ext のサンプル](https://github.com/Isasa2357/IC4Ext/tree/main/samples) | IC4ExtPy のサンプル |
|---|---|
| `IC4DeviceDiagnostics` | [ic4_device_diagnostics](../samples/ic4_device_diagnostics.py) |
| `SingleCameraLog`、`SingleCameraLogD3D12` | [single_camera_log](../samples/single_camera_log.py) |
| `SingleCameraReadback`、`SingleCameraReadbackD3D12`、`SingleCameraReadOnlyReadbackD3D11`、`SingleCameraReadOnlyReadbackD3D12` | [single_camera_readback](../samples/single_camera_readback.py) |
| `MultiCameraReadOnlySyncD3D11`、`MultiCameraReadOnlySyncD3D12` | [multi_camera_readonly_sync](../samples/multi_camera_readonly_sync.py) |
| `MultiCameraSyncDisplayD3D12` | [multi_camera_sync_display](../samples/multi_camera_sync_display.py) |
| `MultiCameraAnalysisDisplayD3D12` | [multi_camera_analysis_display](../samples/multi_camera_analysis_display.py) |
| `MultiPipelineStressD3D11`、`MultiPipelineStressD3D12` | [multi_pipeline_stress](../samples/multi_pipeline_stress.py) |

Python 版では D3D11／D3D12 の同じ用途を1つにまとめ、GPU 処理には CUDA を使います。オプション名と値については Python 側の `--help` を参照してください。

## デバイス診断

```powershell
uv run --locked python -m samples.ic4_device_diagnostics
uv run --locked python -m samples.ic4_device_diagnostics --device-index 0 --probe-stream
uv run --locked python -m samples.ic4_device_diagnostics --serial 12345678
```

列挙にはモデル、シリアル番号、インターフェース、トランスポート層を表示します。対象カメラを指定すると ROI、PixelFormat、`PayloadSize`、リンク帯域などを SDK から直接読みます。`--probe-stream` は IC4 の QueueSink で最初のフレームを待ち、カメラとドライバーの経路を切り分けます。

`--load-default-userset` を明示すると、カメラの現在設定に Default UserSet を読み込みます。終了コードは、成功が `0`、一般エラーが `1`、`PayloadSize` 取得失敗が `2`、UserSet 読み込み失敗が `3`、ストリーム受信失敗が `4` です。

## フレームログと画像保存

```powershell
uv run --locked python -m samples.single_camera_log --serial 12345678 --frames 20
uv run --locked python -m samples.single_camera_log --device-index 0 --trigger-mode software --frames 4
uv run --locked python -m samples.single_camera_readback --device-index 0 --frames 3 --out frame.ppm
uv run --locked python -m samples.single_camera_readback --synthetic --cpu-format Gray8 --out frame.pgm
```

ログにはフレーム番号、デバイス時刻、ホスト受信時刻、入力・出力形式、準備状態と利用できる Chunk データを表示します。読み戻しサンプルは `--frames` が1より大きい場合も、最後に取得した1枚を保存します。Gray8 は PGM、カラーは PPM です。PPM の保存時は RGB 順に揃えます。

共通の `--width`、`--height`、`--offset-x`、`--offset-y`、`--fps`、`--format` で機器の設定を上書きできます。`--ic4-json` と `--json-device-index` で IC Capture 4 の設定を指定できます。`--output R8` は Mono8 入力と組み合わせます。`--synthetic` はカメラなしの RGBA8 合成モードです。

## 同期セットとプレビュー

```powershell
uv run --locked python -m samples.multi_camera_readonly_sync --devices 0,1 --duration-sec 10
uv run --locked --extra display python -m samples.multi_camera_sync_display --devices 0,1
uv run --locked --extra display python -m samples.multi_camera_sync_display --synthetic --headless --sets 60 --record sync.mp4
uv run --locked --extra display python -m samples.multi_camera_analysis_display --devices 0,1 --motion-threshold 24 --min-motion-area 400 --record analysis.mp4
```

- 同期サンプルはペアとカメラ別の2出力を受け取り、セット数、時刻差、FPS、プール使用状況を表示します。カメラ別出力の上限は `--single-output-fps` で設定します。
- 同期表示は、2台なら左右に、3台以上ならグリッドに並べます。アスペクト比を維持し、余白を付けます。解析表示は平均輝度、直前のフレームとの差分率、動領域の矩形と数を重ねます。
- `--record` に `.mp4` を指定すると、既定で H.264 にエンコードします。`.avi` の既定は MJPG です。録画フレームは表示と同じ合成結果です。`--record-fps` はファイルの再生フレームレート、`--record-bitrate` は H.264 のビットレートです。
- ウィンドウで `Esc` または `Q` を押すと終了します。`--headless` でウィンドウを省けます。 `--sets` を指定すると、指定数を処理した時点で終了します。
- 既定は `--timestamp-source host` です。`--max-timestamp-diff-ns` で許容差を指定します。同期表示の `--sync-policy frame-number` は、カメラ間でフレーム番号の起点が揃う場合に使います。通常の SDK 時刻を扱う用途では `--sync-policy timestamp` を使います。
- `--devices 0,1` の代わりに `--devices serial:12345678,serial:87654321` を指定できます。カメラごとに設定が異なる場合は `--ic4-json0`／`--ic4-json1` と JSON デバイスインデックスを指定します。

ソフトウェアトリガーの例です。サンプルは TriggerSoftware をカメラごとに順番に発行します。

```powershell
uv run --locked --extra display python -m samples.multi_camera_sync_display --trigger-mode software --max-timestamp-diff-ns 40000000
```

外部信号を使う場合は、実機の入力ラインを指定します。対象は既定の `FrameStart` で、`--trigger-selector` で変更できます。取得準備完了の表示後に信号を入力してください。

```powershell
uv run --locked --extra display python -m samples.multi_camera_sync_display --trigger-mode hardware --trigger-source Line1 --trigger-activation RisingEdge
```

## 10出力の負荷サンプル

```powershell
uv run --locked --extra display python -m samples.multi_pipeline_stress --synthetic --headless --width 96 --height 64 --fps 8 --sets 8 --output-dir out/stress --csv out/stress/result.csv
uv run --locked --extra display python -m samples.multi_pipeline_stress --devices 0,1 --duration-sec 10 --queue 16 --pool-max 64 --output-dir out/camera
```

| 出力 | カメラ | 処理 |
|---|---|---|
| `pair_display`、`id0_display`、`id1_display` | ペア、0、1 | 最新画像の表示。ペアは横並び |
| `pair_video`、`id0_video`、`id1_video` | ペア、0、1 | 独立した読み戻し、AVI 録画 |
| `cuda_sobel` | 0、1 | CUDA ストリームで Sobel を実行し、専用の出力画像を生成 |
| `opencv_canny_id0` | 0 | GaussianBlur と Canny |
| `opencv_sobel_id1` | 1 | GaussianBlur と Sobel 勾配強度 |
| `opencv_pair_display` | 0、1 | CLAHE とエッジ重畳、横並び表示 |

各出力は専用キューで処理し、CPU 系出力は自分で読み戻します。`--headless` でも読み戻し、画像処理、連結を実行します。AVI は出力ディレクトリの `pair.avi`、`id0.avi`、`id1.avi` に保存されます。 `--csv` は出力別の処理数、FPS、キュー、ドロップを保存します。

表示系は最新フレームを優先し、古い表示フレームの破棄を許容します。全フレーム処理系はドロップや処理エラーがあると `FAIL` になります。 `--min-sync-sets` と `--min-sync-fps` で試験条件を指定できます。終了コードは `0` が PASS、`1` が実行エラー、`2` が試験条件未達です。

## YOLO 物体検出

```powershell
uv run --locked --extra yolo python -m samples.yolo_detection --device-index 0
uv run --locked --extra yolo python -m samples.yolo_detection --synthetic --headless --frames 3 --jsonl out/detections.jsonl
uv run --locked --extra yolo --extra display python -m samples.yolo_detection --device-index 0 --model yolo11n.pt --confidence 0.35 --record out/detected.mp4
```

取得した CUDA 上の画像を、RGB、`B×C×H×W`、0〜1 の浮動小数点テンソルに GPU 上で変換します。縦横比を保ってモデルの入力サイズに合わせ、検出矩形を元画像の座標へ戻します。表示・録画で画像が必要な場合に CPU へ読み戻します。 [Ultralytics の入力仕様](https://docs.ultralytics.com/modes/predict/)

- `--model` は物体検出モデルの名前またはローカルの重みです。既定は `yolo11n.pt` で、ファイルがなければ Ultralytics が初回に取得します。
- `--imgsz` は32の倍数、`--confidence` は0より大きく1以下です。
- `--jsonl` はフレームごとの番号、時刻、画像サイズと、検出したクラス・信頼度・`xyxy` 座標を書き出します。
- 合成画像は取り込みから検出処理までの接続確認に使えます。検出対象を映した実カメラ画像で動作を確認してください。
- Ultralytics とモデルの利用条件は配布元を参照してください。 [Ultralytics のライセンス](https://www.ultralytics.com/license)

ライブラリ API の詳細は [使用ガイド](usage.md) を参照してください。
