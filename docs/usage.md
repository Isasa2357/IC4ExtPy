# IC4ExtPy 使用ガイド

## SDK、ドライバー、Python 環境

リポジトリのルートで次を実行します。`setup_env.py` は [uv-torch-setup](https://github.com/Isasa2357/uv-torch-setup) を使用し、ドライバーに合う CUDA 用 PyTorch とカーネルの実行依存を選択します。

```powershell
uv run --no-project --python 3.12 setup_env.py
uv run --locked python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
uv run --locked python -m samples.ic4_device_diagnostics
```

IC4 SDK の Python バインディングは `imagingcontrol4` としてインストールされます。実カメラを使う場合は、カメラの接続方式に対応する GenTL Producer を Windows に導入してください。USB3 Vision カメラ用のドライバーは、メーカーの配布ページから取得できます。 [The Imaging Source のダウンロード](https://www.theimagingsource.com/en-us/support/download/)

ドライバーを導入した直後、起動済みのターミナルに `GENICAM_GENTL64_PATH` が届いていない場合があります。ターミナルを開き直すか、現在の PowerShell に次のように読み込めます。

```powershell
$env:GENICAM_GENTL64_PATH = [Environment]::GetEnvironmentVariable('GENICAM_GENTL64_PATH', 'Machine')
uv run --locked python -m samples.ic4_device_diagnostics --device-index 0 --probe-stream
```

## カメラを選択・設定する

`list_devices()` はモデル名、シリアル番号、固有名を返します。`DeviceSelector` は `serial`、`unique_name`、`index` の順で指定を判定します。明示したシリアル番号が見つからなければエラーになります。実運用ではシリアル番号で固定すると、USB の接続順が変わっても同じカメラを選べます。

```python
import ic4extpy as ic4

config = ic4.CameraConfig(
    state_json="camera-state.json",
    state_device_index=0,
    state_strict=False,
    width=1536,
    height=1536,
    offset_x=0,
    offset_y=0,
    pixel_format=ic4.PixelFormat.BAYER_RG8,
)
with ic4.CameraCapture(ic4.DeviceSelector(index=0), config) as camera:
    camera.set_exposure_auto("Off")
    camera.set_exposure_time(5000)  # µs
    frame = camera.read(timeout=2)
    print(frame.format, frame.timing, frame.chunk_metadata)
```

設定 JSON には IC Capture 4 が保存した `devices[n].state` を渡します。セレクターを含む設定も適用でき、未対応プロパティをエラーにしたい場合は `state_strict=True` を使います。JSON 適用後に、明示した ROI・画像形式・FPS・トリガーなどの設定が反映されます。フリーランとソフトウェアトリガーでは、最後に `properties={...}` の値を適用します。取得中に ROI や PixelFormat を変えるとストリームを作り直すため、一時的にフレーム待ちが発生することがあります。

### フリーランとソフトウェアトリガー

フリーランでは、カメラが自身のフレームレートに従って送信します。 `ReadMode.LATEST_FRAME` はキューの最新画像を返し、古い画像を捨てます。 `ReadMode.NEXT_FRAME` はキューの先頭から順に返します。期限までにフレームが来なければ `TimeoutError` になります。

```python
import ic4extpy as ic4

config = ic4.CameraConfig(trigger=ic4.TriggerMode.SOFTWARE)
with ic4.CameraCapture(ic4.DeviceSelector(index=0), config) as camera:
    camera.software_trigger()
    frame = camera.read(ic4.ReadMode.NEXT_FRAME, timeout=2)
    print(frame.timing.frame_number)
```

`CameraConfig(deferred=True)` で開くと、ストリームの構築と撮影開始を分けられます。`start_acquisition()` と `stop_acquisition()` で制御します。複数台では `open_camera_group()` がカメラを順番に開き、取得ワーカーを起動してから各カメラの取得を開始します。

### 外部トリガー（v1.1.0）

`TriggerMode.HARDWARE` を指定すると、カメラは指定した入力の信号を待って撮影します。既定は `FrameStart`、`Line1`、`RisingEdge` です。機種に合わせてトリガー対象、入力、エッジを変更できます。 [IC4 のトリガープロパティ](https://www.theimagingsource.com/en-us/documentation/ic4c/group__propid.html)

```python
import ic4extpy as ic4

config = ic4.CameraConfig(
    trigger=ic4.TriggerMode.HARDWARE,
    trigger_source="Line1",
    trigger_activation="RisingEdge",
    deferred=True,
)
with ic4.CameraCapture(ic4.DeviceSelector(index=0), config) as camera:
    camera.start_acquisition()
    print("取得準備完了。外部トリガーを入力してください。", flush=True)
    frame = camera.read(ic4.ReadMode.NEXT_FRAME, timeout=5)
    print(frame.timing.frame_number)
```

- `trigger_selector=None` や `trigger_activation=None` を指定すると、その項目はカメラの設定を使用します。
- `open()` 時には設定 JSON と `properties` を適用してから、`CameraConfig` の外部トリガー設定を反映します。入出力を兼用するラインでは、必要に応じて `properties={"LineSelector": "Line2", "LineMode": "Input"}` を指定します。
- 複数台で同じ外部信号を使う場合は、`open_camera_group()` が正常に返ってから信号を開始します。トリガーを待つ間に `read()` の期限に達すると `TimeoutError` になります。

## 同期フレームを複数の出力へ配信する

```python
import ic4extpy as ic4

ingress = ic4.FrameQueue(32)
pairs = ic4.FrameQueue(2)
camera0 = ic4.FrameQueue(1)
config = ic4.SyncConfig((0, 1), max_timestamp_diff_ns=20_000_000)

with ic4.FrameSyncThread(ingress, config) as sync:
    pair_id = sync.register_output(pairs, ic4.OutputConfig((0, 1), priority=10))
    preview_id = sync.register_output(camera0, ic4.OutputConfig((0,), fps=15))
    requests = [
        ic4.CameraStartup(i, ic4.DeviceSelector(index=i), ingress=ingress)
        for i in (0, 1)
    ]
    with ic4.open_camera_group(requests):
        group = pairs.get(timeout=3, latest=True)
        preview = camera0.get(timeout=3, latest=True)
        print(group.group_id, group[0].tensor.shape, group[1].tensor.shape)
        print(preview.group_id, sync.output_stats(preview_id))

        for output_id in (preview_id, pair_id):
            sync.stop_output_supply(output_id)
            sync.close_output_channel(output_id)
```

- `SyncConfig.camera_ids` は完全な同期セットを作るための入力です。`OutputConfig.required_cameras` は完成セットから出力へ渡すカメラを指定します。
- 既定はホスト受信時刻です。 `TimestampSource.DEVICE` および `AUTO` を使うときは、各カメラのデバイス時計を相互に比較できることを確認してください。
- 時刻許容差はナノ秒です。`20_000_000` は 20 ms です。許容差を大きくしすぎると、隣接フレームを組み合わせることがあります。元のフレーム周期と実測した時刻差を見ながら調整します。
- 表示用には小容量の `DROP_OLDEST` と `get(latest=True)` が適しています。順序を保つ録画用には `DROP_NEWEST` と通常の `get()` を使い、必要に応じて `output_stats()` と `queue.drops` を監視します。出力の FPS は配信側の上限で、カメラの取得 FPS は別に設定します。
- `update_output()` は有効状態、対象カメラ、優先度、FPS を更新します。`stop_output_supply()` が返ると追加フレームが届かなくなります。その後 `close_output_channel()` を呼び、残ったセットを読み切るか `queue.clear()` で破棄します。閉じた空のキューを読むと `QueueClosed` になります。
- 個々のカメラは `stats()` と `performance()`、同期全体と出力は `stats()` と `output_stats()` で確認できます。取得エラーやプール枯渇と、表示が古いフレームを捨てた回数は別々に確認します。

## GPU フレームの形式と寿命

| GPU 出力 | PyTorch の形状 | 代表的な入力 |
|---|---|---|
| R8 | `(H, W)`、`torch.uint8` | Mono8 |
| RGBA8 | `(H, W, 4)`、`torch.uint8` | Mono8、Bayer 8-bit 4種、BGR8、BGRa8 |

RGBA8 を指定した場合、IC4 が BGR8 に変換できるカメラ形式も使用できます。`frame.format` にはカメラ設定上の形式と、変換器が受け取った形式の両方が入ります。Chunk メタデータの項目はカメラが提供しているときに取得できます。

`frame.tensor` と `torch.from_dlpack(frame)` は同じ GPU メモリを参照します。別の PyTorch CUDA ストリームを使う場合は、そのストリーム内でフレームを受け取ります。

```python
import torch

stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    pixels = frame.tensor
    writable = pixels.clone()
```

外部ライブラリで DLPack を使う場合は、そのライブラリの処理が完了するまで配列を保持します。CPU で画像を扱うときは `frame.readback(ic4.CpuFormat.BGR8)` を使用します。読み戻した `CpuFrame.data` は行パディングのない NumPy 配列です。Gray8、RGBA8、RGB8、BGR8 を指定できます。

CUDA プールのフレーム数上限は `FramePoolConfig(max_frames=...)` で設定します。出力や処理側でフレームを長く保持すると再利用できる枠が減ります。録画ファイルの書き込みや CPU 画像処理に GPU フレームが不要になった段階で、フレームへの参照を解放してください。`FramePoolConfig(pinned_upload=True)` で固定ホストメモリを使う経路を選べます。

## 問題の切り分け

| 症状 | 確認する項目 |
|---|---|
| デバイスが0台 | Windows のデバイス認識、GenTL Producer の種類、`GENICAM_GENTL64_PATH` |
| 列挙できるがストリームを開けない | `--probe-stream` で SDK 単体を確認。IC Capture 4 など別アプリで同じカメラを開いていないか確認 |
| ストリームは開くが画像が来ない | フリーラン／トリガー設定、ソフトウェアトリガーを発行したか、外部入力信号 |
| 単独では取得できるが同期セットが来ない | カメラ ID、時刻ソース、許容差、装置ごとの取得 FPS |
| 表示や録画でドロップが増える | 各出力のキュー容量と `queue_drops`、カメラの `pool_drops`、GPU フレームの保持期間 |
| `torch.cuda.is_available()` が `False` | NVIDIA ドライバーと `setup_env.py` の選択結果、別の Python 環境で起動していないか |

## 短時間テスト

```powershell
uv run --locked pytest -q
$env:IC4EXTPY_TEST_CAMERAS = "1"
uv run --locked pytest -q --cov=ic4extpy --cov-branch --cov-report=term-missing --cov-report=html
```

2つ目は接続された2台でフリーランとソフトウェアトリガーの同期取得を確認します。HTML レポートは `htmlcov/index.html` に出力されます。カバレッジの対象は Python ライブラリで、CUDA カーネルは実 GPU が出力した画素値を別に検証します。
