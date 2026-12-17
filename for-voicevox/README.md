# VOICEVOX から VoxCPM2 を使う（VVPP）

`voxcpm-tts-server` を **VOICEVOX ENGINE 互換**で起動し、VOICEVOX のエディタに「VoxCPM2」というエンジンとして追加します。
VOICEVOX 公式のエンジンではありません（VOICEVOX の「マルチエンジン」機能で読み込む、別のエンジンです）。

```text
for-voicevox/
  engine_manifest.json            VVPP のマニフェスト（名前・UUID・起動コマンド・ポート・対応機能）
  engine_manifest_assets/         アイコン・利用規約・更新履歴（dependency_licenses.json はビルド時に作る）
  package/                        VVPP に入れる README.txt と「声フォルダを開く.cmd」
  build-vvpp.ps1                  VVPP を作るスクリプト
```

マニフェストと付属ファイルはサーバーにも埋め込まれ、`GET /engine_manifest` はそこから答えます（`src/VoxCpm.Server/Voicevox/`）。

Irodori-TTS-csharp の VVPP と同じ作りですが、別のエンジンとして並べて入れられるよう、次のものはすべて別にしています。

| | VoxCPM2 | （参考）Irodori-TTS |
| --- | --- | --- |
| エンジンの UUID | `d9f93ea5-5910-44c5-853d-963b042722cf` | `955137e4-…` |
| 既定のポート | 50131 | 50121 |
| 声・設定の置き場所 | `%LOCALAPPDATA%\VoxCpm\`（`VOXCPM_CACHE`） | `%LOCALAPPDATA%\IrodoriTts\` |
| 話者 UUID の名前空間 | `voxcpm-csharp/voicevox/speaker/<声>` | `irodori-tts-csharp/…` |

同じファイル名の声（「女声1」など）があっても、VOICEVOX からは別のキャラクターに見えます。

## VVPP を作る

```powershell
pwsh for-voicevox\build-vvpp.ps1        # → out\voicevox\VoxCPM2-<版>.vvpp
```

1. サーバーを win-x64 の自己完結型で発行します（LibTorch は CPU 版を `libtorch-cpu\` に同梱。NVIDIA の PC では初回に CUDA 版を取得）
2. `engine_manifest.json`（`version` はリポジトリの `Directory.Build.props` に合わせる）と `engine_manifest_assets` を入れます
3. 同梱するライセンス本文（`license\*.txt`）から `dependency_licenses.json` を作ります
4. `package\` の README.txt と「声フォルダを開く.cmd」を入れ、ZIP にまとめて拡張子を `.vvpp` にします

`-SkipPublish` で発行を省き、`out\voicevox\engine` をそのまま詰め直せます。モデルは同梱しません（初回に Hugging Face から取得）。

## 入れる・使う

1. VOICEVOX（0.14 以降）の「設定 → オプション → 高度な設定」で「マルチエンジン機能」をオンにします（既定はオフで、オフのままでは VVPP を入れられません）
2. `.vvpp` をダブルクリックするか、「エンジン → マルチエンジンの管理 → 追加 → VVPP ファイル」で読み込みます
3. VOICEVOX を再起動すると、話者一覧に声フォルダの声（男声1〜4、女声1〜4、子供1〜4、英語・韓国語・タイ語・ベトナム語の男声・女声）が加わります
4. 1 つの声に 1 つのスタイル「ノーマル」があります（VoxCPM2 はモデルが 1 つで、声ごとの調整は声の `.json` で行います）

- 初回は openbmb/VoxCPM2 のモデル（約 5 GB）をダウンロードします。エンジンは先にポートを開けて VOICEVOX に応答し、
  モデルは裏で読み込みます。最初の音声だけ、読み込みが終わるまで待ちます（VOICEVOX は約 100 秒でエンジンの起動を諦めるため）。
  `--voicevox` なしの通常の起動（Speech.dll から使う形）は、今までどおりモデルを読み込んでからポートを開けます
- **CPU / GPU モード**は VOICEVOX の「設定 → オプション → エンジン」のエンジンモードで切り替えます（VOICEVOX は GPU モードのとき `--use_gpu` を付けて起動します）。
  - CPU モード（VOICEVOX の既定）: CPU だけで動きます（`--device cpu` と同じ。CUDA 版の LibTorch も取得しません）。かなり遅くなります
  - GPU モード: サーバー単体と同じ自動選択です。NVIDIA の GPU では初回に CUDA 版の LibTorch（約 2.7 GB）を取得します。
    NVIDIA の GPU がない PC では CPU で動きます
- 同じ文・同じ声なら同じ音声になります（シードを文とスタイルから決めています。声の `.json` に `seed` があればそれを使います）。
  別の読み方を試したいときは、文を少し変えてください

## エンジンの設定

VOICEVOX のメニューには、エンジンが自分の項目を足す仕組みがありません。そこで、エンジンの設定画面（ブラウザーで開くページ）への
リンクを、VOICEVOX の次の 2 か所に出しています（どちらもエンジンが実際に使っているポートを指します）。

- 「ヘルプ → VoxCPM2 → 利用規約」の先頭の「エンジンの設定を開く」
- 「エンジン → マルチエンジンの管理」で VoxCPM2 を選んだときの URL

直接開くときは `http://127.0.0.1:50131/setting` です（VOICEVOX が別のポートで起動したときはそのポート）。

| 設定 | 選べるもの | 反映 |
| --- | --- | --- |
| 音の品質 | 速さ優先 / 標準 / 品質優先（`inference_timesteps` が 6 / 既定（10）/ 16） | 次の合成から |
| 計算の精度（GPU モード） | 自動（bf16）/ bf16 / fp32 | エンジンの再起動後 |
| GPU のメモリの使い方（GPU モード） | 自動（空きが足りなければ int8）/ 通常 / 省メモリ（int8、`--quantize int8`） | エンジンの再起動後 |

- **CPU と GPU の切り替えは VOICEVOX の設定**です（「設定 → オプション → エンジン」のエンジンモード）。設定画面には今のモードを表示します
- 「標準」は声の `.json` の `inference_timesteps`（なければ 10）を使います。「速さ優先」「品質優先」はそれより優先します
- 「再起動後」の設定を変えると、画面に「再起動が必要」と出ます。VOICEVOX の「エンジン → 再起動」（エンジンが複数あるときは
  「エンジン → VoxCPM2 → 再起動」）で反映されます
- 起動オプションや環境変数（`--device`、`--precision`、`--quantize`、`VOXCPM_DEVICE`、`VOXCPM_PRECISION`、`VOXCPM_QUANTIZE`）で
  指定したものは、設定より優先します。そのときは、設定を使わなかったことを画面に出します
- 設定は `%LOCALAPPDATA%\VoxCpm\voicevox-settings.json`（`VOXCPM_CACHE` があればその下）に保存します。声フォルダと同じく、
  エンジンを更新しても残ります。読めないときは既定の設定で起動し、そのことを画面に出します
- 設定の読み書きは `GET` / `POST /setting/values`（JSON）です。`POST` は `Content-Type: application/json` だけを受け付けます
  （ほかのサイトのページがフォームで送れないように）。`--api-key` を設定したときは、ページは開けますが、値の読み書きにはキーが要ります

## 声（キャラクター）

- 声は `%LOCALAPPDATA%\VoxCpm\voicevox-voices`（環境変数 `VOXCPM_CACHE` があれば `%VOXCPM_CACHE%\voicevox-voices`）にあります。
  エンジンのフォルダは VOICEVOX がエンジンを更新するときに置き換えるため、その外に置いています。
  初回の起動時に、VVPP に入っている `voices\` のプリセットの声を写します。「声フォルダを開く.cmd」でこのフォルダを開けます
- 声を足す: そのフォルダに WAV（数秒〜十数秒、雑音の少ない 1 人の声）を置いて、VOICEVOX の「エンジン → VoxCPM2 → 再起動」。
  ファイル名が話者名です。同じ名前の `.txt` に読み上げ文を正確に書くと、声と話し方の再現が最も良くなります（ultimate cloning）。
  `.json` で声の説明（`style`）や `cfg_value` などを足せるのは、サーバー単体と同じです（[voices/README.txt](../src/VoxCpm.Server/voices/README.txt)）
- `声の名前.png` を同じフォルダに置くと、アイコンと立ち絵になります（ないときは声ごとに色の違うアイコンを作ります）
- 参照音声のない声（`none` と、`.json` だけの声の設計）は、話すたびに声が変わるので話者一覧には出しません

## 仕組み（API の対応）

VOICEVOX のエディタが呼ぶ API のうち、トーク（読み上げ）に要るものを `--voicevox` で足しています（`VoicevoxApi.cs`）。

| VOICEVOX ENGINE の API | このエンジン |
| --- | --- |
| `GET /version`・`/engine_manifest`・`/supported_devices`・`/core_versions` | 版・マニフェスト・使える装置（`cuda` = NVIDIA のドライバーがある） |
| `GET /speakers`・`/speaker_info` | 声フォルダの声 = 話者（スタイルは「ノーマル」1 つ）。ID は声の名前から作るので、再起動しても変わりません |
| `POST /initialize_speaker`・`GET /is_initialized_speaker` | モデルの読み込みを待つ／読み込み済みか |
| `POST /audio_query`・`/accent_phrases` | 文を句読点で区切り、1 文字を 1 モーラとして返します（下記） |
| `POST /mora_data`・`/mora_length`・`/mora_pitch` | 受け取ったアクセント句をそのまま返します |
| `POST /synthesis`・`/cancellable_synthesis`・`/multi_synthesis` | 合成（WAV / ZIP） |
| `POST /connect_waves` | WAV をつなぐ |
| `GET /setting`・`GET` / `POST /setting/values` | このエンジンの設定画面と、その値（上記。VOICEVOX ENGINE の `/setting` とは中身が違います） |
| `GET /singers`・`/presets`・`/user_dict`、`POST /import_user_dict`・`/morphable_targets`・`/validate_kana` | 対応していない機能。空の答えを返します |

- **文の受け渡し**: VoxCPM2 は文から直接音声を作り、アクセントやモーラを持ちません。そこで `audio_query` の
  アクセント句は「句読点で区切った文の各文字」をモーラの文字として持たせ、`synthesis` で文字をつなぎ直して元の文に戻します。
  エディタでアクセント句をつないだり分けたり、読みをカナで打ち直したりしても、文字をつなげば文になります
- **使える調整**: 音量（`volumeScale`）、前後の無音（`prePhonemeLength` / `postPhonemeLength`）、
  サンプリングレート（`outputSamplingRate`。既定 48 kHz）、ステレオ（`outputStereo`）
- **使えない調整**: 話速（VoxCPM2 には尺の指定がないため）、モーラごとの音高・音素の長さ・全体の音高と抑揚・句読点の無音の長さ・
  疑問文の語尾上げ、モーフィング、歌唱、ユーザー辞書、音声ライブラリの管理。マニフェストの `supported_features` で「なし」にしているので、エディタはこれらを出しません
- 長い文は、サーバーの `/v1/audio/speech` と同じ規則（句読点で 80 文字ごと）で分けて、同じシードで合成し、つなげて返します
- CORS: エディタ（`app://.`）と、`http://localhost` / `127.0.0.1` のページからの呼び出しを許可します（VOICEVOX ENGINE の既定と同じ）。
  それ以外のサイトのページからブラウザ経由で来た呼び出し（`Origin` が付いたもの）は、CORS の事前確認がない単純なリクエストも含めて 403 で断ります。
  ブラウザ以外のプログラム（`Origin` を付けない。Speech.dll など）はそのまま使えます。受け付けるホスト名は IP アドレス・`localhost`・この PC の名前だけです
  （DNS rebinding 対策。`--allowed-hosts` で追加）。この 2 つは `--voicevox` なしの起動にも効きます
- 入力の上限: 文は 4096 文字まで、前後の無音は 0〜30 秒、`multi_synthesis` は 1 回に 100 個まで。
  `outputSamplingRate` は 8000 / 11025 / 16000 / 22050 / 24000 / 32000 / 44100 / 48000 / 88200 / 96000 / 176400 / 192000 Hz のどれか
  （半端なレートへの変換は巨大なフィルターが要るため）。外れると 422 を返します
- `--api-key`（`VOXCPM_API_KEY`）を設定すると、VOICEVOX 互換の API にも `Authorization: Bearer <キー>` が要ります
  （`/health`、`/`、設定画面 `/setting` は除く）。VOICEVOX のエディタはキーを送れないので、エディタから使うときは設定しないでください
- サーバー単体の API（`/v1/audio/speech`、`/v1/audio/voices`、`/health`）も同じポートでそのまま使えます。
  `/health` の `model_status` は、モデルの読み込み中は `loading`、失敗したら `failed`（理由は `model_error`）です

## 手で動かす

```powershell
# VOICEVOX と同じ起動の仕方（GPU モードなら --use_gpu を足す）
voxcpm-tts-server --voicevox --host 127.0.0.1 --port 50131

curl http://127.0.0.1:50131/version
curl http://127.0.0.1:50131/speakers
```

```python
import json, urllib.parse, urllib.request
base, style = "http://127.0.0.1:50131", 123456789          # /speakers の styles[].id
q = urllib.request.urlopen(urllib.request.Request(
    f"{base}/audio_query?" + urllib.parse.urlencode({"text": "こんにちは。", "speaker": style}), method="POST")).read()
wav = urllib.request.urlopen(urllib.request.Request(
    f"{base}/synthesis?speaker={style}", data=q, headers={"Content-Type": "application/json"})).read()
open("out.wav", "wb").write(wav)
```

`--voicevox` は既定のポートを 50131 に、声フォルダを上記の場所に変えます（`--port` / `--voices-dir` で変更可）。
ほかのオプション（`--precision`、`--quantize`、`--vae-device` など）はサーバー単体と同じです。

## ライセンス・注意

- 利用規約: [engine_manifest_assets/terms_of_service.md](engine_manifest_assets/terms_of_service.md)（VOICEVOX の「ヘルプ → VoxCPM2 → 利用規約」にも出ます）
- 同梱物のライセンスは VVPP の `license\`（`dependency_licenses.json` として VOICEVOX にも表示）。VVPP のために足したもの
  （マニフェスト・アイコン・説明・設定画面）は VoxCPM-csharp と同じ Apache License 2.0 で、新しい依存ライブラリはありません
- `src/VoxCpm.Server/Voicevox/` のコードは Irodori-TTS-csharp（MIT License）の VOICEVOX 互換部分に由来します（[NOTICE](../NOTICE)）
- モデルの利用条件は openbmb/VoxCPM2 のモデルカード（Apache License 2.0）に従ってください
- 他人の声を本人の許可なく参照音声に使わないでください
