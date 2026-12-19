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
| モーラ・音素の調整 | 使わない（既定）/ 使う（下記） | エンジンの再起動後 |
| ソング（試験的） | 使わない（既定）/ 使う（下記） | エンジンの再起動後 |
| VOICEVOX の歌い方（ソングを使うとき） | 使う（既定）/ 使わない、VOICEVOX ENGINE の URL（既定 `http://127.0.0.1:50021`、この PC のみ） | エンジンの再起動後 |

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
  （ページにキーを入れる欄が出ます。キーはそのタブを閉じるまで覚えます）

## 声（キャラクター）

- 声は `%LOCALAPPDATA%\VoxCpm\voicevox-voices`（環境変数 `VOXCPM_CACHE` があれば `%VOXCPM_CACHE%\voicevox-voices`）にあります。
  エンジンのフォルダは VOICEVOX がエンジンを更新するときに置き換えるため、その外に置いています。
  初回の起動時に、VVPP に入っている `voices\` のプリセットの声を写します。「声フォルダを開く.cmd」でこのフォルダを開けます
- 声を足す: そのフォルダに WAV（数秒〜十数秒、雑音の少ない 1 人の声）を置いて、VOICEVOX の「エンジン → VoxCPM2 → 再起動」。
  ファイル名が話者名です。同じ名前の `.txt` に読み上げ文を正確に書くと、声と話し方の再現が最も良くなります（ultimate cloning）。
  `.json` で声の説明（`style`）や `cfg_value` などを足せるのは、サーバー単体と同じです（[voices/README.txt](../src/VoxCpm.Server/voices/README.txt)）
- `声の名前.png` を同じフォルダに置くと、アイコンと立ち絵になります（ないときは声ごとに色の違うアイコンを作ります）
- 参照音声のない声（`none` と、`.json` だけの声の設計）は、話すたびに声が変わるので話者一覧には出しません

## エディタで使える機能

VoxCPM2 は文から直接、自分の速さと高さで話し、モーラや音素の並びを持ちません。そこで VOICEVOX の調整は、できた音声を
VOICEVOX と同じ式で加工して当てます（Irodori-TTS-csharp の VOICEVOX 版と同じ方法です）。

| 機能 | このエンジン |
| --- | --- |
| 話速（`speedScale`） | モデルはいつもの速さで話させ、できた音声を音の高さを変えずに伸縮します（WSOLA）。VOICEVOX と同じく、前後の無音と句読点の間も ÷ 話速 になります（0.25〜4 倍） |
| 全体の音高・抑揚（`pitchScale` / `intonationScale`） | 合成した音声の基本周波数（F0）を推定し（YIN）、VOICEVOX と同じ式で動かして（音高は ×2^pitchScale、抑揚は有声区間の平均のまわりで伸縮）、TD-PSOLA で作り直します |
| 句読点の無音の長さ（`pauseLength` / `pauseLengthScale`） | 音声の無音区間を句読点と順に対応づけ、その長さを VOICEVOX と同じ式（`(pauseLength ?? 元の長さ) × pauseLengthScale ÷ 話速`）で伸縮します。句読点のない息継ぎの間は変えません。モデルが句読点で間を置かずに読んだところには、間を足しません（長い文を分けて合成したつなぎ目は除きます） |
| 疑問文の語尾上げ（`enable_interrogative_upspeak`） | 「？」で終わる句の終わり 0.15 秒（÷ 話速）の音高を、VOICEVOX と同じく ln F0 で +0.3 まで上げます（VoxCPM2 がもう上げているときも足します）。エディタでは「設定 → オプション → 実験的機能」 |
| モーラごとの音高・音素の長さ（設定で「使う」にしたとき） | 文を入れた時点で一度合成し、その音声から読み（モーラ）と子音・母音の長さ・音高を読み取って返します。調整した分だけ、その音声を加工して鳴らします（下記） |
| 歌唱（設定で「使う」にしたとき。試験的） | 歌詞をいったん読み上げ、その音声を音符の長さ・高さに合わせて加工して歌わせます（下記） |
| ユーザー辞書 | 単語の表記を読み（カタカナ）に置き換えてから合成します。アクセント型と品詞は保存しますが、読み上げには使いません |
| 未知の英単語をカタカナ読みに変換 | 日本語の文（かなを含む文）の中の英単語をカタカナにしてから合成します（`enable_katakana_english`、エディタの既定はオン）。かなを含まない文（英語や中国語の文）は、そのままその言語で読みます。大文字だけの語（`AI`、`NHK`）は 1 文字ずつ（エーアイ）、ほかは VOICEVOX の [kanalizer](https://github.com/VOICEVOX/kanalizer) のモデルで（`voice` → ボイス）。日本語の文の中の英単語も英語らしく読ませたいときは、エディタでオフにしてください（「設定 → オプション」） |
| キャラクター情報のリソースを URL で返す | 立ち絵・サンプル音声を `/_resources/<sha256>` の URL で返します |
| 音声ライブラリの管理 | 声のセットを入れる・外す（下記） |
| 音量・前後の無音・サンプリングレート・ステレオ | 従来どおり |

- 音高・抑揚・無音・語尾上げ・話速の調整は合成した音声を後から加工するので、大きく動かすほど音が不自然になります
- どれも既定の値（話速 1、音高 0、抑揚 1、`pauseLength` なし・`pauseLengthScale` 1、語尾上げは「？」がないとき）では音声に手を加えません
- ユーザー辞書は `%LOCALAPPDATA%\VoxCpm\voicevox-user-dict.json`（`VOXCPM_CACHE` があればその下）に保存します。エディタは起動時に
  自分の辞書をすべてのエンジンに写すので、エディタの「辞書 → 読み方＆アクセント辞書」で登録した単語がそのまま効きます
  （起動時に読めない単語があったときは、その単語だけを外して起動し、元のファイルを `voicevox-user-dict.json.bak` に残します）
- kanalizer のモデル（約 4.4 MB、MIT License）は初回の起動時に Hugging Face（`VOICEVOX/kanalizer-model` の決まった版）から取得します。
  取得できないときは英単語をそのまま渡します

対応していないもの（マニフェストで「なし」）:

- **モーフィング**: VoxCPM2 は参照音声の続きとして話す作りで、2 つの声を比で混ぜられる「声の条件」を持ちません
- **ストリーミング合成**（音声を作りながら再生）: VOICEVOX のエディタは、WAV の頭に書かれた長さの分だけ音声を読みます。
  VoxCPM2 は話し終えるまで長さが決まらないので、作り始めた時点で正しい長さを書けません（エディタの再生と書き出しは、
  `/synthesis` で作り終えた音声を受け取ります）

## モーラ・音素の調整（設定で「使う」にしたとき）

エディタが文を受け取った時点で（`audio_query`）その文を一度合成し、音素認識のモデルでその音声を聞き取って、聞こえた読み（モーラ）と、
その音声で測った子音・母音の長さと音高（ln F0）を返します。アクセント句は、句読点のほか、ひらがなのあとに漢字・カタカナなどが来るところ
（明日の／会議は／午後三時から／始まります）で分けます。エディタに出る値は、どれも実際に鳴る音声の値です。同じ文・同じスタイルなら
同じ音声になるので（シードを文とスタイルから決めています）、合成のときに測り直した値とクエリの値を比べ、違うところだけを調整として音声に当てます。

| エディタの操作 | 音声への当て方 |
| --- | --- |
| 子音・母音の長さ | その区間を音の高さを変えずに伸縮します（WSOLA） |
| モーラの音高 | そのモーラの F0 を動かします（TD-PSOLA。母音の中ほどで指定の高さにし、隣のモーラとは直線でつなぎます） |
| 句読点の無音の長さ | その句読点の無音を指定の長さにします |
| アクセントの型 | 音を作り直さず、東京式の型で高・低が入れ替わるモーラだけを、その句で測った高低の差（0.1〜0.25）だけ上げ下げします |
| 読みの打ち直し | その句を打ち直したカナで読ませて、文を合成し直します |
| 句の分割・結合、リセット | 測り直した値を返します（音は変わりません） |

- 合成した音声は覚えておくので（24 文まで）、再生はすぐです。そのかわり文を入れるたびに 1 回合成が走ります
  （CPU モードでは 4 秒の文に約 20 秒。GPU モードを勧めます）
- 音素認識のモデル（[japanese-hubert-base-phoneme-ctc-v4](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v4) の ONNX 版、
  約 120 MB、Apache License 2.0）は、使うにして起動したときに Hugging Face（`mikasa0231/japanese-hubert-base-phoneme-ctc-v4-onnx` の決まった版）から取得し、
  ハッシュを確かめます。ONNX Runtime（MIT License）で CPU で動かします。取得できないときは、使わないときと同じ動き（文の各文字をモーラとして返す）になります
- クエリにはカナの読みしか載らないので、どの読みがどの文（漢字かな交じり）だったかを `%LOCALAPPDATA%\VoxCpm\voicevox-readings.json`
  （`VOXCPM_CACHE` があればその下）に覚えておきます。入れた文がこのファイルに残ります（3000 文まで、古いものから消します）。
  覚えていない読みは、カナのまま読ませます
- 使わないときに作ったクエリ（文の各文字のモーラ）は、使うにしたあとも今までどおり合成し、モーラの値は読みません
- 音素認識は日本語のモデルです。かなも漢字も含まない文（英語・韓国語などの文）は音素認識にかけず、使わないときと同じく
  文の各文字をモーラとして返し、書いたとおりに読ませます（話速・音高などの調整は効きます。モーラごとの調整はできません）
- 認識を間違えることがあります（「今日は」→ キョーワ、など）。そのときは読みを打ち直してください。表示するアクセントは、測った音高から推した型です

## ソング（設定で「使う」にしたとき。試験的）

VoxCPM2 は歌えないので、歌詞を読み上げた音声を楽譜に合わせて加工します。本物の歌声ではなく「話し声を歌わせた」ものです。

- 設定で使うにして再起動すると、どの声も「歌手」になり（スタイルの名前はトークと同じ「ノーマル」。ID は別）、エディタのソングで選べます。
  歌い方を決める「歌唱スタイル」（エディタの「歌い方」）も同じ声のものを使います
- 楽譜を受け取ると（`sing_frame_audio_query`）、休符で区切った歌詞を、各モーラを伸ばしたカナ（「さくら」→ サークーラー）で読み上げ、
  音素認識のモデルで子音・母音の位置を聞き取ります。子音は VOICEVOX と同じく前の音符の終わりに置き、母音が音符の頭から始まるようにします
- 合成（`frame_synthesis`）では、1 回の TD-PSOLA で長さと高さを同時に変えます。母音の頭と終わりは話したときの速さのまま、
  中ほどだけを引き延ばし、音高を音符の高さにします（音符の間はなめらかにつなぎ、長い音符には軽いビブラート）。
  エディタで動かした音高（ピッチ）・音量・音素の長さも当てます
- 話し声の高さから 2 倍（1 オクターブ）を超えて上げ下げはしないので、それより高い・低い音符は届きません
  （女声1 で「かえるのうた」を C4〜G4 で歌わせると、D4〜G4 は ±44 セント以内、話し声から遠い C4 は届かず +419 セント）
- 休符で区切ったフレーズごとに 1 回合成が走ります。合成した音声は覚えておくので、歌詞が同じなら、音符の高さや長さを変えても読み直しません
- 歌詞は 1 音符に 1 モーラ（「きゃ」「ん」「っ」「ー」も 1 つ）です
- 音素認識のモデルは「モーラ・音素の調整」と同じものを使います。取得できないときは、ソングの API は 503 を返します

### VOICEVOX の歌い方

トラックの「歌い方」で、VOICEVOX ENGINE の歌い方（今は「波音リツ（VOICEVOX）」）も選べます。音素の長さ・音の高さ・音量を
VOICEVOX の歌唱モデルが作り、声は VoxCPM2 の歌手のままです。

- VOICEVOX のエディタは、歌い方の問い合わせを歌手と同じエンジンに送ります。そこでこのエンジンが VOICEVOX ENGINE の歌い方を
  自分のスタイル（`singing_teacher`、歌い方専用）として出し、問い合わせを VOICEVOX ENGINE に取り次ぎます
- VOICEVOX ENGINE（エディタと一緒に起動する `http://127.0.0.1:50021`）が動いている必要があります。動いていないときは、
  前に見つけた歌い方（`voicevox-teachers.json` に覚えたもの）を一覧に出し、問い合わせは 503 を返します
- 問い合わせ先はこの PC の http の URL だけで、リダイレクトはたどりません。URL がこのエンジン自身なら使いません。
  問い合わせには印のヘッダー（`X-VoxCpm-Teacher-Lookup`）を付け、それを受けたエンジンは歌い方を一覧に出しません
  （Irodori-TTS のエンジンの `X-Irodori-Teacher-Lookup` も同じに扱うので、2 つのエンジンの URL が向き合っても問い合わせがめぐりません）
- 音量は VOICEVOX の値の 0.07 を、このエンジンの 1（読み上げたままの大きさ）にします
- アイコンはこのエンジンが作ったものです。キャラクターの利用規約は、VOICEVOX ENGINE から取り寄せて、歌い方の利用規約に載せます

## 音声ライブラリ（`.vvlib`）

声のファイルをまとめた ZIP を、`POST /install_library/<UUID>` に送ると声フォルダに入り、`POST /uninstall_library/<UUID>` で外れます。
入れた声は、エディタでは「エンジン → VoxCPM2 → 再起動」のあとに話者一覧に出ます。

```text
my-voices.vvlib（ZIP）
  vvlib_manifest.json    下記
  mio.wav                声（参照音声。ファイル名が話者名）
  mio.txt                その WAV の読み上げ文（任意。あると ultimate cloning）
  mio.json               その声の設定（任意。style・cfg_value など。声フォルダの .json と同じ）
  mio.png                その声のアイコンと立ち絵（任意）
```

```json
{
  "manifest_version": "0.15.0",
  "name": "ライブラリの名前",
  "version": "1.0.0",
  "uuid": "送り先の URL と同じ UUID",
  "brand_name": "VoxCPM2",
  "engine_name": "VoxCPM2",
  "engine_uuid": "d9f93ea5-5910-44c5-853d-963b042722cf"
}
```

```powershell
curl.exe -X POST --data-binary "@my-voices.vvlib" http://127.0.0.1:50131/install_library/<UUID>
curl.exe http://127.0.0.1:50131/installed_libraries
curl.exe -X POST http://127.0.0.1:50131/uninstall_library/<UUID>
```

- ファイルはフォルダーに入れず ZIP の一番上に置きます。使えるのは `.wav`・`.txt`・`.json`・`.png` だけで、WAV が 1 つは要ります
- 声フォルダにある声と同じ名前の声は入れられません（`.txt` や `.json` だけでも、その声の読み上げ文や設定が変わってしまうため）。
  ほかのライブラリの声とも同じです
- `.json` の `ref_wav`・`prompt_wav` には、同じライブラリに入っている WAV のファイル名だけを書けます
  （パスを書けると、PC の中の任意の WAV を声にでき、サンプル音声として渡せてしまうため）
- 同じ UUID の新しい版を送ると、前の版のファイルを置き換えます。何を入れたかは声フォルダの `.libraries\<UUID>.json` に記録し、
  外すときはその分だけを消します。ライブラリが入れたのではないファイルは、置き換えも削除もしません
- VOICEVOX ENGINE と違い、ダウンロード一覧（`/downloadable_libraries`）は空です。ライブラリは持っている人が送ります
- 1 つのライブラリは展開して 1 GiB までです

## 仕組み（API の対応）

VOICEVOX のエディタが呼ぶ API のうち、トーク（読み上げ）に要るものを `--voicevox` で足しています（`VoicevoxApi.cs`）。

| VOICEVOX ENGINE の API | このエンジン |
| --- | --- |
| `GET /version`・`/engine_manifest`・`/supported_devices`・`/core_versions` | 版・マニフェスト・使える装置（`cuda` = NVIDIA のドライバーがある） |
| `GET /speakers`・`/speaker_info` | 声フォルダの声 = 話者（スタイルは「ノーマル」1 つ）。ID は声の名前から作るので、再起動しても変わりません |
| `POST /initialize_speaker`・`GET /is_initialized_speaker` | モデルの読み込みを待つ／読み込み済みか |
| `POST /audio_query`・`/accent_phrases` | 文を句読点で区切り、1 文字を 1 モーラとして返します（下記）。モーラ・音素の調整を使うときは、合成した音声から読んだモーラと値 |
| `POST /mora_data`・`/mora_length`・`/mora_pitch` | モーラ・音素の調整を使うときは、その文の音声で測った長さ・音高。使わないときは受け取ったアクセント句をそのまま返します |
| `POST /synthesis`・`/cancellable_synthesis`・`/multi_synthesis` | 合成（WAV / ZIP） |
| `POST /connect_waves` | WAV をつなぐ |
| `GET /setting`・`GET` / `POST /setting/values` | このエンジンの設定画面と、その値（上記。VOICEVOX ENGINE の `/setting` とは中身が違います） |
| `GET /singers`・`/singer_info` | ソングを使うときは、すべての話者（スタイルは歌唱用、`type` は `sing`）と、VOICEVOX の歌い方（`singing_teacher`）。使わないときは空 |
| `POST /sing_frame_audio_query`・`/sing_frame_f0`・`/sing_frame_volume`・`/frame_synthesis` | ソングを使うときの歌唱（上記）。VOICEVOX の歌い方のスタイルは VOICEVOX ENGINE に取り次ぎます。使わないときは 404 |
| `GET /user_dict`、`POST /user_dict_word`・`/import_user_dict`、`PUT` / `DELETE /user_dict_word/<UUID>` | ユーザー辞書 |
| `GET /downloadable_libraries`・`/installed_libraries`、`POST /install_library/<UUID>`・`/uninstall_library/<UUID>` | 音声ライブラリ（ダウンロード一覧は空） |
| `GET /_resources/<sha256>` | `/speaker_info`・`/singer_info` を `resource_format=url` で呼んだときの立ち絵・サンプル音声 |
| `GET /presets`、`POST /morphable_targets`・`/validate_kana` | 対応していない機能。空の答え（モーフィングはどの組も不可）を返します |

- **文の受け渡し**: VoxCPM2 は文から直接音声を作り、アクセントやモーラを持ちません。そこで `audio_query` の
  アクセント句は「句読点で区切った文の各文字」をモーラの文字として持たせ、`synthesis` で文字をつなぎ直して元の文に戻します。
  エディタでアクセント句をつないだり分けたり、読みをカナで打ち直したりしても、文字をつなげば文になります
  （モーラ・音素の調整を使うときは、聞き取ったモーラと、覚えておいた元の文を使います。上記）
- **調整**: 「エディタで使える機能」のとおりです。モーフィング・ユーザー辞書・音声ライブラリの管理などは
  マニフェストの `supported_features` で「なし」にしているので、エディタはこれらを出しません
- 長い文は、サーバーの `/v1/audio/speech` と同じ規則（句読点で 80 文字ごと）で分けて、同じシードで合成し、つなげて返します
- CORS: エディタ（`app://.`）と、`http://localhost` / `127.0.0.1` のページからの呼び出しを許可します（VOICEVOX ENGINE の既定と同じ）。
  それ以外のサイトのページからブラウザ経由で来た呼び出し（`Origin` が付いたもの）は、CORS の事前確認がない単純なリクエストも含めて 403 で断ります。
  ブラウザ以外のプログラム（`Origin` を付けない。Speech.dll など）はそのまま使えます。受け付けるホスト名は IP アドレス・`localhost`・この PC の名前だけです
  （DNS rebinding 対策。`--allowed-hosts` で追加）。この 2 つは `--voicevox` なしの起動にも効きます
- 入力の上限: 文は 4096 文字まで、前後の無音は 0〜30 秒、`pitchScale` は −1〜1、`intonationScale`・`pauseLengthScale` は 0〜10、
  `pauseLength` は null か 0〜30 秒、句読点の間を延ばした結果は 600 秒まで、楽譜は 30000 フレーム（約 5 分）まで、`multi_synthesis` は 1 回に 100 個まで。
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
  （マニフェスト・アイコン・説明・設定画面）は VoxCPM-csharp と同じ Apache License 2.0 です。モーラ・音素の調整とソングのために
  ONNX Runtime（MIT License）を同梱し、音素認識のモデル（Apache License 2.0）は使うときに取得します。英単語のカタカナ読みは
  kanalizer（VOICEVOX、MIT License）の推論部分の移植で、そのモデル（MIT License）は初回に取得します
- `src/VoxCpm.Server/Voicevox/` と `src/VoxCpm/Audio/` の音高・伸縮の処理は Irodori-TTS-csharp（MIT License）の VOICEVOX 互換部分に由来します（[NOTICE](../NOTICE)）
- モデルの利用条件は openbmb/VoxCPM2 のモデルカード（Apache License 2.0）に従ってください
- 他人の声を本人の許可なく参照音声に使わないでください
