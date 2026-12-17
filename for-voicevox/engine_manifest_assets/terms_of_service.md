# VoxCPM2（VOICEVOX 互換エンジン）利用規約

このエンジンは、多言語の音声合成モデル [VoxCPM2](https://github.com/OpenBMB/VoxCPM)（OpenBMB）の推論部分を
C# に移植した [VoxCPM-csharp](https://github.com/nmori/VoxCPM-csharp) を、VOICEVOX から呼べるようにしたものです。
VOICEVOX 公式のエンジンではありません。このエンジンについての問い合わせを、VOICEVOX の開発元や OpenBMB にしないでください。

## ソフトウェアのライセンス

- VoxCPM-csharp: Apache License 2.0（VoxCPM の移植。一部は Irodori-TTS-csharp（MIT License）に由来します）
- 同梱しているライブラリ（TorchSharp、LibTorch ほか）のライセンスは、
  VOICEVOX の「ヘルプ → VoxCPM2 → ライセンス情報」と、エンジンのフォルダの `license\` にあります。

## モデル

音声合成モデルとトークナイザーは、初めて起動したときに Hugging Face から取得します（配布物には含まれていません）。

- openbmb/VoxCPM2（Apache License 2.0）

モデルの利用条件は、モデルカード（https://huggingface.co/openbmb/VoxCPM2）に従ってください。

## 声（参照音声）について

このエンジンの話者は、声フォルダに置いた参照音声の声を真似て話します。

- 参照音声に使う声の権利は、その声の持ち主にあります。本人の許可なく他人の声を使わないでください。
- 生成した音声を、本人へのなりすまし、詐欺、そのほか人を誤解させる目的に使わないでください。
- 合成音声であることを、必要に応じて明示してください。
- 最初から入っている声（男声1〜4、女声1〜4、子供1〜4、英語・韓国語・タイ語・ベトナム語の声）は、
  VoxCPM2 の声の設計（参照音声なし、声の説明文から生成）で作った声で、実在の人物の声ではありません。

## 免責

このソフトウェアは現状のまま提供され、明示・黙示を問わず、いかなる保証もありません。
このソフトウェアの利用によって生じたいかなる損害についても、作者は責任を負いません。
