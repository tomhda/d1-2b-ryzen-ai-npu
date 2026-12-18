# Windowsでd1-2BをFastFlowLMで実行する

[使い方](README.md) · [English](../fastflow.md)

`--fastflow`を指定すると、[FastFlowLMのd1エンジン](https://github.com/ROCm/FastFlowLM/blob/f7680d64e5552c005ae5a3308706303f95a4425e/docs/docs/models/d1.md)でXDNA 2のNPUを使えます。実験版です。[専用のBFP16重み](https://huggingface.co/FastFlowLM/D1-2B-NPU2)を使うため、既定のRyzen AI SDK版（INT4）と判定が変わる場合があります。切り替える前に、利用する場面に近い正解付きデータで確認してください。

## 準備と実行

Windows x64、Python 3.12、XRT対応のAMD NPUドライバー、MSVC x64ビルドツール、Windows SDKを用意します。リポジトリのルートから実行し、保存先には半角英数字のパスを使ってください。モデルは約2.43 GBです。既存のINT4版があれば、`$prompt`にそのフォルダーを指定して最初の`hf download`を省略できます。プロンプトのフォルダーに含まれるPythonコードをローカルで実行します。

```powershell
$ff = "$HOME\d1-fastflow"
$prompt = "$ff\prompt"
python -m pip install -e ".[download]"
hf download Tomoali/d1-2B-ryzen-ai-npu --revision ae67cd30340935e7f0cd6c5dec42fc589851967a --include "*.py" --include "calibration.json" --include "tokenizer*.json" --include "config.json" --include "LICENSE" --include "NOTICE" --local-dir $prompt
hf download FastFlowLM/D1-2B-NPU2 --revision 79a934a74004c4571160408a03e3809a4bdf31c9 --local-dir "$ff\D1-2B-NPU2"
python tools/build_fastflow.py $ff
python -m d1npu2 decide --model $prompt --fastflow $ff --questions examples/questions.json --state "Please refund the duplicate charge."
python -m d1npu2 screen-check --model $prompt --fastflow $ff --image screenshot.png
```

[ビルドスクリプト](../../tools/build_fastflow.py)が重みと設定のハッシュを検証し、指定した版のFastFlowLMとXRTの部品を取得します。[各ファイルのハッシュ](../../tools/fastflow.sha256)が一致すると、接続用DLLをビルドします。インストール済みのFLMとNPUドライバーには変更を加えません。DLLとカーネルは同じ版の組み合わせで使い、再ビルド前にセッションを閉じてください。`--packed-projections`や`--profile-dir`などのSDK用オプションとは併用できません。

## モデルを読み込んだまま使う

```python
import json
from pathlib import Path
from d1npu2.fastflow import FastFlowD1

root = Path.home() / "d1-fastflow"
questions = json.loads(Path("examples/questions.json").read_text(encoding="utf-8"))
with FastFlowD1(root / "prompt", root) as model:
    results = model.decide_text_batch(["Please refund this.", "My package arrived."], questions)
    print(results, model.last_timing)
```

`decide(state, questions, image=None)`には`D1.decide`と同じ入力を渡せます。`decide_text_batch`は複数の独立したテキストに同じ質問を適用し、入力順に回答を返します。

質問は最大12問の組に分け、組ごとに独立したAttentionマスクを使います。各組を256行単位にそろえ、合計4096行まで一緒にNPUに渡します。行列演算は合計を512行単位に切り上げます。たとえば685トークンと1073トークンの2組を別々に実行すると計2560行、一緒に実行すると2048行です。`packed_tokens`は組ごとの元の長さ、`language_s`はまとめて実行した単位ごとの秒数です。

NPUは投影演算、ゲート付きFFN、Attentionを担当します。CPUは画像の前処理、正規化、畳み込み、回答の採点などを行います。[接続用DLL](../../native/fastflow.cpp)は選択肢に必要なトークンのスコアだけを返し、既存のプロンプト処理で確率の補正としきい値判定を行います。

## 処理時間と判定の違い

Ryzen AI 7 PRO 350搭載のWindows機で、各方式を単独で実行した中央値です。ウォームアップ後のPython呼び出し全体を測りました。画像のリサイズと回答の整形を含み、モデルの読み込みとファイル入出力は除きます。比較対象はRyzen AI 1.9.0の`--tiled-attention --packed-projections`です。画像は同じ24画面を640×384にそろえ、テキストは各長さで3問を10回ずつ測りました。

| 入力 | SDK版 INT4 | FastFlowLM版 BFP16 |
|---|---:|---:|
| 1画面24問 | 1,926 ms | 526 ms |
| 1画面3問 | 474 ms | 232 ms |
| テキスト123トークン | 130 ms | 125 ms |
| テキスト676トークン | 721 ms | 208 ms |
| テキスト1,244トークン | 1,402 ms | 331 ms |

2方式を交互に実行したときの24問の中央値は、SDK版が1,988 ms、FastFlowLM版が517 msでした。SDK版は[以前の測定](how-it-works.md)で1,478 msを記録しており、短縮率には測定ごとのばらつきがあります。FastFlowLM版の12問ずつの個別実行と一括実行では、24画面すべてで回答と確率が一致しました。

方式間で判定が一致したのは、24問で576件中543件、3問で72件中69件です。24問のうち正解ラベルのある538件では、SDK版が456件、FastFlowLM版が465件正解でした。17件が改善し、8件が悪化しました。この結果だけで精度の優劣は判断できません。

125トークンの独立したテキスト8件の一括処理には382 msかかりました。処理量に換算すると1件あたり48 msです。1件だけ渡した場合は128 msでした。入力順を入れ替えた場合も全件で個別実行と同じ回答が得られました。
