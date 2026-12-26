# Windowsでd1-2BをFastFlowLMで実行する

[使い方](README.md) · [English](../fastflow.md)

`--fastflow`を指定すると、[FastFlowLMのd1エンジン](https://github.com/ROCm/FastFlowLM/blob/f7680d64e5552c005ae5a3308706303f95a4425e/docs/docs/models/d1.md)でXDNA 2のNPUを使えます。実験版です。[専用のBFP16重み](https://huggingface.co/FastFlowLM/D1-2B-NPU2)を使うため、既定のRyzen AI SDK版（INT4）と判定が変わる場合があります。切り替える前に、利用する場面に近い正解付きデータで確認してください。

## 準備と実行

Windows 11 x64、Python 3.12、AVX-512対応CPU、XRT対応のAMD NPUドライバー、Visual C++ランタイム（x64）が必要です。[ビルド済み版](https://github.com/tomhda/d1-2b-ryzen-ai-npu/releases/tag/v0.3.0)には128行・256行・512行のカーネルが含まれます。MSVCやDockerを用意せずに使えます。

リポジトリのルートから実行します。`$ff`には半角英数字のパスを指定してください。BFP16モデルは約2.43 GBです。既存のINT4版があれば、`$prompt`にそのフォルダーを指定し、最初の`hf download`を省略できます。プロンプトのフォルダーに含まれるPythonコードをローカルで実行します。

```powershell
$ff = "$HOME\d1-fastflow"
$prompt = "$ff\prompt"
python -m pip install -e ".[download]"
hf download Tomoali/d1-2B-ryzen-ai-npu --revision ae67cd30340935e7f0cd6c5dec42fc589851967a --include "*.py" --include "calibration.json" --include "tokenizer*.json" --include "config.json" --include "LICENSE" --include "NOTICE" --local-dir $prompt
hf download FastFlowLM/D1-2B-NPU2 --revision 79a934a74004c4571160408a03e3809a4bdf31c9 --local-dir "$ff\D1-2B-NPU2"
python tools/build_fastflow.py $ff --prebuilt
$env:FLM_PREFILL_THREADS = "8"
python -m d1npu2 decide --model $prompt --fastflow $ff --questions examples/questions.json --state "Please refund the duplicate charge."
python -m d1npu2 screen-check --model $prompt --fastflow $ff --image screenshot.png
```

`--prebuilt` はモデル、設定、配布ZIPのSHA-256を確認してから展開します。ZIPを手元に保存した場合は `--prebuilt ファイル名.zip` と指定できます。v0.2.0から更新する場合は実行中のセッションを閉じ、`$ff\native` を未使用のフォルダ名に変更してから、v0.3.0のソースで `python tools/build_fastflow.py $ff --prebuilt` を実行します。重みとプロンプト用のファイルはそのまま使えます。`--packed-projections` や `--profile-dir` などのSDK用オプションとは併用できません。

### ソースからビルドする場合

MSVC x64ビルドツールとWindows SDKを用意し、上のコマンドから `--prebuilt` を外すと標準の512行版になります。[ビルドスクリプト](../../tools/build_fastflow.py)が指定した版のFastFlowLMとXRTの部品を取得し、[ハッシュ](../../tools/fastflow.sha256)を検証します。既存のセッションは再ビルド前に閉じてください。

## AVX-512を使う高速版のビルドと計測

```powershell
python tools/build_fastflow.py $ff --optimized-host
$env:FLM_PREFILL_THREADS = "8"
python examples/benchmark_fastflow.py --model $prompt --fastflow $ff --output measurements.json
```

[高速版](../../tools/fastflow_host.py)は[ビルド用のファイル](../../tools/fastflow_host.sha256)を約92 MB追加で取得し、手元の接続用DLLを置き換えます。最初の入力整形後は末尾の余白に対するCPU処理を省き、画像の正規化にはAVX-512を使います。通常版と高速版の両方で、RGB画素の並べ替えをC++で行います。モデルの重み、NPUカーネル、Attentionマスクは共通です。通常版に戻すにはセッションを閉じて `python tools/build_fastflow.py $ff` を実行します。

[計測スクリプト](../../examples/benchmark_fastflow.py)は4種類のサンプルを毎回並べ替え、各5回のウォームアップ後に1件ずつ20回計測します。トークン数と繰り返し時の出力の一致を確認し、中央値を表示します。ビルド間の回答と確率は、同じPython環境で `answer_sha256` を比較できます。NPUの電力設定は変更しません。出力ファイル名は実行ごとに変えてください。

WindowsのRyzen AI 7 PRO 350をACに接続し、NPUをTurbo、CPUを8スレッドに設定して、高速版を各入力20回ずつ3セット計測しました。画像は800×480から640×512に変換し、毎回1,280パッチをすべて処理します。プロンプト作成と回答の整形を計測に含め、モデルの読み込みとファイル入出力は除きました。

| 単発の入力 | 60回の中央値 | セットごとの中央値の範囲 |
|---|---:|---:|
| テキスト123トークン・3問 | 84.5 ms | 82.0～87.0 ms |
| テキスト676トークン・3問 | 172.4 ms | 164.2～174.1 ms |
| テキスト1,244トークン・3問 | 259.8 ms | 248.7～264.7 ms |
| 画像とテキスト431トークン・4問 | 202.0 ms | 198.0～207.3 ms |

## 短文用の128行NPUカーネル

[短文対応版](../../tools/fastflow_short.py)は、質問を含めた入力が1組で128トークン以下のときに、専用のNPUカーネルを選びます。各コアが32行を処理し、2つのバッファで重みの読み込みと計算を並行します。NPUでQ・K・Vを計算する間に、CPUでAttentionのゲートを計算します。v0.3.0では、入力が1組で513〜768トークンのときに[256行版](#長文判定)を使います。これら以外の長さの入力、独立した複数組の一括処理、画像エンコーダーには従来のカーネルを使います。モデルの重みは共通です。制御パケットによる切り替えを有効にして使ってください。

各コアの積和演算の順序は、512行版が先頭128行を処理する際の順序に揃えました。112件の入力で両版を比較し、192件すべてで回答と確率が一致しました。

ビルド済み版をインストールした場合は、以下のビルド手順を省略できます。

[ビルドスクリプト](../../tools/build_short_kernel.py)は、バージョンを固定したAMD FastFlowLMのLinux環境でカーネルを作ります。DockerをLinuxコンテナ用に設定し、リポジトリのルートで実行します。最初のコマンドには新しい出力先を指定してください。Windows側のビルドにはMSVCが必要です。接続用DLLの更新前に、実行中のセッションを閉じてください。

```powershell
$short = "$ff\kernel-128"
python tools/build_short_kernel.py $short
python tools/build_fastflow.py $ff --short-kernel $short
$env:FLM_PREFILL_THREADS = "8"
python examples/benchmark_fastflow.py --model $prompt --fastflow $ff --short-only --repeats 50
```

既存のLinux環境でビルドする場合は、最初のコマンドに `--prepare-only` を付けます。[指定イメージ](../../tools/build_short_kernel.py)内で出力先に移動し、`bash compile.sh` を実行してください。生成された `kernel` サブフォルダを `--short-kernel` に渡します。どちらの方法でも、Windows側でカーネルと切り替え命令を検証します。512行版に戻すには `--optimized-host` だけを付けて再ビルドします。

同じWindows機でNPUをTurbo、CPUを8スレッドに設定し、123トークンの入力を512行版、128行版、128行版、512行版の順で測定しました。各セット5回のウォームアップ後に50回ずつ単発で実行し、各版100回の中央値は **79.47 msから51.88 msへ34.7%短縮**しました。回答と確率のハッシュは一致しました。NPUをDefaultに戻して別に50回測った128行版の中央値は65.43 msでした。

v0.2.0で上と同じ4種類の入力を混ぜた計測では、短文60回の中央値は **57.67 ms** でした。各セットの中央値は56.58、57.69、57.91 msです。ほかの入力の中央値は676トークンが167.13 ms、1,244トークンが256.43 ms、画像が194.36 msでした。この3種類は従来の512行版を使うため、以前の計測との差を短文カーネルの効果としては扱えません。

## 長文判定

[ビルド済み版](#準備と実行)には以下の最適化が含まれています。ソースからビルドする場合のみ、新しい `$ff` フォルダに同じ `D1-2B-NPU2` の重みを用意し、上記のビルド環境で次のコマンドを実行します。

```powershell
python tools/build_short_kernel.py "$ff\kernel-128"
python tools/build_short_kernel.py "$ff\kernel-256" --rows 256
python tools/build_fastflow.py $ff --short-kernel "$ff\kernel-128" --medium-kernel "$ff\kernel-256"
```

入力と設問を合わせて513〜768トークンの単一入力は、256行ずつ3回に分け、同じXRTコンテキスト内で処理します。入出力の行を並べ替えて512行版と積和の順番をそろえ、推論の途中でカーネルを切り替える負担を避けます。769トークン以上では、重みを読み直す回数を抑えるために512行版を使います。

512トークンを超える単一入力では、CPUがゲートの値を4つずつ計算します。最後のAttentionまでは全行を処理します。すべての判定位置と、それぞれの直前6行が最後のブロックに収まる場合に限り、以降の射影と最終層の畳み込みをそのブロックに絞ります。複数の入力をまとめて処理する場合は、全ブロックを残します。

Ryzen AI 7 PRO 350搭載のWindows機で、AC接続、NPUはTurbo、CPUは8スレッドに設定しました。[ベンチマーク](../../examples/benchmark_fastflow.py)の合成テキスト2件に各3問を付け、同じPC内でHTTP経由の応答時間を測定しました。表の上から順に実行し、次に逆順で実行しています。各回、入力ごとに4回のウォームアップ後に16回計測しました。表は各32回の中央値です。2件とも3構成で判定確率が一致しました。

| 構成 | 676トークン | 1,244トークン |
|---|---:|---:|
| FastFlowLM 1.0.17 | 217.3 ms | 317.3 ms |
| v0.2.0 | 207.1 ms | 306.0 ms |
| v0.3.0 | 191.9 ms | 289.6 ms |

別途、77件の入力でv0.2.0とv0.3.0を照合し、288問すべてで判定と確率が一致しました。[HTTP計測の全サンプル](https://github.com/tomhda/d1-2b-ryzen-ai-npu/releases/download/v0.3.0/d1-2b-0.3.0-benchmarks.json)も公開しています。

この表はHTTPの送受信を含みます。前節の同一プロセス内の計測とは区間が異なるため、比較には表内の数値を使ってください。

## 1件あたりの電力量

短文3問をTurboで連続処理すると、128行版は512行版に比べて、1件あたりの電力量が **システム全体で38.9%、NPUで28.2%減りました**。同じBFP16の重みを使い、512行、128行、128行、512行の順で、毎回48件のウォームアップ後に256件を測りました。上の速度テストとは別の測定です。

| 短文カーネル | 中央値（ms） | 全体（W） | NPU（W） | 全体（J/件） | NPU（J/件） |
|---|---:|---:|---:|---:|---:|
| 512行 | 100.76 | 33.28 | 0.55 | 3.36 | 0.055 |
| 128行 | 61.03 | 33.65 | 0.65 | 2.06 | 0.040 |

### 短文3問（123トークン）

| NPUモード | 中央値（ms） | 全体（W） | NPU（W） | 全体（J/件） | NPU（J/件） |
|---|---:|---:|---:|---:|---:|
| Default | 65.14 | 38.80 | 0.88 | 2.56 | 0.058 |
| Powersaver | 97.36 | 37.18 | 0.62 | 3.64 | 0.061 |
| Balanced | 77.95 | 38.70 | 0.77 | 3.00 | 0.060 |
| Performance | 77.01 | 36.46 | 0.60 | 2.83 | 0.046 |
| Turbo | 59.82 | 35.92 | 0.66 | 2.17 | 0.040 |

### 画像付き4問（431トークン）

| NPUモード | 中央値（ms） | 全体（W） | NPU（W） | 全体（J/件） | NPU（J/件） |
|---|---:|---:|---:|---:|---:|
| Default | 247.75 | 41.08 | 0.65 | 9.93 | 0.156 |
| Powersaver | 316.86 | 40.01 | 0.57 | 12.69 | 0.182 |
| Balanced | 249.60 | 38.03 | 0.49 | 9.50 | 0.122 |
| Performance | 249.08 | 36.27 | 0.47 | 9.07 | 0.118 |
| Turbo | 218.60 | 35.65 | 0.48 | 7.86 | 0.105 |

今回の2周分を合算すると、システム全体の電力量はどちらの入力でもTurboが最小で、Defaultより短文で15.5%、画像で20.9%少なくなりました。測定中にシステム電力が変動し、Defaultの画像1件は1周目が11.52 J、2周目が8.35 Jでした。モード以外の影響も含む結果です。

### 測定条件と再現方法

Windows 11のRyzen AI 7 PRO 350をACに接続し、ドライバー32.0.20102.4480、CPU 8スレッドで実行しました。5モードの比較にはv0.2.0のビルド済み版を使いました。短文には128行、画像付きの入力には512行のカーネルを使い、画像は毎回640×512に変換して1,280パッチすべてを計算しました。

1件は[サンプル](../../examples/benchmark_fastflow.py)の質問をまとめた1回の `decide()` です。モデルを読み込んだまま、各モードで待機時電力を6秒間測りました。ウォームアップは短文48回、画像12回で、その直後に短文256件、画像64件をそれぞれ連続処理しました。2周目はモードと入力の順序を両方反転しました。回答と確率は公開版のベンチマークと一致しました。

[各回の記録](../fastflow-energy.json)から、Windows Energy Meterの平均電力に測定秒数を掛け、2回分の合計を総件数で割りました。Wは時間で重み付けした平均、msは全件の中央値です。全体にはNPUと他のアプリの消費分も含み、待機時電力（6.2〜11.6 W）は差し引いていません。[SDK版の測定](how-it-works.md#1画面あたりの電力量)は画像と質問が異なります。

[測定スクリプト](../../tools/measure_fastflow_energy.py)は現在のNPUモードを維持します。リポジトリのルートから実行し、2周目は `--reverse` を追加して保存先を変えてください。短文だけを比較する場合は両方のビルドで `--short-only` を使います。モダンスタンバイで積算値が止まった場合はPCを復帰させ、再測定してください。

```powershell
$env:FLM_PREFILL_THREADS = "8"
python -m tools.measure_fastflow_energy --model $prompt --fastflow $ff --output energy.json
```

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

既定では質問を最大12問の組に分け、組ごとに独立したAttentionマスクを使います。各組を256行単位にそろえ、合計4096行まで一緒にNPUに渡します。複数組の行列演算では合計を512行単位に切り上げます。たとえば685トークンと1073トークンの2組を別々に実行すると計2560行、一緒に実行すると2048行です。`packed_tokens`は組ごとの元の長さ、`language_s`はまとめて実行した単位ごとの秒数です。

NPUは投影演算、ゲート付きFFN、Attentionを担当します。CPUは画像の前処理、正規化、畳み込み、回答の採点などを行います。[接続用DLL](../../native/fastflow.cpp)は選択肢に必要なトークンのスコアだけを返し、既存のプロンプト処理で確率の補正としきい値判定を行います。

## 画像と質問の設定

同じ`FastFlowD1`セッションでは、直前の画像特徴を既定で再利用します。リサイズ後の画像サイズとRGB画素のSHA-256で照合するため、同じファイル名で画像を更新した場合も区別できます。言語モデルは毎回、その時点の状態と質問を処理します。再利用を無効にするには、初期化時に`cache_image=False`を指定します。CLIを起動し直すとキャッシュは引き継がれません。

```powershell
python -m d1npu2 screen-check --model $prompt --fastflow $ff --image screenshot.png --image-size 480x256 --pack-questions
```

```python
with FastFlowD1(root / "prompt", root, pack_questions=True) as model:
    first = model.decide("Inspect this screen.", questions, "screenshot.png", image_size=(800, 448))
    again = model.decide("Check for errors.", questions, "screenshot.png", image_size=(800, 448))
    print(model.last_timing["vision_cached"], model.last_timing["question_counts"])
```

以前の接続用DLLを使っている場合は、`python tools/build_fastflow.py $ff`で再ビルドしてください。重みの再取得は不要です。

- `--image-size 幅x高さ`で指定したサイズに画像全体をリサイズします。切り抜きや縦横比の自動調整は行いません。幅と高さは32の正の倍数、総画素数は65,536〜1,638,400です。既定は640×384です。32×32画素ごとに1トークンを使い、テキストと合わせて1組あたり4,096トークンまで処理できます。
- `--pack-questions`は、[質問の文面と順序を保って区切りを選びます](../../d1npu2/packing.py)。1組は最大16問です。既定の12問区切りで処理でき、512行単位の計算回数が同じなら区切りを変えません。同じ組に入る質問によって状態の表現が変わるため、判定が変わる場合があります。

### 解像度の選び方

Ryzen AI 7 PRO 350で、48画面それぞれに24問ずつ、3種類の解像度で質問しました。画像特徴は毎回計算しています。処理時間はウォームアップ後のPython呼び出しの中央値で、リサイズを含みます。1,152件中1,068件に正解ラベルがあります。表の区切りは今回の質問文での結果です。

| 入力 | 質問の区切り | 中央値 | 正解数 |
|---|---|---:|---:|
| 480×256・自動調整 | 10問＋14問 | 397 ms | 931 / 1,068 |
| 640×384・既定 | 12問＋12問 | 519 ms | 938 / 1,068 |
| 800×448・自動調整 | 14問＋10問 | 568 ms | 962 / 1,068 |

480×256は全48画面で既定より高速でした。既定と比べて、正解ラベルのある判定のうち37件が改善し、44件が悪化しました。800×448では34件が改善し、10件が悪化しました。実際に使う画面でも確認してください。

最初の24画面で**640×384に固定**して16問を処理すると、区切りの自動調整で416 msから336 msに短縮し、384件中5件の判定が変わりました。同じ画面への追加質問で画像特徴を再利用すると、3問は220 msから136 ms、24問は505 msから430 msに短縮しました。計648問すべてで、画像特徴を再計算した場合と回答・確率が一致しました。

## 640×384でのSDK版との比較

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
