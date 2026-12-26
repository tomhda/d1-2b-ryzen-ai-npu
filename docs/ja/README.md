# Ryzen AI NPUで動くd1-2B

[LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B)を、AMD Ryzen AI 300シリーズのNPUで実行できます。言語モデルの主な投影演算と画像のニューラルネットワーク全体をNPUで処理し、PyTorch・transformers・torchvisionを使いません。

[English](../../README.md) · [高速化の仕組みと処理時間の内訳](how-it-works.md)

[FastFlowLM実験版](fastflow.md)は専用のBFP16重みを使い、WindowsのXRT経由で実行します。[画像特徴の再利用、解像度の指定、質問の区切りの自動調整](fastflow.md#画像と質問の設定)に対応しています。SDK版と判定が変わる場合があります。

[Windows用のビルド済み版](fastflow.md#準備と実行)には、[短文用の128行カーネル](fastflow.md#短文用の128行npuカーネル)と[513〜768トークン用の256行カーネル](fastflow.md#長文判定)が含まれます。Ryzen AI 7 PRO 350のNPUをTurboに設定し、v0.3.0でローカルHTTP経由の応答時間を測定しました。各3問の判定にかかった時間の中央値は、**676トークンで191.9 ms、1,244トークンで289.6 ms** でした。[短文と画像の電力量を5つのNPUモードで比較](fastflow.md#1件あたりの電力量)した結果も掲載しています。

## インストールと実行

Windows 11、NPUドライバー、Ryzen AI Software 1.9.0または1.8.0が必要です。1.9.0にはONNX Runtime 1.30、1.8.0には1.27が付属します。使用するSDKのPython環境と実行用DLLをそろえ、ONNX RuntimeをPyPI版で置き換えないでください。

どちらのSDKでも同じモデルを使えます。SDKを切り替えると出力確率が変わり、しきい値に近い質問では判定が変わる場合があります。移行時は以前の環境を残し、実際に使う入力で確認してください。

### Ryzen AI 1.9.0

PowerShellからSDKのPythonを指定します。すでにモデルがある場合はダウンロードを省き、保存先を`--model`に指定してください。

```powershell
git clone https://github.com/tomhda/d1-2b-ryzen-ai-npu.git
cd d1-2b-ryzen-ai-npu
$python = "$env:USERPROFILE\RyzenAI\ryzen-ai-1.9.0\Scripts\python.exe"
& $python -m pip install -e ".[download]"
& $python -m d1npu2 download --to C:/models/d1-2B-ryzen-ai-npu
& $python -m d1npu2 screen-check --model C:/models/d1-2B-ryzen-ai-npu --image screenshot.png
```

### Ryzen AI 1.8.0

```bash
conda create --clone ryzen-ai-1.8.0 -n d1npu2
conda activate d1npu2
git clone https://github.com/tomhda/d1-2b-ryzen-ai-npu.git
cd d1-2b-ryzen-ai-npu
pip install -e ".[download]"
python -m d1npu2 download --to C:/models/d1-2B-ryzen-ai-npu
python -m d1npu2 screen-check --model C:/models/d1-2B-ryzen-ai-npu --image screenshot.png
```

モデルのダウンロード容量は約2.4GBです。初めて画像を処理すると、お使いのNPUに必要な実行用データをPC上に自動生成します。約10分かかる場合がありますが、以降の実行では保存済みのデータを自動的に再利用します。そのまま同じコマンドで利用を続けられます。

## 質問と画像の指定

`noul`（はい・いいえ）、`choice`（選択式）、`score`（段階評価）の質問に対応します。1回の推論に最大12問をまとめ、入力長の上限は4096トークンです。画像は1枚まで指定でき、640×384へ自動でサイズを調整します。音声・動画・抽出型の質問には対応していません。

独自の質問は`examples/questions.json`を参考に作成し、次のように指定します。上記のPowerShellで1.9.0を使う場合、コマンド先頭の`python`は`& $python`に読み替えてください。

```bash
python -m d1npu2 decide --model C:/models/d1-2B-ryzen-ai-npu --state @message.txt --questions questions.json
```

`message.txt`はUTF-8で保存してください。画像を加える場合は`--image screenshot.png`、結果をファイルに保存する場合は`--output answers.json`を指定します。NPUへの処理割り当てを確認する場合は`--profile-dir profiles`を指定できます。

## 長文や複数の質問を処理する場合

`decide`または`screen-check`に`--tiled-attention`を追加すると、CPUで実行するAttentionを小さなブロックに分けます。Pythonからは`D1`に`tiled_attention=True`を指定します。短い入力では遅くなることもあるため、既定では標準の演算を使います。

Ryzen AI 1.9.0では、タイル化によって1画面24問の処理時間の中央値が**6.6%短縮**しました。付属の3問ではほぼ同じでした。[どの計算を省けるか](how-it-works.md#タイル化で省ける計算)と[SDK別の実測値](#sdk別の処理時間)を掲載しています。

6層では別の質問を参照できないブロックを省き、残る5層では各ブロックの直前の最大256トークンを再利用します。この5層は標準演算の丸め順に合わせ、1.8.0では128行、1.9.0では256行ずつ処理します。参照範囲は同じです。同じSDK内で切り替える場合、モデルの再変換や画像キャッシュの再生成は不要です。

両方のSDKで同梱のWindows x64用DLLと各SDK付属の`onnx`を使います。共通のDLLをソースから再ビルドする場合は、MSVCのx64ビルドツールとWindows SDKを用意し、Ryzen AI 1.8.0の環境で`python tools/build_attention.py`を実行してください。

## SwiGLUの融合

`decide`と`screen-check`で`--fused-swiglu`を指定できます。Pythonでは`D1`に`fused_swiglu=True`を渡します。単独でも`--tiled-attention`と併用しても動作します。どちらも既定では無効です。同梱のDLL、SDK付属の`onnx`、AVX-512FとAVX-512BWに対応したCPUが必要です。

言語モデルの24層で、活性化関数、乗算、3回の型変換を[1つのCPU演算](how-it-works.md#swigluの融合)にまとめます。主要な投影演算143回は引き続きNPUで実行します。モデルの再取得やキャッシュの再生成は不要です。Ryzen AI 1.9.0のタイル版に融合を加えると、処理時間の中央値が**24問で14.4%、3問で12.2%短縮**しました。[NPUの5モードで測った電力量](how-it-works.md#1画面あたりの電力量)も掲載しています。

## Ryzen AI 1.9.0で投影演算をまとめる

1画面に複数の質問をする場合は、`decide`または`screen-check`で`--tiled-attention --packed-projections`を試してください。Pythonでは`D1`に`tiled_attention=True, packed_projections=True`を渡します。`--packed-projections`にはSwiGLUの融合が含まれ、標準のAttentionでも使えます。必要なCPU命令とDLLはSwiGLU融合と同じです。既定では無効です。

[同じ入力を使う投影演算](how-it-works.md#投影演算のまとめ方)をまとめ、言語推論1回あたりのNPU投影の呼び出しを143回から97回に減らします。モデルと画像キャッシュはそのまま使えます。タイル化とSwiGLU融合を有効にした版と比べて、24画面で処理時間の中央値が**24問で12.2%、3問で4.7%短縮**しました。

## 実行用データの保存先と再生成

画像用の実行データはSDKごとに初回だけ生成します。保存先は`%LOCALAPPDATA%/d1npu2`または`--cache-dir`で指定した場所です。1.8.0の保存先を維持し、1.9.0用はその下の`ryzen-ai-1.9.0`に分けます。SDKを標準の場所（1.8.0は`C:/Program Files/RyzenAI/1.8.0`、1.9.0は`%USERPROFILE%/RyzenAI/1.9.0`）以外に入れた場合は、`--ryzen-ai-dir`でインストール先または`deployment`フォルダを指定できます。

NPU本体・ドライバーを変更した場合は、`--cache-dir`で空の保存先を指定すると、その環境に合った実行用データを生成できます。生成データが不完全、または互換性がないというエラーが表示された場合も同じ操作で再生成してください。モデルを再ダウンロードする必要はありません。エラー時に既存の生成データを自動削除することはありません。

## 処理範囲と実測

画像のニューラルネットワーク全体と言語モデルの主な投影演算143個をNPUで処理します。`--packed-projections`を使うと、これらの投影を97回にまとめて実行します。埋め込み、言語モデルの注意機構・畳み込み、画像の前処理にはCPU処理が残ります。NPU使用率100%を意味するものではありません。

1プロセスで1モデルを使用し、複数の要求は順番に処理してください。実行エンジンの終了処理で問題が起こる場合があるため、コマンドは結果をすべて書き出してからプロセスを終了します。Pythonから直接利用する場合の終了方法は[英語版の使用例](../../README.md#use)を参照してください。

### SDK別の処理時間

Ryzen AI 7 PRO 350、32GB、Windows 11、ドライバー32.0.20102.4480で、1画面あたりの処理時間の中央値を測りました。投影演算をまとめた場合の比較は24画面、それ以前の比較は各12画面です。同じ画面を2構成で順番に処理し、先に動かす構成を1枚ごとに入れ替えました。言語処理は4スレッド、画像キャッシュを再利用し、プロファイルは無効です。最初の2回を除いて集計しました。24問は12問ずつ2回に分け、3問は付属の画面チェックを使いました。

| 比較 | 24問 | 3問 |
|---|---:|---:|
| 標準版同士、1.8.0 → 1.9.0 | 2.270秒 → 2.004秒 | 0.530秒 → 0.474秒 |
| タイル版同士、1.8.0 → 1.9.0 | 2.238秒 → 2.097秒 | 0.541秒 → 0.489秒 |
| 1.9.0、標準版 → タイル版 | 2.204秒 → 2.060秒 | 0.496秒 → 0.499秒 |
| 1.8.0標準版 → 1.9.0タイル版 | 2.536秒 → 2.142秒 | 0.566秒 → 0.500秒 |
| 1.9.0、タイル版 → タイル版＋SwiGLU融合 | 2.280秒 → 1.951秒 | 0.577秒 → 0.507秒 |
| 1.9.0、タイル版＋SwiGLU融合 → タイル版＋投影の一括実行 | 1.682秒 → 1.478秒 | 0.479秒 → 0.457秒 |

1.9.0内の標準版とタイル版は、初回と長文を含む46回の推論すべてで出力ロジットがビット単位で一致しました。SDK間では48画面×24問の1,152判定中1,143件が一致しました。うち12画面は保存済みの1.8.0の結果と比較しています。正解が付いた1,054問では1.8.0が899問、1.9.0が902問正解でした。この差だけで精度向上とは判断できません。

### メモリ使用量とCPUとの比較

24判定の比較試験では、PC全体の物理RAM増分は推論後が2B 4.279GB・3B 4.460GB、推論中が2B 4.265GB・3B 4.427GBでした。測定環境はRyzen AI 7 PRO 350、32GB、Windows 11、Ryzen AI Software 1.8.0です。同じ2画像を3周処理し、実行順を反転させた4ペアを測定しました。両方ともPyTorch・transformers・torchvisionを使わない構成です。

数値は、物理メモリ総量から利用可能量を引いた値の、実行前6秒間の中央値からの増分です。ほかのアプリケーションを起動したまま測定したPC全体の変化であり、モデル専有量や、このコマンドの起動・初回生成にかかる使用量ではありません。GBは10億バイトです。

同一重みのCPUモデルとの別比較では、48判定中47判定が一致し、最大確率差は0.03363でした。限られた試験での結果であり、サンプルの3問設定の精度を評価した数値ではありません。

## ライセンス

この実行プログラムはMIT、モデルと元モデルのコードはLFM Open License v1.0です。年商1,000万米ドル以上の法人の商用利用には同ライセンスの制限があります。全文はモデル付属のLICENSEを確認してください。[英語版](../../README.md)
