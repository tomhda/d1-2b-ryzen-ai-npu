---
library_name: onnxruntime
license: other
license_name: lfm1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
base_model:
- LiquidAI/d1-2B
- LiquidAI/d1-2B-ONNX
base_model_relation: quantized
tags:
- liquid
- lfm3
- onnx
- ryzen-ai
- npu
- decision
language:
- en
- ja
---

# d1-2B for AMD Ryzen AI NPU

[LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) for the NPU on AMD Ryzen AI 300-series processors (XDNA 2). The [Windows 11 runtime](https://github.com/tomhda/d1-2b-ryzen-ai-npu) supports Ryzen AI Software **1.9.0** and **1.8.0**. Both versions use the same model files, converted with 1.8.0.

[日本語](#日本語) · [Setup](https://github.com/tomhda/d1-2b-ryzen-ai-npu#requirements-and-installation) · [How it works](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/how-it-works.md)

## December 27, 2026 · [Windows runtime v0.3.0](https://github.com/tomhda/d1-2b-ryzen-ai-npu/releases/tag/v0.3.0)

The optional FastFlowLM backend now includes a 256-row NPU kernel for single inputs of 513–768 tokens. On a Ryzen AI 7 PRO 350 in NPU Turbo mode, three questions took a median of **191.9 ms at 676 tokens** and **289.6 ms at 1,244 tokens** over local HTTP (32 calls each). [Setup and measurements](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/v0.3.0/docs/fastflow.md#long-text)

These results use [FastFlowLM’s separate BFP16 weights](https://huggingface.co/FastFlowLM/D1-2B-NPU2). The INT4 weights hosted here are unchanged.

## December 19, 2026 · FastFlowLM energy per request

With the [separate FastFlowLM BFP16 weights](https://huggingface.co/FastFlowLM/D1-2B-NPU2), switching from the 512-row to the 128-row NPU kernel cut **whole-system energy per request by 38.9%**. For the INT4 model hosted here, see the [screenshot energy measurements](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/how-it-works.md#energy-per-screen).

| Energy per request | 512 rows | 128 rows | Reduction |
|---|---:|---:|---:|
| Whole system | 3.36 J | 2.06 J | 38.9% |
| NPU only | 0.055 J | 0.040 J | 28.2% |

Each request covered three questions on a 123-token text input. On a Ryzen AI 7 PRO 350 with AC power and NPU Turbo, we measured two batches of 256 requests per kernel after warm-up. Windows Energy Meter readings include idle power. The system total includes the NPU. [Test conditions and results across five power modes](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/8241fd1a027e65135f2795ac630c4e795a576cc6/docs/fastflow.md#energy-per-request)

## December 18, 2026 · [Windows runtime v0.2.0](https://github.com/tomhda/d1-2b-ryzen-ai-npu/releases/tag/v0.2.0)

**Using this INT4 model?** Keep your files and update the runtime. On Ryzen AI 1.9.0, try `--tiled-attention --packed-projections`. [Packing projections](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/v0.2.0/docs/how-it-works.md#packed-projections) cuts the number of NPU projection calls from 143 to 97 per language pass. On 24 screenshots with 24 questions each, median latency fell from 1.682 to 1.478 seconds (12.2%) compared with tiled attention and fused SwiGLU on a Ryzen AI 7 PRO 350.

**Trying FastFlowLM?** The [experimental Windows backend](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/v0.2.0/docs/fastflow.md#setup) uses [separate BFP16 weights](https://huggingface.co/FastFlowLM/D1-2B-NPU2). Run `python tools/build_fastflow.py $ff --prebuilt` after downloading those weights. The ZIP includes the AVX-512 host and a 128-row NPU kernel. It also supports image feature reuse, adjustable image sizes and question grouping. Check decisions on your own examples when switching backends.

For 123 tokens and three questions, the new kernel reduced median latency from **79.47 to 51.88 ms** (34.7%) against the 512-row FastFlowLM build. Each build ran 100 warmed single requests on AC with NPU Turbo and eight CPU threads. The same short request measured 57.67 ms when mixed with longer inputs and images. [Benchmark details](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/v0.2.0/docs/fastflow.md#optional-128-row-npu-kernel)

## December 18, 2026 · Optional fused SwiGLU

Update the [Windows runtime](https://github.com/tomhda/d1-2b-ryzen-ai-npu/commit/6b6a3aedd32b6a3f36facf8d6ed4de9f37121f96) and add `--fused-swiglu` to `decide` or `screen-check`. The option works on Ryzen AI 1.9.0 and 1.8.0, with or without `--tiled-attention`. It requires AVX-512F and AVX-512BW on the CPU. **Keep your existing model files.**

On a Ryzen AI 7 PRO 350 with Ryzen AI 1.9.0, we timed both configurations on the same 12 screenshots after warm-up. Tiled attention was enabled throughout.

| Questions per screenshot | Tiled attention | With fused SwiGLU | Median latency reduction |
|---|---:|---:|---:|
| 24 | 2.280 s | 1.951 s | **14.4%** |
| 3 | 0.577 s | 0.507 s | **12.2%** |

All 444 answers and probabilities matched across the full test, including warm-ups and long text. The CPU combines activation, multiplication and type conversions in 24 layers. All 143 main projections still run on the NPU. See the [implementation and benchmarks](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/how-it-works.md#fused-swiglu) and [energy per screen across five power modes](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/how-it-works.md#energy-per-screen).

## December 12, 2026 · Ryzen AI 1.9.0 and optional tiled CPU attention

On a Ryzen AI 7 PRO 350, switching from 1.8.0 with standard attention to 1.9.0 with tiled attention **reduced median latency by 15.6%** for 24 questions per screenshot. In a separate test on 1.9.0, enabling tiling alone reduced median latency by 6.6%.

| Configuration change | Median for 24 questions | Median for 3 questions |
|---|---:|---:|
| 1.8.0 standard → 1.9.0 tiled | 2.536 s → 2.142 s | 0.566 s → 0.500 s |
| 1.9.0 standard → 1.9.0 tiled | 2.204 s → 2.060 s | 0.496 s → 0.499 s |

Each row uses a different set of 12 screenshots. Within each row, both configurations processed the same screenshots after warm-up. The runtime split the 24 questions into two groups of 12. See the [benchmark and validation results](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/31fc63869b814adab000eef9f3641c877d1c11c0/docs/how-it-works.md#measured-time-per-request).

For the three-question screen preset, keep the default standard attention. For longer inputs or more questions, try adding `--tiled-attention` to `decide` or `screen-check` on either SDK. On 1.9.0, all 444 answers and probabilities matched between the two modes. Switching SDKs changed 9 of 1,152 decisions, so recheck cases close to your decision thresholds.

## Use

**Already have the model?** Run `git pull --ff-only` on the runtime's `main` branch. If you switch SDKs, install the runtime in the new SDK's Python environment. Skip the download step and pass your existing model directory to `--model`.

Use the Python environment and ONNX Runtime supplied by the same SDK. Ryzen AI 1.9.0 includes ONNX Runtime 1.30 and 1.8.0 includes 1.27. Do not install the PyPI `onnxruntime` package over the SDK version.

### Ryzen AI 1.9.0 (PowerShell)

```powershell
git clone https://github.com/tomhda/d1-2b-ryzen-ai-npu.git
cd d1-2b-ryzen-ai-npu
$python = "$env:USERPROFILE\RyzenAI\ryzen-ai-1.9.0\Scripts\python.exe"
& $python -m pip install -e ".[download]"
& $python -m d1npu2 download --to C:/models/d1-2B-ryzen-ai-npu
& $python -m d1npu2 screen-check --model C:/models/d1-2B-ryzen-ai-npu --image screenshot.png
```

### Ryzen AI 1.8.0 (conda)

```bash
conda create --clone ryzen-ai-1.8.0 -n d1npu2
conda activate d1npu2
git clone https://github.com/tomhda/d1-2b-ryzen-ai-npu.git
cd d1-2b-ryzen-ai-npu
pip install -e ".[download]"
python -m d1npu2 download --to C:/models/d1-2B-ryzen-ai-npu
python -m d1npu2 screen-check --model C:/models/d1-2B-ryzen-ai-npu --image screenshot.png
```

Each SDK compiles the vision model the first time it processes an image. This can take about 10 minutes. The runtime [caches the result separately for each SDK](https://github.com/tomhda/d1-2b-ryzen-ai-npu#first-image-setup). Switching attention modes within the same SDK reuses the cache.

## Format and scope

- About 2.4 GB of model files, with checksums in `model-manifest.json`.
- 4-bit language dense projections, 8-bit embedding, FP32 attention gates; 4096-token runtime context.
- Vision: floating-point ONNX with automatic input-image resizing to 640×384, decomposed attention/rotary and an equivalent 2048×2 projector split preserving the original GELU attributes.
- One image and text; `noul`, `choice`, `score` questions; up to 12 questions per packed forward.
- By default, the 143 main language projections and the complete vision NN run on the NPU. Embedding, language Attention/Conv and preprocessing retain CPU work. This is not a claim of 100% NPU utilization.
- Audio, video and extraction question types are not supported by this runtime.

The original prompt, media, calibration and packing source are included. No PyTorch, transformers or torchvision import is needed. The model is a decision model, not a text-generating chat model.

## Validation

A 48-decision same-weight CPU comparison agreed on 47 decisions, with a maximum probability difference of 0.03363. This limited test is not a general accuracy guarantee or the accuracy of the example screen preset.

A separate two-screenshot / 24-question / three-pass comparison used profiling-off fresh processes in four counterbalanced pairs. Both the 2B and 3B configurations ran without PyTorch, transformers or torchvision and used the same SDK. Whole-PC physical RAM increase after inference was 4.279 GB for 2B and 4.460 GB for 3B; during inference it was 4.265 GB and 4.427 GB. Hardware: Ryzen AI 7 PRO 350, 32 GB, Windows 11, Ryzen AI Software 1.8.0. These system total-minus-available changes include background variation, not dedicated model allocation. They do not measure this packaged CLI's startup or first compilation.

## License and attribution

Model files and upstream checkpoint source use the LFM Open License v1.0 (`LICENSE`). Converted and restructured files are identified in `NOTICE`. The model license restricts commercial use by legal entities at or above USD 10 million annual revenue; read the complete license. The independent runtime wrapper has a separate MIT license. AMD SDK DLLs are not redistributed. This project is not affiliated with Liquid AI or AMD.

## 日本語

Windows 11とAMD Ryzen AI 300シリーズのNPUでd1-2Bを利用できます。Ryzen AI Software **1.9.0**（ONNX Runtime 1.30）と**1.8.0**（同1.27）に対応しています。PyTorch・transformers・torchvisionは不要です。

### 2026年12月27日　[Windows版 v0.3.0](https://github.com/tomhda/d1-2b-ryzen-ai-npu/releases/tag/v0.3.0)

FastFlowLM版に、入力が1組で513〜768トークンのときに使う256行のNPUカーネルを追加しました。Ryzen AI 7 PRO 350のNPUをTurboに設定し、ローカルHTTP経由で各3問を32回ずつ測定しました。中央値は **676トークンで191.9 ms、1,244トークンで289.6 ms** です。[導入手順と測定条件](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/v0.3.0/docs/ja/fastflow.md#長文判定)

測定には[FastFlowLM専用のBFP16重み](https://huggingface.co/FastFlowLM/D1-2B-NPU2)を使いました。ここで配布しているINT4の重みに変更はありません。

### 2026年12月19日　FastFlowLMの短文1件あたりの電力量

[FastFlowLM用のBFP16モデル](https://huggingface.co/FastFlowLM/D1-2B-NPU2)でNPUカーネルを512行版から128行版に切り替えると、**1件あたりの電力量がシステム全体で38.9%減りました**。このページで配布するINT4モデルの結果は、[画面判定時の電力量](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/ja/how-it-works.md#1画面あたりの電力量)に掲載しています。

| 1件あたりの電力量 | 512行版 | 128行版 | 削減率 |
|---|---:|---:|---:|
| システム全体 | 3.36 J | 2.06 J | 38.9% |
| NPU単体 | 0.055 J | 0.040 J | 28.2% |

123トークンの短文に対する3問をまとめて1件としました。Ryzen AI 7 PRO 350（AC接続、NPU Turbo）で、ウォームアップ後に256件を連続処理する測定を各カーネルで2回行いました。Windows Energy Meterの値から待機時電力は差し引いていません。システム全体の値にはNPUも含みます。[測定条件と電源モード5種類の結果](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/8241fd1a027e65135f2795ac630c4e795a576cc6/docs/ja/fastflow.md#1件あたりの電力量)

### 2026年12月18日　[Windows版 v0.2.0](https://github.com/tomhda/d1-2b-ryzen-ai-npu/releases/tag/v0.2.0)

**このページのINT4モデルを使う場合**は、モデルをそのままに実行プログラムを更新してください。Ryzen AI 1.9.0で `--tiled-attention --packed-projections` を指定すると、[投影演算をまとめて](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/v0.2.0/docs/ja/how-it-works.md#投影演算のまとめ方)NPUの呼び出しを143回から97回に減らせます。Ryzen AI 7 PRO 350で24画面を各24問ずつ判定したところ、タイル化とSwiGLU融合を併用したときに比べ、中央値が1.682秒から1.478秒へ12.2%短縮しました。

**[FastFlowLM実験版](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/v0.2.0/docs/ja/fastflow.md#準備と実行)** には[別のBFP16モデル](https://huggingface.co/FastFlowLM/D1-2B-NPU2)が必要です。モデルの取得後に `python tools/build_fastflow.py $ff --prebuilt` を実行すると、AVX-512対応のDLLと短文用の128行NPUカーネルを使えます。画像特徴の再利用、解像度の指定、質問のグループ分けにも対応しました。INT4版と判定が変わる場合があるため、切り替え前に実際の入力で確認してください。

123トークン・3問の短文を続けて処理した場合、FastFlowLMの512行版と比べて中央値が **79.47 msから51.88 msへ34.7%短縮**しました。AC接続、NPU Turbo、CPU 8スレッドでウォームアップ後に各100回測定しました。長文や画像を混ぜた場合の短文の中央値は57.67 msです。[測定条件と結果](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/v0.2.0/docs/ja/fastflow.md#短文用の128行npuカーネル)

### 2026年12月18日　SwiGLUの融合で画面の判定を高速化

[実行プログラム](https://github.com/tomhda/d1-2b-ryzen-ai-npu/commit/6b6a3aedd32b6a3f36facf8d6ed4de9f37121f96)を更新し、`decide` または `screen-check` に `--fused-swiglu` を追加してください。Ryzen AI 1.9.0と1.8.0の両方で、単独でも `--tiled-attention` と併用しても使えます。CPUはAVX-512FとAVX-512BWに対応している必要があります。**モデルの再ダウンロードは不要です。**

Ryzen AI 7 PRO 350、Ryzen AI 1.9.0で、ウォームアップ後に同じ12画面を比較しました。タイル化を有効にした状態でSwiGLUの融合を加えると、処理時間の中央値は1画面24問で2.280秒から1.951秒へ**14.4%短縮**、3問で0.577秒から0.507秒へ**12.2%短縮**しました。初回と長文を含む444問すべてで回答と確率が一致しました。

24層で活性化関数、乗算、型変換を1つのCPU演算にまとめました。主要な投影演算143回は引き続きNPUで実行します。[高速化の仕組みと測定条件](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/ja/how-it-works.md#swigluの融合)と[電源モード別の電力量](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/ja/how-it-works.md#1画面あたりの電力量)を公開しています。

### 2026年12月12日　Ryzen AI 1.9.0への対応とCPUでのAttentionの高速化

Ryzen AI 7 PRO 350で、12枚のスクリーンショットに対して1画面あたり24問ずつ処理しました。1.8.0の標準設定から1.9.0に移行してタイル化を有効にすると、処理時間の中央値は2.536秒から2.142秒へ**15.6%短縮**しました。別の12画面を使い、1.9.0でタイル化の有無だけを変えた場合は**6.6%短縮**しました。付属の3問ではタイル化による差がほぼないため、標準設定がおすすめです。

長文や多数の質問を扱う場合は、どちらのSDKでも `decide` または `screen-check` に `--tiled-attention` を追加して試せます。1.9.0ではタイル化の有無で444問すべての回答と確率が一致しました。SDKを変えた比較では1,152問中9問で判定が変わったため、移行時はしきい値に近い入力を再確認してください。[高速化の仕組みと測定条件](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/ja/how-it-works.md)

**すでにモデルをお持ちの場合は、再ダウンロードも再変換も不要です。** 実行プログラムの `main` ブランチで `git pull --ff-only` を実行してください。SDKを変更する場合は、[日本語の手順](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/ja/README.md)に沿って新しいSDKのPython環境に実行プログラムをインストールし、`--model` に既存のモデルフォルダーを指定してください。

画像処理に必要なデータはSDKごとに初回のみ自動生成します。約10分かかる場合があります。同じSDKでタイル化を切り替えるときは、生成済みのデータをそのまま使えます。

画像は1枚まで指定でき、640×384へ自動でサイズを調整します。入力長の上限は4096トークンで、`noul`（はい・いいえ）・`choice`（選択式）・`score`（段階評価）の質問に対応します。主な投影演算と画像のニューラルネットワーク全体をNPUで処理し、埋め込み、言語モデルの注意機構・畳み込み、画像の前処理にはCPU処理が残ります。

モデルはLFM Open License v1.0、実行プログラムはMITです。詳しい使い方は[日本語の説明](https://github.com/tomhda/d1-2b-ryzen-ai-npu/blob/main/docs/ja/README.md)を参照してください。
