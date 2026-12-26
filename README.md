# d1-2B on the Ryzen AI NPU

Framework-free runtime for [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) on AMD Ryzen AI 300-series processors (XDNA 2). The language model's main dense projections and the complete vision neural network run on the NPU. Converted model: [Tomoali/d1-2B-ryzen-ai-npu](https://huggingface.co/Tomoali/d1-2B-ryzen-ai-npu).

[日本語](docs/ja/README.md) · [How it works and where time goes](docs/how-it-works.md)

d1 returns calibrated probabilities for typed questions without generating text. This runtime supports `noul` (yes/no), `choice` and `score`, with text and at most one image. It packs up to 12 questions per forward pass, uses a 4096-token context and automatically resizes input images to **640×384**. Audio, video and extraction question types are not supported.

The [experimental FastFlowLM backend](docs/fastflow.md) uses separate BFP16 weights and Windows XRT. It supports [image reuse, resizing and question grouping](docs/fastflow.md#image-reuse-size-and-question-grouping). Some decisions differ from the SDK backend.

The [prebuilt Windows runtime](docs/fastflow.md#setup) includes a [128-row kernel for short inputs](docs/fastflow.md#optional-128-row-npu-kernel) and a [256-row kernel for 513–768 tokens](docs/fastflow.md#long-text). On a Ryzen AI 7 PRO 350 in NPU Turbo mode, v0.3.0 answered three questions over local HTTP in a median of **191.9 ms at 676 tokens** and **289.6 ms at 1,244 tokens**. See [energy per request across five NPU modes](docs/fastflow.md#energy-per-request).

Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM) when you select `--fastflow`.

## Requirements and installation

- Windows 11, Ryzen AI 300-series NPU and its driver.
- [Ryzen AI Software](https://ryzenai.docs.amd.com/) 1.9.0 (ONNX Runtime 1.30) or 1.8.0 (ONNX Runtime 1.27). Use the Python environment and deployment from the same SDK.

Both versions run the same converted weights. Switching SDKs can change probabilities and decisions near a threshold. Keep the previous SDK available when validating a migration.

### Ryzen AI 1.9.0

Run these commands in PowerShell using the SDK's Python. If you already have the model, skip the download and use its directory with `--model`.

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
```

The model download is about 2.4 GB. The package uses NumPy, Pillow and tokenizers. It does not require PyTorch, transformers or torchvision. Do not replace Ryzen AI's ONNX Runtime with the PyPI `onnxruntime` package. The separate module name `d1npu2` allows installation alongside the 3B runtime.

## Use

The examples assume that `python` points to the matching SDK environment. In the PowerShell setup above, use `& $python` instead.

```bash
python -m d1npu2 screen-check --model C:/models/d1-2B-ryzen-ai-npu --image screenshot.png
python -m d1npu2 decide --model C:/models/d1-2B-ryzen-ai-npu --state "Please refund the duplicate charge." --questions examples/questions.json
```

For your own questions, use the JSON form in [examples/questions.json](examples/questions.json). `--state @message.txt` reads UTF-8 text. Add `--image` to a `decide` request. `--output answers.json` writes the same JSON that is printed to stdout. Provider diagnostics go to stderr. The three-question screen preset is a generic example, not an accuracy-tuned benchmark.

```python
from d1npu2 import D1

model = D1("C:/models/d1-2B-ryzen-ai-npu")
answers = model.decide("Inspect the screenshot.", {
    "login": {"type": "noul", "instructions": "Is a sign-in form visible?"}
}, image="screenshot.png")
```

Use one model instance per process and serialize requests. Native providers can fail during Python shutdown; the CLI flushes its result and exits with `os._exit`. Embedded applications should account for the same native-provider limitation.

In a standalone Python script, after writing all results, use `sys.stdout.flush(); sys.stderr.flush(); os._exit(0)` (import `sys` and `os` first) to avoid native interpreter teardown.

### Optional tiled attention

For long inputs or multiple questions, add `--tiled-attention` to `decide` or `screen-check`, or pass `tiled_attention=True` to `D1`. Short inputs can be slower. The standard ONNX Runtime operators remain the default.

On Ryzen AI 1.9.0, tiling cut median time by **6.6%** for 24 questions per screenshot. The three-question preset took about the same time either way. See [how the mask lets the CPU skip work](docs/how-it-works.md#how-tiled-attention-works) and the [paired measurements](#sdk-comparison).

The optional CPU operators skip masked blocks in six question-set layers and reuse up to 256 preceding tokens per tile in five local layers. The runtime checks the original d1-2B language graph and rewrites it in memory. It reuses the same weights and vision cache. NPU projection placement is unchanged.

Both SDKs use the included Windows x64 DLL and their own `onnx` package. To preserve the standard kernel's FP32 rounding, local layers use 128 rows per tile on 1.8.0 and 256 on 1.9.0. The attention window stays at 256 tokens.

To rebuild the shared DLL, run `python tools/build_attention.py` in the **1.8.0** environment with MSVC x64 Build Tools and a Windows SDK installed. Run `python -m unittest discover -s tests -v` in either SDK to compare the CPU operators. Set `D1_2B_MODEL` to the model directory for the graph test and `D1_2B_TEST_MAX=1` for the 4096-token reference test.

### Optional fused SwiGLU

Add `--fused-swiglu` to `decide` or `screen-check`, or pass `fused_swiglu=True` to `D1`. You can use this independently or together with `--tiled-attention`. It requires the included DLL, the SDK's `onnx` package and AVX-512F/BW on the CPU. Both options default to off.

The [fused CPU operator](docs/how-it-works.md#fused-swiglu) combines the activation, multiplication and three type conversions in each of 24 layers. All 143 language projections still run on the NPU. No model download or cache rebuild is needed. On Ryzen AI 1.9.0 with tiling enabled, fusion reduced median time by **14.4% for 24 questions** and **12.2% for three questions**. See [energy per screen across five NPU modes](docs/how-it-works.md#energy-per-screen).

### Packed projections on Ryzen AI 1.9.0

For multiple questions per screenshot, try `--tiled-attention --packed-projections` with `decide` or `screen-check`. In Python, pass `tiled_attention=True, packed_projections=True` to `D1`. Packing includes fused SwiGLU and also works with standard attention. It uses the same CPU instruction set and DLL as fused SwiGLU. It is off by default.

[Grouping projections that share an input](docs/how-it-works.md#packed-projections) reduces the number of NPU projection calls from 143 to 97 per language pass. The existing model files and vision cache work as they are. On 24 screenshots, the median fell by **12.2% for 24 questions** and **4.7% for three** compared with tiled attention plus fused SwiGLU.

### First image setup

When you process an image for the first time, the application automatically generates the data needed to run the vision model on your NPU. This can take about 10 minutes. Later runs automatically reuse the saved data, so you can continue using the same commands.

The runtime stores each SDK's vision data separately under `%LOCALAPPDATA%/d1npu2` or your `--cache-dir`. Version 1.8.0 keeps its existing layout. Version 1.9.0 uses the `ryzen-ai-1.9.0` subdirectory and compiles once on the first image. The default installations are `C:/Program Files/RyzenAI/1.8.0` and `%USERPROFILE%/RyzenAI/1.9.0`. For a custom installation, pass its root or deployment directory with `--ryzen-ai-dir`.

#### If the environment changes or setup fails

After changing the NPU or driver, select an empty directory with `--cache-dir` to generate data for the new environment. Use the same option if the application reports incomplete or incompatible execution data. You do not need to download the model again. Existing generated files are retained when an error is reported.

## NPU execution and measurements

- Vision: one NPU graph, with attention/rotary decomposition and an equivalent 2048×2 projector split. Original GELU attributes are preserved.
- Language: 143 main projections on the NPU, grouped into 97 calls when packing is enabled. Dense weights are 4-bit, embedding weights 8-bit, attention gates FP32. Embeddings, language Attention/Conv and image preprocessing retain CPU work. This does not mean 100% NPU utilization.
- `--profile-dir profiles` records execution-provider placement and rejects observed vision CPU fallback or missing language NPU projection events.

### SDK comparison

Median seconds per screenshot on a Ryzen AI 7 PRO 350, 32 GB RAM, Windows 11, driver 32.0.20102.4480. The packing comparison uses 24 screenshots. Earlier comparisons use 12 each. Both configurations processed each screen in turn, alternating which went first. The runs used four language threads, a warm vision cache, two warm-up requests and no profiling. The 24-question workload uses two packs of 12. The three-question workload uses the screen preset.

| Comparison | 24 questions | 3 questions |
|---|---:|---:|
| Standard, 1.8.0 → 1.9.0 | 2.270 → 2.004 | 0.530 → 0.474 |
| Tiled, 1.8.0 → 1.9.0 | 2.238 → 2.097 | 0.541 → 0.489 |
| 1.9.0, standard → tiled | 2.204 → 2.060 | 0.496 → 0.499 |
| 1.8.0 standard → 1.9.0 tiled | 2.536 → 2.142 | 0.566 → 0.500 |
| 1.9.0, tiled → tiled + fused SwiGLU | 2.280 → 1.951 | 0.577 → 0.507 |
| 1.9.0, tiled + fused SwiGLU → tiled + packed projections | 1.682 → 1.478 | 0.479 → 0.457 |

On 1.9.0, standard and tiled logits matched bit for bit on all 46 forward passes in their paired run, including warm-ups and long text. Across SDKs, 1,143 of 1,152 decisions agreed on the 48 screenshots with 24 questions each. The comparison used saved 1.8.0 results for 12 of the screens. Of 1,054 labeled decisions, 899 were correct on 1.8.0 and 902 on 1.9.0. This small difference does not establish an accuracy improvement.

### Memory and CPU reference

On a Ryzen AI 7 PRO 350 / 32 GB / Windows 11 / Ryzen AI Software 1.8.0, a separate benchmark used two screenshots, 24 questions (two sets of 12), three passes, profiling off and four counterbalanced pairs. Both model configurations ran without PyTorch, transformers or torchvision and used the same SDK. The 3B figures apply to its framework-free configuration, not its transformers-based configuration:

| Whole-PC physical RAM increase | 2B | Framework-free 3B |
|---|---:|---:|
| After inference, median | 4.279 GB | 4.460 GB |
| During inference, median | 4.265 GB | 4.427 GB |

The change is system physical total minus available, relative to a six-second pre-launch baseline. Background applications were retained; these are whole-PC changes, not dedicated model allocations. GB means 10⁹ bytes. The 2B increase was about 0.16–0.18 GB lower in this protocol. These figures do not measure the packaged CLI's startup or first compilation.

On a separate 48-decision comparison against the same-weight CPU model, 47 decisions agreed and the largest probability difference was 0.03363. This is limited validation, not a general accuracy guarantee or a measurement of the example screen preset.

## Model layout and assembly

The Hugging Face model contains native `vision/`, converted `language/`, the tokenizer, original prompt/media/calibration/packing source, licenses and file checksums. NPU execution data is generated during use rather than included in the download. SDK DLLs must be installed separately.

[conversion/assemble.py](conversion/assemble.py) assembles **already converted** language and vision files into this layout. It is not a complete upstream-to-NPU conversion pipeline. The runtime weights preserve the converted architecture, quantization and 4096-token context.

## License

The independent wrapper is MIT licensed ([LICENSE](LICENSE), [NOTICE](NOTICE)). Model files and upstream checkpoint code are under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/d1-2B/blob/main/LICENSE), distributed with the model. Its commercial-use limitation applies to legal entities at or above USD 10 million annual revenue; see the complete license. This project is not affiliated with Liquid AI or AMD.
