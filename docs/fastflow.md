# d1-2B with FastFlowLM on Windows

[Usage](../README.md) · [日本語](ja/fastflow.md)

The experimental `--fastflow` backend runs d1-2B on XDNA 2 via [FastFlowLM’s d1 engine](https://github.com/ROCm/FastFlowLM/blob/f7680d64e5552c005ae5a3308706303f95a4425e/docs/docs/models/d1.md). It uses [separate BFP16 weights](https://huggingface.co/FastFlowLM/D1-2B-NPU2). Check decisions against your own labels before switching. The default Ryzen AI SDK path still uses the original INT4 package.

## Setup

Use Windows 11 x64, Python 3.12, an AVX-512 CPU, an XRT-capable AMD NPU driver and the x64 Visual C++ runtime. The [prebuilt runtime](https://github.com/tomhda/d1-2b-ryzen-ai-npu/releases/tag/v0.3.0) includes the 128-, 256- and 512-row kernels. It runs without a compiler or Docker.

Run from the repository root. Choose an ASCII path for `$ff`. The BFP16 model download is 2.43 GB. If you already have the INT4 package, point `$prompt` at its directory and skip the first `hf download`. The prompt directory contains Python code that runs locally.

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

`--prebuilt` checks the SHA-256 hashes of the weights, configuration and release ZIP before extraction. To use a local copy, pass `--prebuilt path/to/archive.zip`. To upgrade from v0.2.0, close any running sessions, rename `$ff\native` to an unused backup name and rerun `python tools/build_fastflow.py $ff --prebuilt` from the v0.3.0 checkout. The weights and prompt files can stay in place. SDK options such as `--packed-projections` and `--profile-dir` are incompatible with this backend.

### Build from source

Install MSVC x64 Build Tools and a Windows SDK. Omit `--prebuilt` from the command above to build the standard 512-row bridge. The [build script](../tools/build_fastflow.py) downloads pinned FastFlowLM and XRT components and verifies [their hashes](../tools/fastflow.sha256). Close active sessions before rebuilding.

## Optional AVX-512 host build

```powershell
python tools/build_fastflow.py $ff --optimized-host
$env:FLM_PREFILL_THREADS = "8"
python examples/benchmark_fastflow.py --model $prompt --fastflow $ff --output measurements.json
```

The [host build](../tools/fastflow_host.py) downloads about 92 MB of [additional build inputs](../tools/fastflow_host.sha256) and replaces the local bridge. It skips trailing padding in CPU work after the initial packing pass and vectorizes vision normalization. Both builds pack RGB pixels into the NPU layout in C++. The model weights, NPU kernels and attention masks stay the same. To switch back, close the session and run `python tools/build_fastflow.py $ff`.

The [benchmark](../examples/benchmark_fastflow.py) shuffles four synthetic inputs and reports medians for 20 single calls each after five warmups. It checks token counts and repeatability. Compare `answer_sha256` across builds using the same Python environment. The script leaves NPU power settings unchanged. Use a new output filename each time.

On Windows with a Ryzen AI 7 PRO 350 on AC, NPU Turbo and eight CPU threads, the optimized build gave the following results over three runs of 20 timed calls per input. The image test resizes an 800×480 example to 640×512 and encodes all 1,280 patches on every call. Timings include prompt preparation and answer formatting. Model loading and file I/O are excluded.

| Single request | Median of 60 calls | Range of run medians |
|---|---:|---:|
| Text, 123 tokens, 3 questions | 84.5 ms | 82.0–87.0 ms |
| Text, 676 tokens, 3 questions | 172.4 ms | 164.2–174.1 ms |
| Text, 1,244 tokens, 3 questions | 259.8 ms | 248.7–264.7 ms |
| Image and text, 431 tokens, 4 questions | 202.0 ms | 198.0–207.3 ms |

## Optional 128-row NPU kernel

For a single set of up to 128 packed tokens, the [specialized host](../tools/fastflow_short.py) selects a second XRT context. The NPU handles 32 rows per core and alternates two weight buffers. The CPU computes the attention gates while the NPU projects Q, K and V. The v0.3.0 prebuilt runtime also includes the [256-row kernel](#long-text) for single sets of 513–768 tokens. Other input sizes, batches of independent sets and the vision tower keep using the original kernels. All contexts share model weights. The feature requires the normal control-packet switches.

Every core accumulates partial products in the same order as the 512-row kernel uses for its first 128 rows. Across 112 test inputs, both builds returned identical answers and probabilities for all 192 questions.

Skip the following build steps if you installed the prebuilt runtime.

The [kernel builder](../tools/build_short_kernel.py) uses the pinned AMD FastFlowLM toolchain in a Linux container. Run the following from the repository root with Docker configured for Linux containers. Use a fresh output directory for the first command. The Windows host build still needs MSVC. Close active sessions before replacing the bridge.

```powershell
$short = "$ff\kernel-128"
python tools/build_short_kernel.py $short
python tools/build_fastflow.py $ff --short-kernel $short
$env:FLM_PREFILL_THREADS = "8"
python examples/benchmark_fastflow.py --model $prompt --fastflow $ff --short-only --repeats 50
```

With an existing Linux build environment, use `--prepare-only` on the first command, run `bash compile.sh` in the staged folder inside the [pinned image](../tools/build_short_kernel.py), then pass its `kernel` subfolder to `--short-kernel`. Both build paths check the control packets and the kernel payload before installation. Rebuild with just `--optimized-host` to return to the 512-row version.

On the same Windows PC with NPU Turbo and eight CPU threads, we ran the 123-token test in the order 512, 128, 128, 512 rows. Each run had five warmups and 50 single requests. Median latency across 100 requests per build fell from **79.47 to 51.88 ms (34.7%)**. The answer hashes matched. The 128-row build measured 65.43 ms in a separate 50-request run in Default power mode.

In v0.2.0, with all four inputs shuffled as above, the 128-row build measured **57.67 ms** for short text over 60 calls. The three run medians were 56.58, 57.69 and 57.91 ms. The remaining medians were 167.13 ms for 676 tokens, 256.43 ms for 1,244 tokens and 194.36 ms for the image. These three inputs use the existing 512-row path. Differences between runs on that path do not measure the benefit of the short kernel.

## Long text

The [prebuilt runtime](#setup) includes these optimizations. To build from source instead, use the build tools above with a fresh `$ff` directory containing the same `D1-2B-NPU2` weights.

```powershell
python tools/build_short_kernel.py "$ff\kernel-128"
python tools/build_short_kernel.py "$ff\kernel-256" --rows 256
python tools/build_fastflow.py $ff --short-kernel "$ff\kernel-128" --medium-kernel "$ff\kernel-256"
```

A single set of 513–768 packed tokens uses three 256-row parts in one XRT context. Reordering input and output rows preserves the accumulation order of the 512-row kernel. The engine switches kernels only between passes. Larger inputs keep the 512-row kernel to limit weight transfers.

For single sets over 512 tokens, the CPU computes four gates together. All rows participate in the last attention operation. The remaining projections and final convolution use just the last part if it contains every answer position and its six preceding rows. Otherwise, the engine keeps all parts. Batches of independent sets always keep all parts.

On a Ryzen AI 7 PRO 350 (Windows, AC, NPU Turbo, eight CPU threads), we compared three builds over local HTTP using the same two synthetic inputs from [the benchmark](../examples/benchmark_fastflow.py). Each request asked three questions. We ran the builds in the order shown below and then in reverse. Each run had four warmups and 16 timed calls per input. The table gives the median of 32 calls per input and build. The returned probabilities matched across builds.

| Build | 676 tokens | 1,244 tokens |
|---|---:|---:|
| FastFlowLM 1.0.17 | 217.3 ms | 317.3 ms |
| v0.2.0 | 207.1 ms | 306.0 ms |
| v0.3.0 | 191.9 ms | 289.6 ms |

Across a separate set of 77 inputs, v0.3.0 matched v0.2.0 on all 288 answers and their probabilities. [Download the HTTP samples](https://github.com/tomhda/d1-2b-ryzen-ai-npu/releases/download/v0.3.0/d1-2b-0.3.0-benchmarks.json).

These HTTP times include client and server overhead. Compare builds within this table. The earlier in-process measurements use a different timing boundary.

## Energy per request

For three questions on short text in Turbo, the 128-row build used **38.9% less system energy and 28.2% less NPU energy per request** than the 512-row build. Both builds used the same BFP16 weights. We ran the builds in the order 512, 128, 128, 512 with 48 warmups and 256 measured requests per run. This sustained test ran separately from the latency test above.

| Text kernel | Median (ms) | System (W) | NPU (W) | System (J/request) | NPU (J/request) |
|---|---:|---:|---:|---:|---:|
| 512 rows | 100.76 | 33.28 | 0.55 | 3.36 | 0.055 |
| 128 rows | 61.03 | 33.65 | 0.65 | 2.06 | 0.040 |

### Short text with three questions (123 tokens)

| NPU mode | Median (ms) | System (W) | NPU (W) | System (J/request) | NPU (J/request) |
|---|---:|---:|---:|---:|---:|
| Default | 65.14 | 38.80 | 0.88 | 2.56 | 0.058 |
| Powersaver | 97.36 | 37.18 | 0.62 | 3.64 | 0.061 |
| Balanced | 77.95 | 38.70 | 0.77 | 3.00 | 0.060 |
| Performance | 77.01 | 36.46 | 0.60 | 2.83 | 0.046 |
| Turbo | 59.82 | 35.92 | 0.66 | 2.17 | 0.040 |

### Image with four questions (431 tokens)

| NPU mode | Median (ms) | System (W) | NPU (W) | System (J/request) | NPU (J/request) |
|---|---:|---:|---:|---:|---:|
| Default | 247.75 | 41.08 | 0.65 | 9.93 | 0.156 |
| Powersaver | 316.86 | 40.01 | 0.57 | 12.69 | 0.182 |
| Balanced | 249.60 | 38.03 | 0.49 | 9.50 | 0.122 |
| Performance | 249.08 | 36.27 | 0.47 | 9.07 | 0.118 |
| Turbo | 218.60 | 35.65 | 0.48 | 7.86 | 0.105 |

Turbo had the lowest system energy per request across the two passes, using 15.5% less than Default for text and 20.9% less for images. System power varied over time. In Default, an image request used 11.52 J on the first pass and 8.35 J on the second. The differences also reflect changes in system load and power over the run.

### Measurement and reproduction

We used a Ryzen AI 7 PRO 350 on Windows 11 with AC power, driver 32.0.20102.4480 and eight CPU threads. The five-mode test used the v0.2.0 prebuilt runtime with 128 rows for short text and 512 for the image. Each image request resized the input to 640×512 and processed all 1,280 patches again.

One request is one `decide()` call for all questions in a [synthetic example](../examples/benchmark_fastflow.py). With the model loaded, we measured six seconds at idle per mode. We ran 48 warmups followed by 256 text requests and 12 warmups followed by 64 image requests. The second pass reversed both the modes and the order of the inputs. Answers and probabilities matched the release benchmark.

For each [measurement window](fastflow-energy.json), we multiplied the average power reported by Windows Energy Meter by elapsed seconds. We summed both runs and divided by the total request count. Watts are time-weighted averages and latencies are pooled medians. System energy includes the NPU and other applications. We kept idle power (6.2–11.6 W) in the totals. The [SDK measurements](how-it-works.md#energy-per-screen) used different images and questions.

The [measurement script](../tools/measure_fastflow_energy.py) keeps the current NPU mode. Run from the repository root. For the second pass, add `--reverse` and choose a new output file. For the kernel comparison, use `--short-only` on both builds. If the counters stop updating during Modern Standby, wake the PC and repeat the test.

```powershell
$env:FLM_PREFILL_THREADS = "8"
python -m tools.measure_fastflow_energy --model $prompt --fastflow $ff --output energy.json
```

## Reuse one session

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

`decide(state, questions, image=None)` accepts the same inputs as `D1.decide`. `decide_text_batch` returns one answer dictionary per state in input order. By default, each set of up to 12 questions retains its own attention mask. A set is padded to 256 rows and groups of sets share up to 4096 rows. For batches, the matrix kernels round the total up to a multiple of 512. For a 685-token and a 1073-token set, one submission needs 2048 rows instead of 2560 across two submissions. `packed_tokens` records the original lengths and `language_s` records one duration per submission.

The NPU runs dense projections, the gated FFN and attention. The CPU prepares patches and handles operations including normalization, convolutions and scoring. The [bridge](../native/fastflow.cpp) returns only the logits for each set’s candidate tokens. The original prompt code applies calibration and thresholds.

## Image reuse, size and question grouping

Within one `FastFlowD1` session the most recent image features are reused by default. The key is the output size and a SHA-256 digest of the resized RGB pixels. Editing the file in place works. Only the vision pass is skipped. The language model processes the current state and questions every time. Use `cache_image=False` in the constructor to disable reuse. Separate CLI invocations start fresh sessions.

```powershell
python -m d1npu2 screen-check --model $prompt --fastflow $ff --image screenshot.png --image-size 480x256 --pack-questions
```

```python
with FastFlowD1(root / "prompt", root, pack_questions=True) as model:
    first = model.decide("Inspect this screen.", questions, "screenshot.png", image_size=(800, 448))
    again = model.decide("Check for errors.", questions, "screenshot.png", image_size=(800, 448))
    print(model.last_timing["vision_cached"], model.last_timing["question_counts"])
```

For these options, rebuild an older bridge with `python tools/build_fastflow.py $ff`. The weights are unchanged.

- `--image-size WIDTHxHEIGHT` sets an exact resize, without cropping or preserving aspect ratio. Both dimensions must be positive multiples of 32 with 65,536 to 1,638,400 pixels in total. The default is 640×384. Each 32×32 block uses one of the 4,096 tokens available per set.
- `--pack-questions` lets the [planner](../d1npu2/packing.py) choose boundaries between consecutive questions, up to 16 per set. It keeps the original wording and order. If the usual 12-question split fits and uses the same number of 512-row rounds, the original split wins. Questions sharing a set influence the state representation, so changing boundaries can change answers.

### Choosing a size

On the Ryzen AI 7 PRO 350, each of 48 screenshots was processed at all three sizes with 24 questions and no image reuse. Times are median warmed Python calls including resizing. Of 1,152 decisions, 1,068 had labels. Group sizes below are specific to these prompts.

| Input | Questions per set | Median | Correct |
|---|---|---:|---:|
| 480×256, adaptive | 10 + 14 | 397 ms | 931 / 1,068 |
| 640×384, default | 12 + 12 | 519 ms | 938 / 1,068 |
| 800×448, adaptive | 14 + 10 | 568 ms | 962 / 1,068 |

The small input was faster on all 48 screens. Compared with the default, 37 labeled decisions improved and 44 regressed. At 800×448, 34 improved and 10 regressed. Validate the choice on your own screens.

On the first 24 screens at **fixed 640×384**, adaptive grouping reduced 16-question latency from 416 to 336 ms. Five of 384 decisions changed. For follow-up questions on the same screens, image reuse reduced three-question latency from 220 to 136 ms and 24-question latency from 505 to 430 ms. All 648 answers and probabilities matched fresh image processing.

## SDK comparison at 640×384

Ryzen AI 7 PRO 350, Windows, warmed sessions. These medians cover the complete Python call, including image resizing and answer formatting. Model loading and file I/O are excluded. Each backend ran alone. The baseline used Ryzen AI 1.9.0 with `--tiled-attention --packed-projections`. Each screenshot workload used the same 24 images at 640×384. The text rows use 10 timed repetitions per length with three questions.

| Input | SDK INT4 | FastFlowLM BFP16 |
|---|---:|---:|
| Screenshot, 24 questions | 1,926 ms | 526 ms |
| Screenshot, 3 questions | 474 ms | 232 ms |
| Text, 123 tokens | 130 ms | 125 ms |
| Text, 676 tokens | 721 ms | 208 ms |
| Text, 1,244 tokens | 1,402 ms | 331 ms |

With the two backends alternating, the 24-question medians were 1,988 and 517 ms. The SDK took 1,478 ms in an [earlier run](how-it-works.md), so the relative gain varies. The two independent 12-question sets and the combined submission produced identical FastFlowLM answers and probabilities on all 24 screenshots.

Across backends, 543 of 576 decisions agreed for 24 questions, and 69 of 72 for three. Of 538 labeled decisions in the 24-question set, the SDK got 456 right and FastFlowLM got 465 right. Seventeen improved and eight regressed. This sample cannot establish a general accuracy advantage.

Eight independent 125-token requests took 382 ms per batch (48 ms per request for throughput). One request took 128 ms alone. All answers matched individual inference, including after shuffling the requests.
