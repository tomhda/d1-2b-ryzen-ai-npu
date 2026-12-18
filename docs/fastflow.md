# d1-2B with FastFlowLM on Windows

[Usage](../README.md) · [日本語](ja/fastflow.md)

The experimental `--fastflow` backend runs d1-2B on XDNA 2 via [FastFlowLM’s d1 engine](https://github.com/ROCm/FastFlowLM/blob/f7680d64e5552c005ae5a3308706303f95a4425e/docs/docs/models/d1.md). It uses [separate BFP16 weights](https://huggingface.co/FastFlowLM/D1-2B-NPU2). Check decisions against your own labels before switching. The default Ryzen AI SDK path still uses the original INT4 package.

## Setup

Run from the repository root on Windows x64 with Python 3.12, an XRT-capable AMD NPU driver, MSVC x64 Build Tools and a Windows SDK. Choose an ASCII path. The model download is 2.43 GB. If you already have the INT4 package, point `$prompt` at its directory and skip the first `hf download`. The prompt directory contains Python code that runs locally.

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

The [build script](../tools/build_fastflow.py) checks the weight and configuration hashes, downloads pinned FastFlowLM and XRT components, checks [their hashes](../tools/fastflow.sha256) and builds a local bridge. It leaves installed FLM and the NPU driver in place. The DLLs and kernels must stay together. Close running sessions before rebuilding. SDK flags such as `--packed-projections` and `--profile-dir` are incompatible with this backend.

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

`decide(state, questions, image=None)` accepts the same inputs as `D1.decide`. `decide_text_batch` returns one answer dictionary per state in input order. Each set of up to 12 questions retains its own attention mask. A set is padded to 256 rows and groups of sets share up to 4096 rows. The matrix kernels round the total up to a multiple of 512. For a 685-token and a 1073-token set, one submission needs 2048 rows instead of 2560 across two submissions. `packed_tokens` records the original lengths and `language_s` records one duration per submission.

The NPU runs dense projections, the gated FFN and attention. The CPU prepares patches and handles operations including normalization, convolutions and scoring. The [bridge](../native/fastflow.cpp) returns only the logits for each set’s candidate tokens. The original prompt code applies calibration and thresholds.

## Measurements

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
