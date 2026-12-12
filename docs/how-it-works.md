# How d1-2B runs on the Ryzen AI NPU

[Usage](../README.md) · [日本語](ja/how-it-works.md)

For the three-question screen preset, start with the standard operators on Ryzen AI 1.9.0. For longer text or more questions, try `--tiled-attention`. On the same 12 screenshots, tiling reduced median time for 24 questions from 2.204 s to 2.060 s. For three questions the two medians were only 3 ms apart, at 0.496 s and 0.499 s.

## What runs where

[`D1.decide`](../d1npu2/engine.py) encodes the image once, then passes its features to the language model with up to 12 questions at a time. A request with one screenshot and 24 questions takes one vision pass and two language passes.

| Stage | CPU | NPU |
|---|---|---|
| Image | Resize to 640×384, normalize and extract patches | Run the vision encoder and projector as one graph |
| Language | Pack inputs, look up embeddings, run attention and convolutions, among other operations | Run 143 main projections per pass with 4-bit weights |
| Decisions | Convert each question's logits to probabilities and apply the checkpoint's calibration | — |

The runtime reuses image features within one request and computes them again on the next request. The disk cache holds the compiled vision graph. [Separate caches for each SDK](../d1npu2/sessions.py) let 1.8.0 and 1.9.0 share the same downloaded model files.

## How tiled attention works

### Six layers skip masked blocks between questions

The *state* contains the input text and any image. With two questions in a pack, each row of the table shows which keys a query can read in the six `PackedAttention` layers.

| Query source | State | Question A | Question B |
|---|:---:|:---:|:---:|
| State | Yes | Yes | Yes |
| Question A | Yes | Yes | No |
| Question B | Yes | No | Yes |

The score from a token in A to a token in B is always masked. For each tile of up to 128 query rows, the kernel finds spans of keys that every row in the tile masks out. To preserve FP32 summation order, it skips whole groups of 128 columns in the middle and multiples of 16 at the right edge. It applies the original mask to the remaining columns. The 16 query heads form four groups. The four heads in each group share keys and values, avoiding four copies of each tensor.

The state rows can read both questions. Changing the questions can therefore change the state's hidden values. Reusing a language prefix computed for a different pack would break this dependency.

### Five layers reuse the preceding keys and values

For each tile, `WindowAttention` passes up to 256 previous tokens' keys and values to ONNX Runtime's local attention kernel. The attention window stays the same across tile boundaries. If just one row would remain at the end, the kernel includes it in the preceding tile to preserve the order of operations.

The [graph rewrite](../d1npu2/attention.py) checks the SHA256 of the language ONNX file before replacing these 11 operators in memory. The [C++ kernels](../native/packed_attention.cpp) accept one unpadded sequence. The packed kernel rejects invalid question groups. The model files stay unchanged.

## Measured time per request

We timed `D1.decide` with images already in memory on a Ryzen AI 7 PRO 350 with 32 GB of RAM, Windows 11 and driver 32.0.20102.4480. We used four language threads, turned off profiling and excluded two warm-up requests. Both configurations processed the same screen in turn, alternating which went first.

| Change | Median for 24 questions | Median for 3 questions |
|---|---:|---:|
| Standard operators, 1.8.0 to 1.9.0 | 2.270 s → 2.004 s (−11.7%) | 0.530 s → 0.474 s (−10.5%) |
| Enable tiling on 1.9.0 | 2.204 s → 2.060 s (−6.6%) | 0.496 s → 0.499 s (+0.6%) |
| 1.8.0 standard to 1.9.0 tiled | 2.536 s → 2.142 s (−15.6%) | 0.566 s → 0.500 s (−11.6%) |

Each row uses a different set of 12 screenshots. Each arrow compares two configurations on identical inputs. Percentages use unrounded medians. The 24 questions formed two packs of 685 and 1,073 tokens. The three questions formed one pack of 374 tokens. In the last row, both workloads ran faster on all 12 screens. The [README](../README.md#sdk-comparison) also compares the two SDKs with tiling enabled on both.

For a longer text input, we repeated one word and added 24 questions in packs of 2,119 and 2,507 tokens, without an image. Median time fell from 7.630 s on 1.8.0 standard to 5.956 s on 1.9.0 tiled. This check used just two timed runs of the same synthetic input per configuration after warm-up. Performance on real documents may differ.

## Effect on decisions

- **Switching attention within one SDK.** On 1.9.0, all 46 paired language passes returned bit-identical logits, including warm-ups and long text. All 444 answers and their probabilities matched. In a separate test, the two modes also matched at each step of a 56 → 4,096 → 56 token sequence.
- **Switching SDKs.** Across 48 screenshots with 24 questions each, 1,143 decisions agreed and nine changed. We used saved 1.8.0 results for 12 of the screens. Of 1,054 labeled decisions, 899 were correct on 1.8.0 and 902 on 1.9.0. Four errors became correct and one correct answer became an error. This difference is too small to establish an accuracy gain. Recheck close choices and decisions near a threshold when migrating.

## Settings we ruled out

- **128-row local tiles on both SDKs.** On ONNX Runtime 1.30 the results differed bitwise from the standard operator at lengths including 257, 513 and 4,096. To match FP32 rounding, the local layers use a target tile size of 128 rows on 1.27 and 256 on 1.30. Both use the same 256-token window.
- **Tiling every request.** The three-question medians were nearly identical on 1.9.0. In a separate test on 36 screens with 1.8.0, tiling cut the 24-question median from 2.492 s to 2.337 s but raised the three-question median from 0.540 s to 0.578 s. A single question also leaves no cross-question blocks to skip. The runtime keeps the standard operators as the default and lets callers opt in.

## Where time still goes

For 24 questions on each of 12 screenshots, the tiled 1.9.0 run spent 23.58 s of 25.09 s in language inference (94.0%) and 1.20 s in vision inference (4.8%).

In a separate profile of the same configuration, we ran two screens twice and excluded the first request. The six remaining language passes took 5.60 s. ONNX Runtime attributed 2.78 s to projections (`MatMulNBitsBf`), 0.81 s to type conversions (`CastAvx`) and 0.69 s to the two tiled attention operators combined. One question for further testing is whether the projections can run with fewer conversions or fewer bytes converted.

### Check your installation

After installation, run these commands from the repository root using the SDK's Python. Set `D1_2B_MODEL` to your model directory.

```powershell
$env:D1_2B_MODEL = "C:/models/d1-2B-ryzen-ai-npu"
$env:D1_2B_TEST_MAX = "1"
python -m unittest discover -s tests -v
python examples/smoke.py --model $env:D1_2B_MODEL --cache-dir "$env:LOCALAPPDATA/d1npu2" --tiled-attention --output smoke/tiled.json
```

The [unit tests](../tests/test_attention.py) compare the kernels with standard operators, including at 4,096 tokens. The [smoke test](../examples/smoke.py) runs two requests on a generated image and one text request. Check `smoke/tiled.json` for 429 NPU projections and two NPU vision passes. For timing comparisons, disable profiling, keep the model loaded and reuse the same inputs.
