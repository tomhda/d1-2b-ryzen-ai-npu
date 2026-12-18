# How d1-2B runs on the Ryzen AI NPU

[Usage](../README.md) · [日本語](ja/how-it-works.md)

On Ryzen AI 1.9.0, try `--tiled-attention --packed-projections` for multi-question requests. With 24 questions per screenshot, packing cut median latency from 1.682 s to 1.478 s compared with tiling plus fused SwiGLU. All 816 answers and their probabilities matched in this test.

The [FastFlowLM backend](fastflow.md) also runs attention on the NPU. It can submit two independent question sets together and uses a separate set of weights. The measurements below refer to the SDK backend.

## What runs where

[`D1.decide`](../d1npu2/engine.py) encodes the image once, then passes its features to the language model with up to 12 questions at a time. A request with one screenshot and 24 questions takes one vision pass and two language passes.

| Stage | CPU | NPU |
|---|---|---|
| Image | Resize to 640×384, normalize and extract patches | Run the vision encoder and projector as one graph |
| Language | Pack inputs, look up embeddings, run attention and convolutions, among other operations | Run 143 main projections with 4-bit weights in 143 calls by default or 97 with packing |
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

## Fused SwiGLU

Each feed-forward layer receives two BF16 tensors from the NPU. The CPU computes `SiLU(gate) × up` and returns a BF16 tensor to the next NPU projection. The original graph expands both inputs to FP32 and converts the product back to BF16.

With `--fused-swiglu`, the [graph rewrite](../d1npu2/swiglu.py) evaluates the installed ONNX Runtime CPU activation once for all 65,536 BF16 bit patterns. All 24 layers share the resulting 256 KiB FP32 table. The [AVX-512 kernel](../native/swiglu.h) looks up 16 gates at a time, multiplies by the other input in FP32 and rounds once to BF16, with ties to even. ONNX Runtime can reuse the second input buffer after its last read.

This removes 72 separate `CastAvx` operations per language pass (240 → 168). The CPU still reads both BF16 inputs and writes the BF16 result. The NPU kernels and stored weights stay unchanged.

## Packed projections

Ryzen AI 1.9.0 can compute several projections with the same input in one wider matrix multiplication. The [graph rewrite](../d1npu2/projections.py) checks the order, offsets and sizes of adjacent INT4 weights in the released file. It changes their descriptors in memory without copying or requantizing the weights.

- **24 feed-forward layers.** One NPU call computes gate and up. The [CPU kernel](../native/packed.h) reads the two halves directly and uses the same activation table and rounding as fused SwiGLU. Each half has 7,680 active channels in an 8,192-column layout. The kernel zeros the last 512 columns of the product so the down projection can use its native width.
- **11 attention layers.** One NPU call computes keys, queries and values in the file's K, Q, V order. The CPU separates the three tensors while expanding BF16 to FP32.

This saves 24 + 22 projection calls per language pass. Separate `CastAvx` calls fall from 168 to 135. These are ONNX Runtime operator counts. They do not measure physical memory traffic.

## Measured time per request

We timed `D1.decide` with images already in memory on a Ryzen AI 7 PRO 350 with 32 GB of RAM, Windows 11 and driver 32.0.20102.4480. The fusion comparison used AC power and the Default NPU mode. We used four language threads, turned off profiling and excluded two warm-up requests. Both configurations processed the same screen in turn, alternating which went first.

| Change | Median for 24 questions | Median for 3 questions |
|---|---:|---:|
| Standard operators, 1.8.0 to 1.9.0 | 2.270 s → 2.004 s (−11.7%) | 0.530 s → 0.474 s (−10.5%) |
| Enable tiling on 1.9.0 | 2.204 s → 2.060 s (−6.6%) | 0.496 s → 0.499 s (+0.6%) |
| 1.8.0 standard to 1.9.0 tiled | 2.536 s → 2.142 s (−15.6%) | 0.566 s → 0.500 s (−11.6%) |
| Add fused SwiGLU to tiled 1.9.0 | 2.280 s → 1.951 s (−14.4%) | 0.577 s → 0.507 s (−12.2%) |
| Pack projections on tiled 1.9.0 with fused SwiGLU | 1.682 s → 1.478 s (−12.2%) | 0.479 s → 0.457 s (−4.7%) |

The final row pools two sets of 12 screenshots. Each earlier comparison used 12. Each arrow compares two configurations on identical inputs. Percentages use unrounded medians. The 24 questions formed two packs of 685 and 1,073 tokens. The three questions formed one pack of 374 tokens. Packing reduced latency on 23 of 24 screens for 24 questions and 22 of 24 for three. The two sets showed reductions of 12.5% and 9.9% for 24 questions. Compare values within a row because the baseline varies across runs. The [README](../README.md#sdk-comparison) also compares the two SDKs with tiling enabled on both.

For a longer text input, we repeated one word and added 24 questions in packs of 2,119 and 2,507 tokens, without an image. Median time fell from 7.630 s on 1.8.0 standard to 5.956 s on 1.9.0 tiled. This check used just two timed runs of the same synthetic input per configuration after warm-up. Performance on real documents may differ.

## Effect on decisions

- **Packing projections.** All 86 language passes produced bit-identical logits across 55 requests, including warm-ups and synthetic long text. All 816 answers and probabilities matched. A separate 56 → 4,096 → 56 token test also matched the unpacked results at all three lengths.

- **Adding SwiGLU fusion to tiled attention.** On 1.9.0, all 46 language passes had bit-identical logits, including warm-ups and long text. All 444 answers and probabilities matched. For the same synthetic text input described above, the median fell from 6.045 s to 5.518 s across two timed runs per configuration. A separate 1.8.0 check on four screens reduced the 24-question median from 2.449 s to 2.171 s and the three-question median from 0.630 s to 0.562 s. All 16 language passes on 1.8.0 also matched bit for bit.
- **Switching attention within one SDK.** On 1.9.0, all 46 paired language passes returned bit-identical logits, including warm-ups and long text. All 444 answers and their probabilities matched. In a separate test, the two modes also matched at each step of a 56 → 4,096 → 56 token sequence.
- **Switching SDKs.** Across 48 screenshots with 24 questions each, 1,143 decisions agreed and nine changed. We used saved 1.8.0 results for 12 of the screens. Of 1,054 labeled decisions, 899 were correct on 1.8.0 and 902 on 1.9.0. Four errors became correct and one correct answer became an error. This difference is too small to establish an accuracy gain. Recheck close choices and decisions near a threshold when migrating.

## Settings we ruled out

- **Running SwiGLU on the NPU.** A separate Ryzen AI 1.9.0 experiment kept the intermediate gate, up, SiLU and multiply results on the NPU with `FusionEnter` and `FusionExit`. Across 12 screens, the 24-question median dropped from 2.178 s to 1.963 s (9.9%). Three of 288 decisions changed. On the 268 labeled questions, one error became correct and two correct answers became errors. The shipped option keeps the CPU rounding path.

- **128-row local tiles on both SDKs.** On ONNX Runtime 1.30 the results differed bitwise from the standard operator at lengths including 257, 513 and 4,096. To match FP32 rounding, the local layers use a target tile size of 128 rows on 1.27 and 256 on 1.30. Both use the same 256-token window.
- **Tiling every request.** The three-question medians were nearly identical on 1.9.0. In a separate test on 36 screens with 1.8.0, tiling cut the 24-question median from 2.492 s to 2.337 s but raised the three-question median from 0.540 s to 0.578 s. A single question also leaves no cross-question blocks to skip. The runtime keeps the standard operators as the default and lets callers opt in.

## Where time still goes

For 24 questions on each of 12 screenshots, the tiled 1.9.0 run spent 23.58 s of 25.09 s in language inference (94.0%) and 1.20 s in vision inference (4.8%).

In a separate profile of the same configuration, we ran two screens twice and excluded the first request. The six remaining language passes took 5.60 s. ONNX Runtime attributed 2.78 s to projections (`MatMulNBitsBf`), 0.81 s to type conversions (`CastAvx`) and 0.69 s to the two tiled attention operators combined. These figures describe tiled attention with SwiGLU fusion disabled.

## Energy per screen

On AC power with Ryzen AI 1.9.0, tiled attention and fused SwiGLU, we ran the three-question preset on 12 screenshots (374 tokens each). Each mode covered 24 requests in each of two rounds, with the order reversed for the second round. The model stayed loaded. We used a six-second idle sample and six warm-ups before each timed block. All 240 measured answer sets matched the reference for their screen.

| NPU mode | Median ms/screen | System W | System J/screen | NPU J/screen |
|---|---:|---:|---:|---:|
| Default | 498 | 40.89 | 20.40 | 0.606 |
| Powersaver | 689 | 38.36 | 26.62 | 0.678 |
| Balanced | 539 | 40.21 | 21.65 | 0.560 |
| Performance | 486 | 40.49 | 20.07 | 0.572 |
| Turbo | 433 | 40.27 | 17.58 | 0.778 |

Windows Energy Meter reported **more NPU energy** and **less system energy** per screen in Turbo than in Default. For each counter, we summed average watts × elapsed seconds over both blocks and divided by 48 screens. System power is time-weighted. The counters overlap. Background activity varied, with idle system readings from 18.0 to 38.4 W. These figures include that background load and describe this AC session only. They do not predict battery life.

To measure the current mode on your own images, run the following from the repository root after installation. [The script](../tools/measure_energy.py) reads the mode before and after each run and leaves the setting unchanged. It needs Windows Energy Meter and AMD's `xrt-smi`. Use a fixed state and the same image order across modes. The example uses two images and twelve repeats.

```powershell
python tools/measure_energy.py --model C:/models/d1-2B-ryzen-ai-npu --images first.png second.png --repeats 12 --tiled-attention --fused-swiglu
```

## Check your installation

After installation, run these commands from the repository root using the SDK's Python. Set `D1_2B_MODEL` to your model directory.

```powershell
$env:D1_2B_MODEL = "C:/models/d1-2B-ryzen-ai-npu"
$env:D1_2B_TEST_MAX = "1"
python -m unittest discover -s tests -v
python examples/smoke.py --model $env:D1_2B_MODEL --cache-dir "$env:LOCALAPPDATA/d1npu2" --tiled-attention --fused-swiglu --output smoke/tiled.json
```

To check packing on 1.9.0, replace `--fused-swiglu` with `--packed-projections` in the smoke command. Expect 291 NPU projection calls, 72 `PackedSwiGLU` calls and 33 `UnpackKQV` calls across the three passes. The [packing tests](../tests/test_projections.py) also check column order, rounding, zero padding and the external weight ranges.

The [attention tests](../tests/test_attention.py) include a 4,096-token reference. The [SwiGLU tests](../tests/test_swiglu.py) check rounding, input shapes, NPU projection nodes and external weights. The [smoke test](../examples/smoke.py) runs two requests on a generated image and one text request. Check `smoke/tiled.json` for 429 NPU projections plus 72 CPU SwiGLU calls and two NPU vision passes. For timing comparisons, disable profiling, keep the model loaded and reuse the same inputs.
