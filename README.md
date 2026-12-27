**OBSOLETE — No longer recommended.**

This implementation is no longer competitive. A faster, independently developed alternative is available at [Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md#d1-2b-decision-model).

[Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md#d1-2b-decision-model) is the better choice in every respect.

2026-12-27

| Ryzen AI 7 PRO 350 | Input tokens | v0.3.0 | Artlite | v0.3.0 (tok/s) | Artlite (tok/s) | Artlite speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short text, 3 questions | 123 | 97 ms | **41 ms** | 1,265 | **3,003** | **2.37×** |
| Text, 3 questions | 676 | 177 ms | **113 ms** | 3,824 | **5,986** | **1.57×** |
| Text, 3 questions | 1,244 | 281 ms | **180 ms** | 4,431 | **6,900** | **1.56×** |
| Image, 4 questions | 431 | 305 ms | **105 ms** | 1,412 | **4,119** | **2.92×** |
| Screenshot, 24 questions | 1,758 | 644 ms | **472 ms** | 2,731 | **3,722** | **1.36×** |

## License

The independent wrapper is MIT licensed ([LICENSE](LICENSE), [NOTICE](NOTICE)). Model files and upstream checkpoint code are under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/d1-2B/blob/main/LICENSE), distributed with the model. Its commercial-use limitation applies to legal entities at or above USD 10 million annual revenue; see the complete license. This project is not affiliated with Liquid AI or AMD.
