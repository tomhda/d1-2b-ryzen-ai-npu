**開発終了・新規利用非推奨**

この実装は開発を終了しました。別プロジェクトの [Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md#d1-2b-decision-model) では、d1-2Bをより高速に実行できます。

あらゆる点で [Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md#d1-2b-decision-model) のほうが優れた選択肢です。

2026-12-27

| Ryzen AI 7 PRO 350 | 入力トークン数 | v0.3.0 | Artlite | v0.3.0 (tok/s) | Artlite (tok/s) | Artliteの速度倍率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 短文、3問 | 123 | 97 ms | **41 ms** | 1,265 | **3,003** | **2.37×** |
| テキスト、3問 | 676 | 177 ms | **113 ms** | 3,824 | **5,986** | **1.57×** |
| テキスト、3問 | 1,244 | 281 ms | **180 ms** | 4,431 | **6,900** | **1.56×** |
| 画像、4問 | 431 | 305 ms | **105 ms** | 1,412 | **4,119** | **2.92×** |
| スクリーンショット、24問 | 1,758 | 644 ms | **472 ms** | 2,731 | **3,722** | **1.36×** |

## ライセンス

この実行プログラムはMIT、モデルと元モデルのコードはLFM Open License v1.0です。年商1,000万米ドル以上の法人の商用利用には同ライセンスの制限があります。全文はモデル付属のLICENSEを確認してください。[英語版](../../README.md)
