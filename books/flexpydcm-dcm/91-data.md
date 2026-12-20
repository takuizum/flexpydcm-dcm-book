---
title: "付録 B データと利用条件"
free: true
---

本書で使ったデータの出典、利用条件、読み込み方をまとめます。データ自体はリポジトリに入れていません。PISA のデータは実行のたびにダウンロードし、分数の引き算と ECPE は flexpydcm に同梱されているものを使います。

## PISA 2000 読解（ドイツ）

| 項目 | 内容 |
|---|---|
| 使った章 | 第 0〜2 章、第 4〜13 章、第 16〜17 章 |
| 規模 | 1095 人 × 20 項目（2 値）、アトリビュート 5 個 |
| 元のデータ | OECD の PISA 2000 のうち、ドイツの生徒の読解の一部 |
| 入手先 | R の CDM パッケージの `data.pisa00R.ct`（反応）と `data.pisa00R.cc`（Q 行列）。CRAN の GitHub ミラー（github.com/cran/CDM）の `data/` から `.rda` ファイルを読む |
| Q 行列 | Chen & Chen (2016) の 5 アトリビュート。26 項目版の Q 行列（Chen & de la Torre, 2014）は `data.pisa00R.ct` に入っている |
| 利用条件 | CDM パッケージは GPL (>= 2) で配布されている。元の調査データは OECD が公開しているもので、利用するときは OECD の PISA データの利用条件も確認する |

読み込みは各章の「準備」にある `load_pisa_reading()` です。`rdata` パッケージで `.rda` を読み、Q 行列の 20 項目の列だけを取り出しています。性別などの背景変数は `data.pisa00R.ct` の `data` に入っています（[第 17 章](./17-beyond)）。部分点のある 3 項目（R077Q03、R088Q03、R088Q04T）は Chen & Chen (2016) の Q 行列に含まれないので、本書では使っていません。

:::message
CRAN の GitHub ミラー（github.com/cran）は、CRAN に公開されたパッケージの写しです。`.rda` ファイルを直接読めるので、R を入れなくてもデータを取ってこられます。
:::

## 分数の引き算（Tatsuoka）

| 項目 | 内容 |
|---|---|
| 使った章 | [第 2 章](./02-attributes-and-q-matrix)、第 14〜15 章 |
| 規模 | 536 人 × 20 項目、アトリビュート 8 個 |
| 元のデータ | Tatsuoka (1984) の分数の引き算のテスト |
| 入手先 | `fx.datasets.load_fraction_subtraction()`（flexpydcm に同梱） |
| Q 行列 | de la Torre & Douglas (2004) の 8 アトリビュート |
| 利用条件 | flexpydcm の同梱データは R の edmdata パッケージ 1.3.0 から取ったもので、MIT ライセンス（flexpydcm の `data/LICENSE-edmdata`） |

## ECPE

| 項目 | 内容 |
|---|---|
| 使った章 | [第 16 章](./16-pisa-walkthrough)の演習 |
| 規模 | 2922 人 × 28 項目、アトリビュート 3 個（形態統語、結束、語彙） |
| 元のデータ | ECPE（Examination for the Certificate of Proficiency in English）の文法セクション（Templin & Hoffman, 2013） |
| 入手先 | `fx.datasets.load_ecpe()`（flexpydcm に同梱） |
| 利用条件 | 分数の引き算と同じく edmdata 由来、MIT ライセンス |

## 生成したデータ

第 3、4、8、9、10、12、13、17 章などでは、`fx.simulate()` で生成したデータを使いました。乱数の種（`seed`）を指定しているので、同じ結果が再現できます。

## 参考文献

- Chen, H., & Chen, J. (2016). Exploring reading comprehension skill relationships through the G-DINA model. *Educational Psychology*, 36(6), 1049–1064.
- Chen, J., & de la Torre, J. (2014). A procedure for diagnostically modeling extant large-scale assessment data: The case of the Programme for International Student Assessment in reading. *Psychology*, 5(18), 1967–1978.
- de la Torre, J., & Douglas, J. A. (2004). Higher-order latent trait models for cognitive diagnosis. *Psychometrika*, 69(3), 333–353. https://doi.org/10.1007/BF02295640
- Tatsuoka, K. K. (1984). *Analysis of errors in fraction addition and subtraction problems* (Final report for NIE-G-81-0002). University of Illinois.
- Templin, J., & Hoffman, L. (2013). Obtaining diagnostic classification model estimates using Mplus. *Educational Measurement: Issues and Practice*, 32(2), 37–50. https://doi.org/10.1111/emip.12010
