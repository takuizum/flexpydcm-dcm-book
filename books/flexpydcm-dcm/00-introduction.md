---
title: "はじめに"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1jBSFjDTUb7gkQCjHyO1RTpjDcSYF5_g1)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

## この本のねらい

テストの結果を「何点だったか」ではなく「何ができて何ができていないか」で返したい、という場面は多くあります。読解のテストなら「書かれている情報を探すことはできているが、書き手の意図を推論することはまだ」、分数の引き算なら「通分はできるが、帯分数の繰り下がりでつまずいている」といった返し方です。

**診断分類モデル**（diagnostic classification model; DCM）は、この「できる・できない」を確率モデルとして扱う道具です。受検者ごとに、いくつかの**アトリビュート**（attribute; テストで測りたい知識や技能の単位）のそれぞれを習得しているかどうかを推定します。**認知診断モデル**（cognitive diagnostic model; CDM）とも呼ばれ、日本語の論文でも両方の名前が使われています（山口, 2024; 佐宗ら, 2024）。

この本では、Python のパッケージ [flexpydcm](https://pypi.org/project/flexpydcm/) を使いながら、DCM について学んでいきます。

flexpydcm のチュートリアル [flexpydcm-tutorials](https://github.com/takuizum/flexpydcm-tutorials) はライブラリの使い方をより理解するために役に立ちます。

本書は DCM の理論的な面にもフォーカスを当てていきます。章の終わりで、関係するチュートリアルを案内します。

## 著者について

私は、民間企業で教育アセスメントに関するデータ分析・開発を行っているサイコメトリシャン・データサイエンティストです。業務外の個人的な活動として主に Python で使える心理計量系のライブラリ開発を行っています。本書で焦点を当てている flexpydcm もそのひとつです。

私自身の専門は DCM ではなく、IRT やその応用（垂直尺度化）なのですが、近年の DCM や形成的評価への関心の高まりから、DCM についても積極的に学んでいます。

## 想定する読者

- 項目反応理論（IRT）の基礎を知っている人。2 パラメタ・ロジスティックモデル、周辺最尤推定法、EM アルゴリズムの考え方をなんとなーく理解できていれば OK です。
- DCM は初めての人。
- Python と NumPy・pandas を読める人。JAX は知らなくてかまいません。

## 構成

| 部 | 章 | 内容 |
|---|---|---|
| 第I部 考え方 | 1〜3 | IRT との違い、アトリビュートと Q 行列、DCM の一般形 |
| 第II部 項目モデル | 4〜6 | DINA・DINO、G-DINA とリンク関数、下位モデル |
| 第III部 推定 | 7〜9 | EM を自分で書く、標準誤差、変分ベイズ |
| 第IV部 受検者の診断 | 10 | アトリビュート習得パタンの推定と分類精度 |
| 第V部 モデルの評価と Q 行列 | 11〜14 | モデルの比較、適合度、Q 行列の検証と推定、LLM で Q 行列をつくる |
| 第VI部 アトリビュートの分布 | 15 | 構造モデル |
| 第VII部 実データ分析と発展 | 16〜17 | PISA 読解の実データ分析事例、その先へ |
| 付録 | A〜C | 用語集、データと利用条件、記号表と文献 |

前から順に読むことを想定していますが、[第 4 章](./04-dina-dino)以降はどこから読んでも動くように、各章のノートブックは単独で実行できます。

## 動かし方

各章には Colab のノートブックがあります。章の冒頭の枠にある共有リンクから開き、上から順に実行してください。CPU のランタイムで十分です。

最初のセルで flexpydcm と、R のデータファイルを読むための [rdata](https://pypi.org/project/rdata/) を入れます。

```python
%pip install -q flexpydcm rdata
```

flexpydcm は計算に [JAX](https://docs.jax.dev/) を使います。JAX は既定では 32 ビットの浮動小数点数で計算しますが、DCM の尤度は小さな確率の積なので、32 ビットでは精度が足りません。そのため flexpydcm は 64 ビットの計算を有効にしてから使う決まりになっていて、有効にしていないとエラーで止まります。各章のはじめに次の 2 行を必ず置きます。

```python
import jax
jax.config.update("jax_enable_x64", True)
```

:::message
`jax_enable_x64` は flexpydcm を import する**前**に設定してください。ノートブックの途中で設定し直すと、それまでに作った配列は 32 ビットのまま残ります。
:::

あとはいつもの import です。

```python
import numpy as np
import pandas as pd
import flexpydcm as fx

pd.set_option("display.precision", 3)
pd.set_option("display.width", 100)
print(fx.__version__)
```

```text:出力
0.1.1
```

この本のコードと出力は、flexpydcm 0.1.1、Python 3.12 で実行したものです。flexpydcm は Python 3.12 以上を必要とします（Colab の既定の Python で動きます）。

## 本書で使用するデータ: PISA 2000 の読解

OECD の生徒の学習到達度調査（PISA）2000 年調査の読解テストのうち、ドイツの生徒 1095 人が解いた 20 項目を、本書の通しのデータにします。正誤（1 = 正答、0 = 誤答）のデータで、欠測はありません。

このデータは R の CDM パッケージ（Robitzsch et al.）に `data.pisa00R.ct` として収められています。Q 行列（どの項目がどのアトリビュートを要求するかを表す表。[第 2 章](./02-attributes-and-q-matrix)で詳しく扱います）は Chen & Chen (2016) が作った 5 つのアトリビュートのもので、同じパッケージの `data.pisa00R.cc` に入っています。

| 記号 | アトリビュート（Chen & Chen, 2016） | 意味 |
|---|---|---|
| A1 | Identifying Explicit Information | 本文に書かれている情報を見つける |
| A2 | Generalising Main Idea | 主旨をつかむ |
| A3 | Interpretation and Explanation | 解釈し説明する |
| A4 | Getting Inference | 推論する |
| A5 | Evaluation and Comment | 評価し意見を述べる |

本書ではデータをリポジトリに入れず、実行のたびに CRAN の GitHub ミラーからダウンロードします。読み込む関数は各章のはじめに毎回置きます（ノートブックを単独で動かせるようにするためです）。

```python
import io
import urllib.request

import rdata


def load_pisa_reading():
    """PISA 2000 読解（ドイツ）: 1095 人 × 20 項目の正誤と Q 行列（Chen & Chen, 2016）。"""
    base = "https://raw.githubusercontent.com/cran/CDM/master/data/"

    def get(name):
        with urllib.request.urlopen(base + name + ".rda") as f:
            return rdata.read_rda(io.BytesIO(f.read()))[name]

    q = get("data.pisa00R.cc")["q.matrix"].astype(int)
    q.columns = [str(c) for c in q.columns]
    y = get("data.pisa00R.ct")["data"][list(q.index)].astype(int).reset_index(drop=True)
    y.columns = list(q.index)
    return y, q


y, q = load_pisa_reading()
print(y.shape, q.shape)
y.iloc[:5, :8]
```

```text:出力
(1095, 20) (20, 5)
   R040Q02  R040Q03A  R040Q03B  R040Q04  R040Q06  R077Q02  R077Q04  R077Q06
0        1         1         1        0        0        1        1        1
1        1         1         1        1        0        1        1        0
2        0         1         1        1        1        1        1        1
3        1         1         1        1        1        1        1        1
4        1         1         1        1        1        1        0        0
```

項目名の `R040Q02` は「読解（R）の課題文 040 の問 02」という PISA の項目番号です。正答率を見ておきます。

```python
y.mean().round(2).sort_values()
```

```text:出力
R040Q03B    0.32
R216Q04     0.35
R216Q03T    0.38
R077Q06     0.43
R236Q01     0.45
R040Q03A    0.52
R216Q02     0.52
R077Q04     0.54
R088Q07     0.55
R040Q06     0.56
R088Q01     0.61
R040Q02     0.61
R216Q06     0.64
R110Q05     0.66
R110Q06     0.71
R216Q01     0.71
R077Q02     0.73
R040Q04     0.74
R110Q04     0.79
R110Q01     0.80
dtype: float64
```

データの出典と利用条件は[付録 B](./91-data) にまとめました。

## 用語と記号

日本語の用語は、日本語の論文で実際に使われているものに合わせました。主に参照したのは、『統計数理』72 巻 1 号（2024）の山口 (2024) と佐宗ら (2024) です。

- attribute は「アトリビュート」、attribute pattern は「アトリビュート習得パタン」と書きます。どちらの論文もこの表記です（「パターン」ではなく「パタン」、「パラメータ」ではなく「パラメタ」）。flexpydcm-tutorials では「属性」と書いているので、読み替えてください。
- 定まった訳語が見当たらない言葉は、無理に訳さず英語のまま使います。たとえば conjunctive・disjunctive は「conjunctive（非補償的）」のように英語を主にしました。
- 訳語の一覧は[付録 A](./90-glossary) にあります。

主な記号は次のとおりです。

| 記号 | 意味 |
|---|---|
| $N$, $J$, $K$ | 受検者数、項目数、アトリビュート数 |
| $i$, $j$, $k$ | 受検者、項目、アトリビュートの添え字 |
| $X_{ij}$ | 受検者 $i$ の項目 $j$ への反応（0 または 1） |
| $\boldsymbol{\alpha}=(\alpha_1,\dots,\alpha_K)$ | アトリビュート習得パタン（$\alpha_k=1$ が習得） |
| $c=1,\dots,C$ | 潜在クラス（$C=2^K$） |
| $\boldsymbol{q}_j$ | Q 行列の第 $j$ 行（項目 $j$ が要求するアトリビュート） |
| $P_j(\boldsymbol{\alpha})$ | パタン $\boldsymbol{\alpha}$ の受検者が項目 $j$ に正答する確率 |
| $\pi_c$ | クラス $c$ の割合（構造パラメタ） |

### 同じモデルのいくつかの書き方

DCM の論文を読むと、同じモデルに対して複数の定義がされていることに気がつくかもしれません。推定の手法ごとに都合のよい書き方が違うためです。記号が変わっても慌てないように、この本で出てくるものを先に挙げておきます。どれも「縮約アトリビュートベクトル」という考え方の上に立っているので、まずそこから説明します。

#### 縮約アトリビュートベクトルと縮約パタン

項目 $j$ の正答確率は、その項目が要求するアトリビュート（Q 行列の $\boldsymbol{q}_j$ で 1 になっているもの）の習得状況だけで決まり、要求しないアトリビュートには左右されないと考えます。要求するアトリビュートの数を

$$
K_j^*=\sum_{k=1}^{K}q_{jk}
$$

とすると、項目 $j$ から見て区別できるのは、要求するアトリビュートだけを取り出した $2^{K_j^*}$ 通りのパタンです。アトリビュート習得パタンから要求するアトリビュートだけを取り出した長さ $K_j^*$ のベクトルを**縮約アトリビュートベクトル**（reduced attribute vector; de la Torre, 2011）と呼び、$\boldsymbol{\alpha}_{lj}^*$（$l=1,\dots,2^{K_j^*}$）と書きます。その具体的な値（`00`・`10` など）を**縮約アトリビュートパタン**（reduced attribute pattern）、略して**縮約パタン**と呼びます。

たとえば PISA の R040Q02 は、5 つのアトリビュートのうち A1 と A3 を要求します（$K_j^*=2$）。$2^5=32$ 個のアトリビュート習得パタンは、A1 と A3 だけを見た `00`・`10`・`01`・`11` の 4 つの縮約パタンにまとめられ、それぞれに A2・A4・A5 の違う 8 パタンが入ります。

以下では、$K_j^*=2$ の項目を例に、3 つの書き方を並べます。

#### 1. 切片・主効果・交互作用の $\delta$ とリンク関数（第 5 章・第 6 章）

縮約パタンの正答確率を、リンク関数 $g$ で変換してから、切片・主効果・交互作用の和で表します。

$$
g\bigl\{P(X_j=1\mid\boldsymbol{\alpha}_{lj}^*)\bigr\}=\delta_{j0}+\delta_{j1}\alpha_{l1}+\delta_{j2}\alpha_{l2}+\delta_{j12}\alpha_{l1}\alpha_{l2}
$$

$g$ が恒等関数なら G-DINA、logit なら LCDM です。DINA や DINO などの下位モデルは、この $\delta$ の一部を 0 にしたり等しくしたりして作ります（[第 6 章](./06-reduced-models)）。

#### 2. 縮約パタンごとの正答確率（第 7 章）

縮約パタンごとの正答確率を、そのままパラメタにします。

$$
P(X_j=1\mid\boldsymbol{\alpha}_{lj}^*)=P_{jl},\qquad l=1,\dots,2^{K_j^*}
$$

G-DINA の EM（de la Torre, 2011）はこの書き方で、M ステップは、縮約パタン $l$ にいる受検者の期待度数 $I_{jl}$ と、そのうち正答した期待度数 $R_{jl}$ の比 $\hat P_{jl}=R_{jl}/I_{jl}$ になります。

1 の書き方とは、恒等リンクなら次のように 1 対 1 で対応します。パラメタの数がどちらも $2^{K_j^*}$ 個なので、飽和モデルでは同じものを別の尺度で表現しているだけです。

| 縮約パタン | $P_{jl}$ を $\delta$ で書くと |
|---|---|
| `00` | $\delta_{j0}$ |
| `10` | $\delta_{j0}+\delta_{j1}$ |
| `01` | $\delta_{j0}+\delta_{j2}$ |
| `11` | $\delta_{j0}+\delta_{j1}+\delta_{j2}+\delta_{j12}$ |

#### 3. one-hot ベクトルと $\mathbf{G}_j$（第 9 章）

受検者 $i$ のクラスを、長さ $C=2^K$ で、属するクラスの要素だけが 1 のベクトル $\mathbf{z}_i$（one-hot ベクトル）で表します。クラスを項目 $j$ の縮約パタンにまとめる $2^{K_j^*}\times C$ の 0/1 行列を $\mathbf{G}_j$ とすると（クラス $c$ の縮約パタンが $l$ なら $g_{jlc}=1$）、$\mathbf{z}_{ji}=\mathbf{G}_j\mathbf{z}_i$ は受検者 $i$ の縮約パタンを表す one-hot ベクトルになり、

$$
P(X_{ij}=1\mid\mathbf{z}_i)=\prod_{l=1}^{2^{K_j^*}}\theta_{jl}^{\,z_{jil}}
$$

と書けます。$\theta_{jl}$ は 2 の書き方の $P_{jl}$ と同じものです。積の形にしておくと尤度がベルヌーイ分布の混合になり、ベータ分布とディリクレ分布が共役な事前分布になります。飽和 DCM の変分ベイズ（Yamaguchi & Okada, 2020b）はこの書き方です。[第 9 章](./09-variational-bayes)では、論文に合わせて縮約パタンの添え字を $h^*$ と書きます。

## 本書の執筆と生成 AI の利用について

本書の執筆の多くの部分で生成 AI を使用しています。構成の壁打ち、本文やコードのドラフト作成、文章の推敲、公開前の表記チェックまで、執筆工程の多くで生成 AI の助けを借りています。また、本書の大部分は、flexpydcm を開発する過程で生成 AI にクエリを投げて調べたことや、実装中に気がついたことなどから、私自身が DCM について勉強するために作成したメモが土台となっています。

一方で、診断分類モデルの理論的な位置づけ、数式や記号の整合性、参考文献の妥当性、コードの実行結果については、著者が確認・修正を行って責任を持っています。それでも細かな誤りや分かりにくい箇所が残っている可能性はありますので、気づいた点があれば下の「誤りを見つけたら」から知らせていただけると助かります。

## 誤りを見つけたら

本文・数式・コードの誤りに気づいたら、[公開リポジトリの Issue](https://github.com/takuizum/flexpydcm-dcm-book/issues/new/choose) で知らせてください。章を選び、場所と内容を書いていもらえれば、なるべく早く確認と修正を行います。

## 参考文献

- Chen, H., & Chen, J. (2016). Exploring reading comprehension skill relationships through the G-DINA model. *Educational Psychology*, 36(6), 1049–1064.
- de la Torre, J. (2011). The generalized DINA model framework. *Psychometrika*, 76(2), 179–199.
- Yamaguchi, K., & Okada, K. (2020b). Variational Bayes inference algorithm for the saturated diagnostic classification model. *Psychometrika*, 85(4), 973–995. https://doi.org/10.1007/s11336-020-09739-w
- 佐宗駿・岡元紀・宇佐美慧 (2024). 小サンプルサイズ下での認知診断モデルの推定精度の検討——モデルの誤設定の影響と推定法の違いに着目して——. 統計数理, 72(1), 121–146.
- 山口一大 (2024). 近年の診断分類モデルの推定法の展開. 統計数理, 72(1), 93–119.
