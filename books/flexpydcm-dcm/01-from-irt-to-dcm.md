---
title: "IRT から DCM へ"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1BQkO24dQ_z5Pep2QY1ZSViofS4O1zKS3)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

この章では、IRT と DCM が「何を推定するモデルなのか」の違いを整理したあと、PISA 2000 の読解データに DCM の一種を当てはめて、推定結果を確認します。細かい理屈は[第 2 章](./02-attributes-and-q-matrix)以降に回し、ここでは分析結果の取り出し方と読み方の雰囲気を体感することを目標にします。

## 準備

```python
%pip install -q flexpydcm flexpyirt rdata
```

```python
import jax
jax.config.update("jax_enable_x64", True)

import io
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rdata
import flexpydcm as fx

pd.set_option("display.precision", 3)
pd.set_option("display.width", 100)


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
```

## IRT モデルと DCM の違い

IRT は、受検者の能力を 1 本の連続な数直線 $\theta$ の上の位置として表します。2 パラメタ・ロジスティックモデルなら、項目 $j$ への正答確率は

$$
P(X_{ij}=1\mid\theta_i)=\frac{1}{1+\exp\{-a_j(\theta_i-b_j)\}}
$$

で、テストの結果は $\theta_i$ の推定値という 1 つの数として返ります。「この生徒は平均より 0.8 標準偏差上」という返し方です。

DCM は、受検者の状態を $K$ 個のアトリビュートそれぞれについての「習得している（1）・していない（0）」の組

$$
\boldsymbol{\alpha}_i=(\alpha_{i1},\alpha_{i2},\dots,\alpha_{iK}),\qquad \alpha_{ik}\in\{0,1\}
$$

で表します。これを**アトリビュート習得パタン**と呼びます。$K=5$ なら、パタンは $2^5=32$ 通りです。結果は「A1 と A3 は習得、A2・A4・A5 は未習得」という形で返ります。

どちらも「観測できない潜在変数から反応が確率的に生まれる」という同じ枠組みのモデル（潜在変数モデル）です。違うのは潜在変数の形です。IRT の潜在変数は **連続** の 1 次元（多次元 IRT なら連続の多次元）、DCM の潜在変数は **離散** の多次元です。どちらも潜在変数を使っていますが、慣例的に呼び方は、IRT では $\theta$ （シータ）、DCM ではアトリビュートとされています。

図にすると次のようになります。IRT では受検者は数直線上の 1 点ですが、DCM では、$K=3$ なら立方体の 8 つの角のどれか 1 つです。

![IRT の連続の θ と、DCM の 2 値のアトリビュート習得パタン](/images/flexpydcm-dcm/01-from-irt-to-dcm-latent.png)

| | IRT | DCM |
|---|---|---|
| 潜在変数 | 連続の $\theta$ | 2 値のベクトル $\boldsymbol{\alpha}$ |
| 報告するもの | 尺度上の位置 | 各アトリビュートの習得・未習得 |
| 項目と潜在変数の関係 | 識別力・困難度 | Q 行列で指定し、項目モデルで形を決める |
| 向いている用途 | 順位づけ、選抜、尺度化 | 学習のフィードバック、指導計画 |

## DCM は制約つきの潜在クラスモデル

$\boldsymbol{\alpha}$ のとりうる値は有限個（$2^K$ 個）なので、DCM は**潜在クラス**モデルの一種として書けます。クラス $c$ の割合を $\pi_c$、クラス $c$ の受検者が項目 $j$ に正答する確率を $P_{jc}$ とすると、受検者 $i$ の反応ベクトル $\boldsymbol{x}_i$ の確率は

$$
P(\boldsymbol{x}_i)=\sum_{c=1}^{C}\pi_c\prod_{j=1}^{J}P_{jc}^{x_{ij}}(1-P_{jc})^{1-x_{ij}}
$$

です。ふつうの潜在クラス分析では $P_{jc}$ がすべて自由ですが、DCM では次の 2 つの制約をかけます。

1. クラスはアトリビュート習得パタンと 1 対 1 に対応する（クラスに「意味」が最初からついている）。
2. 項目 $j$ の正答確率は、その項目が要求するアトリビュート（Q 行列で指定する）の習得状況だけで決まり、その決まり方は項目モデル（DINA、G-DINA など）が与える。

この 2 つの制約のおかげで、推定されたクラスを「A1 と A3 だけ習得しているクラス」と読めるようになります。式の細部は[第 3 章](./03-general-form)で扱います。

## PISA 読解に DCM を当てはめてみる

使う Q 行列は次のとおりです。行が項目、列がアトリビュートで、1 はその項目を解くのにそのアトリビュートが必要という意味です。

```python
q.head(8)
```

```text:出力
          A1  A2  A3  A4  A5
R040Q02    1   0   1   0   0
R040Q03A   1   0   1   1   0
R040Q03B   0   0   0   1   1
R040Q04    0   1   1   1   0
R040Q06    1   0   1   0   0
R077Q02    1   1   0   0   0
R077Q04    1   1   1   0   0
R077Q06    0   1   0   0   1
```

flexpydcm では、Q 行列と項目モデルから `Model` を作り、`fit` で推定します。ここでは最も一般的な項目モデルの一つである G-DINA（[第 5 章](./05-gdina-link)）をすべての項目に使います。

```python
spec = fx.Model.uniform(fx.GDINA(), q_matrix=q)
res = fx.fit(spec, y, method=fx.EM(max_iter=5000))
print(res.summary())
```

```text:出力
Diagnostic classification model, EM (GDINA)
  persons: 1095  items: 20  attributes: 5
  latent distribution: Saturated  permitted patterns: 32 of 32
  iterations: 2396  converged: True
  log-likelihood: -11945.3547  parameters: 123
  AIC: 24136.71  BIC: 24751.53
  attribute prevalence: A1=0.634, A2=0.597, A3=0.572, A4=0.377, A5=0.572
IdentificationWarning: The standard errors of 14 of 123 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: A4, R040Q03A: A1:A4, R040Q03A: A3:A4, R040Q03A: A1:A3:A4, R040Q03B: A5 and 9 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
```

:::message
`fx.EM(max_iter=5000)` で EM アルゴリズムの反復の上限を既定の 2000 回から増やしています。このデータの G-DINA は 2000 回では収束の基準に届きません。なぜ時間がかかるのかは[第 7 章](./07-em-by-hand)で扱います。
:::

最後の `IdentificationWarning` は、標準誤差が計算できないパラメタが 14 個あることを知らせています。正答確率が 0 や 1 の近くに張りついたパラメタなどで起こります。推定そのものは終わっているので、ここでは先に進み、[第 7 章](./07-em-by-hand)と[第 8 章](./08-standard-errors)で原因を見ます。

`summary()` の各行の意味は次のとおりです。

- **latent distribution: Saturated**: アトリビュート習得パタンの分布に制約を置かず、32 クラスの割合をすべて自由に推定した（[第 15 章](./15-structural-models)）。
- **converged**: EM が収束の基準を満たしたか。
- **log-likelihood・parameters・AIC・BIC**: モデル比較に使う量（[第 11 章](./11-model-comparison)）。
- **attribute prevalence**: 各アトリビュートを習得している人の割合の推定値。

## 出力: `FitResult`

`fit` が返す `FitResult` には多くの情報が入っています。本書の各章でどこを使うかを先に見ておきましょう。

| 戻り値 | 属性・メソッド | 章 |
|---|---|---|
| 項目パラメタ（推定値と標準誤差） | `res.parameters` | 4〜6, 8 |
| パタンごとの正答確率 | `res.item_probabilities` | 4〜6 |
| アトリビュートの習得率 | `res.attributes` | 1, 15 |
| アトリビュート習得パタンの割合 | `res.classes` | 3, 15 |
| 受検者ごとの事後確率 | `res.posterior` | 3, 10 |
| 受検者ごとの推定 | `res.score(y)` | 10 |
| 分類精度 | `res.classification_accuracy(y)` | 10 |
| 適合度 | `res.m2(y)`, `res.item_fit(y)` など | 12 |
| Q 行列の検証 | `res.validate_q_matrix(y)` | 13 |

まずアトリビュートごとの習得率です。

```python
res.attributes
```

```text:出力
  attribute  prevalence
0        A1       0.634
1        A2       0.597
2        A3       0.572
3        A4       0.377
4        A5       0.572
```

A4（推論する）の習得率が 4 割に届かず、ほかより低くなっています。この A4 には後で気になる点が出てくるので、覚えておいてください。次に、32 通りのパタンのうち割合の大きいものを見ます。パタンの文字列は左から A1, A2, …, A5 の順です。

```python
res.classes.sort_values("proportion", ascending=False).head(8)
```

```text:出力
   pattern  proportion
31   11111       0.220
0    00000       0.176
29   11101       0.161
24   11000       0.114
5    00101       0.106
26   11010       0.088
7    00111       0.034
16   10000       0.019
```

全部できる「11111」と全部できない「00000」で 4 割ほどを占めますが、「11101」（A4 だけ未習得）、「11000」（情報を見つけて主旨をつかむところまで）のような途中のパタンにもまとまった人数がいます。このように「どこまでできているか」の型が見えるのが DCM の出力の特徴です。

## 受検者ごとの診断

受検者ごとの結果は `score` で求めます。既定では、各アトリビュートを習得している事後確率（[第 10 章](./10-scoring)で扱う EAP）が返ります。

```python
eap = res.score(y)
eap.head()
```

```text:出力
      A1     A2     A3   A4     A5
0  0.993  0.806  1.000  1.0  1.000
1  0.882  0.443  0.808  1.0  0.810
2  1.000  1.000  0.998  1.0  0.998
3  1.000  1.000  1.000  1.0  1.000
4  1.000  1.000  0.999  1.0  0.999
```

習得しているかどうかの閾値を仮に 0.5 と設定し、その値を境に 0 と 1 に分ければ、受検者ごとの診断が可能です。同じ合計点（素点）の受検者でも、診断は同一とは限りません。合計点が 12 点の受検者を何人か見てみます。

```python
total = y.sum(axis=1)
profile = (eap >= 0.5).astype(int).astype(str).agg("".join, axis=1)
pd.DataFrame({"total": total, "profile": profile})[total == 12].profile.value_counts().head(6)
```

```text:出力
profile
11000    24
11010    13
00101     7
10101     5
00111     3
11101     2
Name: count, dtype: int64
```

同じ 12 点でも、どの項目に正答したかによって、推定されるパタンが分かれます。合計点では区別できない違いを、Q 行列を通して読み分けているわけです。

最後に、合計点と各アトリビュートの習得確率の関係を図にします。

```python
fig, axes = plt.subplots(1, 5, figsize=(14, 3), sharey=True)
for ax, a in zip(axes, eap.columns):
    ax.scatter(total + np.random.default_rng(0).uniform(-0.2, 0.2, len(total)), eap[a], s=4, alpha=0.3)
    ax.set_title(a)
    ax.set_xlabel("total score")
axes[0].set_ylabel("P(mastery | responses)")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/01-from-irt-to-dcm-1.png)

A1・A2・A3・A5 では、合計点が高いほど習得確率も高くなりますが、中ほどの合計点では習得確率が 0 から 1 まで散らばっています。合計点（あるいは $\theta$）では区別できない違いを、DCM が取り出していることが分かります。

一方で A4 は（直感的には）おかしな形をしています。習得確率がほぼ 0 か 1 に分かれ、0 のほうには合計点が 18 点以上の受検者も混じり、1 のほうには 4〜6 点の受検者も混じっています。合計点との対応がほかのアトリビュートよりずっとゆるやかです。A4 を要求する項目の推定値を見ると、理由の一端が分かります。

```python
ip = res.item_probabilities
ip[ip["item"] == "R040Q03A"]
```

```text:出力
        item pattern  probability
4   R040Q03A     000    8.258e-02
5   R040Q03A     001    1.000e-04
6   R040Q03A     010    5.695e-01
7   R040Q03A     011    6.424e-01
8   R040Q03A     100    2.429e-01
9   R040Q03A     101    5.356e-01
10  R040Q03A     110    6.325e-01
11  R040Q03A     111    9.096e-01
```

R040Q03A は A1・A3・A4 を要求する項目です。パタンの文字列は、この項目が要求するアトリビュートだけを左から並べたもの（A1, A3, A4）です。何も習得していない「000」の正答確率が 0.08 なのに、A4 だけ習得した「001」は 0.0001 まで下がっています。つまり「A4 を習得すると正答しにくくなる」という結果になっています。

ここで「そもそも A4 を測っている項目自体の出来（通過率や識別力）が悪いのではないか」と疑いたくなります。古典的テスト理論（CTT）の基本指標である**通過率**（正答率 `p`）と**修正 I-T 相関**（その項目を除いた合計点との相関係数 `r_it`）で、A4 を要求する 4 項目とほかの 16 項目を比べてみます。

```python
p_val = y.mean()
r_it = pd.Series({col: y[col].corr(total - y[col]) for col in y.columns})
item_stats = pd.DataFrame({"p": p_val, "r_it": r_it, "A4": q["A4"]})
print(item_stats[item_stats["A4"] == 1])
print()
print(item_stats.groupby("A4")[["p", "r_it"]].agg(["mean", "min", "max"]))
```

```text:出力
              p   r_it  A4
R040Q03A  0.516  0.474   1
R040Q03B  0.321  0.462   1
R040Q04   0.744  0.476   1
R216Q06   0.641  0.489   1

        p                 r_it              
     mean    min    max   mean    min    max
A4                                          
0   0.588  0.348  0.801  0.443  0.229  0.579
1   0.555  0.321  0.744  0.475  0.462  0.489
```

意外なことに、A4 を要求する 4 項目は通過率も極端ではなく、修正 I-T 相関はすべて 0.46〜0.49 とほかの 16 項目の平均（0.443）を上回っています。

1 次元の IRT でも確かめておきます。IRT のパッケージ flexpyirt で 2 パラメタ・ロジスティックモデル（2PL）を周辺最尤法で当てはめ、識別力 $a$ を比べます。

```python
import flexpyirt as irt

res_2pl = irt.fit(irt.Model.uniform(irt.TwoPL(), items=list(y.columns)), y,
                  se=None, progress=False)
item_stats["a"] = res_2pl.items.set_index("item")["a"]
print(item_stats[item_stats["A4"] == 1].round(3))
print()
print(item_stats.groupby("A4")["a"].agg(["mean", "min", "max"]).round(3))
```

```text:出力
              p   r_it  A4      a
R040Q03A  0.516  0.474   1  1.349
R040Q03B  0.321  0.462   1  1.513
R040Q04   0.744  0.476   1  1.578
R216Q06   0.641  0.489   1  1.526

     mean    min    max
A4                     
0   1.389  0.526  2.363
1   1.491  1.349  1.578
```

識別力で見ても、4 項目は 1.35〜1.58 と、ほかの 16 項目の平均（1.39）と同じかそれ以上です。項目単体の品質が悪いわけではありません。

それでも A4 の推定が直感に反した結果になるのは、**1 次元の尺度（合計点や $\theta$）をよく分けることと、DCM で個別のアトリビュートを切り分けられることが別物だから**です（Rupp et al., 2010）。PISA のような 1 次元テストに後から Q 行列を当てはめる分析（retrofitting）では、テスト全体として優秀な項目でも下位スキルを分離する設計になっていないことが少なくありません（Sessoms & Henson, 2018）。実際、A4 は 4 項目でしか測られておらず（[第 2 章](./02-attributes-and-q-matrix)）、A4 だけを単独で測る項目もありません（Madison & Bradshaw, 2015）。しかも 4 項目のうち 3 項目は同じ大問（R040）に偏っています。こうした弱い構造に、パラメタが多く制約のない G-DINA を当てはめたため、解釈しにくい推定値に落ち着いたのです。

この問題には、単調性制約（[第 6 章](./06-reduced-models)）、大問内の局所依存（[第 12 章](./12-model-fit)）、Q 行列の検証（[第 13 章](./13-q-matrix-validation)）、実データ分析事例（[第 16 章](./16-pisa-walkthrough)）で戻ってきます。ソフトウェアの出力をそのまま報告せず、推定値が意味の通る形をしているかを確かめることも、DCM を使ううえで大事な作業です。

## まとめ

- IRT は連続の 1 次元の潜在変数を、DCM は 2 値のアトリビュートの組を推定する。
- DCM は、クラスとアトリビュート習得パタンを対応させ、Q 行列と項目モデルで正答確率を制約した潜在クラスモデルである。
- flexpydcm では `Model.uniform(項目モデル, q_matrix=Q)` でモデルを作り、`fit` で推定し、`attributes`・`classes`・`score` などで結果を読む。
- 古典的テスト理論や 1 次元 IRT で優良な項目でも、Q 行列の項目数や構成次第で DCM の推定が不安定になることがある。推定値が意味の通る形をしているか（たとえば、アトリビュートを習得すると正答確率が下がっていないか）を確かめる。

次の章では、DCM の要である Q 行列とアトリビュートを詳しく見ます。

:::message
関連するチュートリアル: flexpydcm-tutorials の「チュートリアル 0: クイックスタート」は、flexpydcm に同梱の ECPE データで同じ流れをたどっています。
:::

## 参考文献

- Chen, H., & Chen, J. (2016). Exploring reading comprehension skill relationships through the G-DINA model. *Educational Psychology*, 36(6), 1049–1064.
- Madison, M. J., & Bradshaw, L. P. (2015). The effects of Q-matrix design on classification accuracy in the log-linear cognitive diagnosis model. *Educational and Psychological Measurement*, 75(3), 491–511. https://doi.org/10.1177/0013164414539162
- Rupp, A. A., Templin, J., & Henson, R. A. (2010). *Diagnostic measurement: Theory, methods, and applications*. Guilford Press.
- Sessoms, J., & Henson, R. A. (2018). Applications of diagnostic classification models: A literature review and critical commentary. *Measurement: Interdisciplinary Research and Perspectives*, 16(1), 1–17. https://doi.org/10.1080/15366367.2018.1435104
