---
title: "DCM の一般形"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1hJILv-zn7GnxOTycOpUk78Op0sTqbT2E)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

DINA、G-DINA、ACDM……と DCM にはたくさんの名前がありますが、どれも同じ骨組みの上に立っています。この章ではその骨組み、つまり**測定モデル**と**構造モデル**の組み合わせとしての DCM を式で書き、周辺尤度と事後確率を NumPy で手計算して、flexpydcm の出力と一致することを確かめます。

## 準備

```python
%pip install -q flexpydcm
```

```python
import jax
jax.config.update("jax_enable_x64", True)

import itertools

import numpy as np
import pandas as pd
from scipy.special import logsumexp
import flexpydcm as fx

pd.set_option("display.precision", 3)
pd.set_option("display.width", 100)
```

この章では、真の値が分かっている生成データを使います。3 つのアトリビュートと 12 項目の小さなテストです。

```python
q = pd.DataFrame(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
     [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]],
    columns=["A1", "A2", "A3"],
    index=[f"item{j + 1:02d}" for j in range(12)],
)
patterns = np.array(list(itertools.product([0, 1], repeat=3)))
labels = ["".join(map(str, p)) for p in patterns]
print(labels)
```

```text:出力
['000', '001', '010', '011', '100', '101', '110', '111']
```

## 測定モデルと構造モデル

DCM は大きく 2 つの構成要素から成り立っている、とみなすことができます。アトリビュート習得パタンから項目の正答確率を決めるのが**測定モデル**、受検者集団におけるアトリビュートの分布や相関構造を担っているのが**構造モデル**です。

**測定モデル**は、アトリビュート習得パタン $\boldsymbol{\alpha}_c$ の受検者が項目 $j$ に正答する確率

$$
\textcolor{#d0573a}{P_{jc}=P(X_j=1\mid\boldsymbol{\alpha}_c)}
$$

を決めます。DINA、G-DINA などの「項目モデル」の名前は、この $P_{jc}$ の決め方の違いです（第 4〜6 章）。どの項目モデルでも、$P_{jc}$ は項目 $j$ が要求するアトリビュート（Q 行列の第 $j$ 行で 1 になっているもの）だけに依存します。

**構造モデル**は、アトリビュート習得パタンの分布

$$
\textcolor{#3d8f87}{\pi_c=P(\boldsymbol{\alpha}=\boldsymbol{\alpha}_c)},\qquad \sum_{c=1}^{C}\pi_c=1
$$

を決めます。何も制約を置かなければ $C-1=2^K-1$ 個の自由なパラメタを持つ**飽和モデル**で、制約を置いたものが[第 15 章](./15-structural-models)の構造モデルです。日本語の論文では $\pi_c$ を**構造パラメタ**と呼ぶことがあります（山口, 2024）。

この 2 つをつなぐのが**局所独立**の仮定です。アトリビュート習得パタンが同じなら、項目への反応は互いに独立とします。

$$
P(\boldsymbol{x}_i\mid\boldsymbol{\alpha}_c)=\prod_{j=1}^{J}P_{jc}^{x_{ij}}(1-P_{jc})^{1-x_{ij}}
$$

2 つを合わせると、受検者 $i$ の正誤パタンの確率は次のように書けます。後の「周辺尤度」の節で使う式です。

$$
P(\boldsymbol{x}_i)=\sum_{c=1}^{C}\textcolor{#3d8f87}{\underbrace{\pi_c}_{\text{構造モデル}}}\;\textcolor{#d0573a}{\underbrace{\prod_{j=1}^{J}P_{jc}^{x_{ij}}(1-P_{jc})^{1-x_{ij}}}_{\text{測定モデル}}}
$$

パタン $c$ の人の割合（構造モデル）に、パタン $c$ の人がこの正誤パタンを示す確率（測定モデル）を掛け、すべてのパタンについて足したものです。

同じ関係を、プレート図で描くと次のようになります。

![構造モデルと測定モデルのプレート図](/images/flexpydcm-dcm/03-general-form-plate.png)

白抜きの丸は観測されない量、塗りつぶした丸は観測される正誤反応、四角は分析者が与えて固定する Q 行列の行の要素です。角の丸い枠（プレート）は、中にあるものが添え字の数だけあることを表します。受検者の枠の中の $\alpha_i$（受検者 $i$ の習得パタンで、どれかの $\boldsymbol{\alpha}_c$ に等しい）は受検者ごとに 1 つ、項目の枠の中の $\delta_j$ と $\mathbf{q}_j$ は項目ごとに 1 つ、2 つの枠が重なる $x_{ij}$ は受検者と項目の組ごとに 1 つです。枠の外の $\pi$ は、集団全体で 1 つです。$\delta_j$ は項目 $j$ のパラメタをまとめて書いたもので、DINA なら $g_j$ と $s_j$（[第 4 章](./04-dina-dino)）です。色は上の式と同じで、左上の $\pi \to \alpha_i$ が構造モデル、右下の $\delta_j,\mathbf{q}_j \to x_{ij}$ が測定モデルです。

## データ生成過程

統計モデルの背景にはデータの生成過程が存在します。一見複雑なモデルであっても、モデルの設計にしたがって（疑似）乱数で反応を作ってみると、どのように構成されているのか見通しが良くなることがあります。DCM では、基本的に次の 2 段階で反応が作られると考えます。

1. **構造モデル**: 受検者ごとに、割合 $\pi_c$ に従ってパタン $c$ を 1 つ選ぶ。
2. **測定モデル**: 項目ごとに、確率 $P_{jc}$ で 1、残りの確率で 0 を出す。

1 段目の $\pi_c$ を決めるのが構造モデルです。下のコードでは、8 つのパタンの割合を `pi_true` として直接与えています。$\pi_c$ に何も制約を置かないので、飽和モデルからデータを作ることにあたります。`pi_true` は 000（どれも未習得）と 111（すべて習得）に多くの人を置いているので、この集団ではアトリビュートどうしに正の相関があります（どの 2 つの間も相関は 0.39）。構造モデルを替えると、この 1 段目の作り方が変わります。たとえば[第 15 章](./15-structural-models)の独立モデルでは、アトリビュートごとに習得の確率 $p_k$ で 0 か 1 を引き、それを並べたものがその人のパタンになります。この場合、アトリビュートどうしは無相関です。

2 段目の $P_{jc}$ を作るには、測定モデルの中身である項目モデルが必要です。ここでは[第 4 章](./04-dina-dino)の DINA モデルを先取りして使います。DINA では、項目の要求するアトリビュートをすべて習得していれば $1-s_j$、そうでなければ $g_j$ が正答確率です（$s_j$ はスリップ、$g_j$ は当て推量のパラメタ）。

```python
rng = np.random.default_rng(1)
pi_true = np.array([0.25, 0.05, 0.05, 0.10, 0.05, 0.10, 0.10, 0.30])
g_true = np.full(12, 0.2)
s_true = np.full(12, 0.1)

Q = q.to_numpy()
eta = (patterns @ Q.T == Q.sum(axis=1)).astype(int)        # (C, J) ideal responses
P_true = (g_true + (1 - s_true - g_true) * eta).T           # (J, C)

N = 2000
cls = rng.choice(len(pi_true), size=N, p=pi_true)            # step 1
X = (rng.uniform(size=(N, 12)) < P_true[:, cls].T).astype(int)  # step 2
y = pd.DataFrame(X, columns=q.index)
y.mean().round(2).to_numpy()
```

```text:出力
array([0.58, 0.57, 0.59, 0.49, 0.48, 0.47, 0.4 , 0.59, 0.58, 0.58, 0.48,
       0.49])
```

flexpydcm にも同じことをする `simulate()` があり、以降の章ではそちらを使います。仕組みはこの 2 段階のとおりです。

## 周辺尤度

実際のデータでは、受検者のパタン $c$ は観測できません。そこで、すべてのパタンについての和をとった**周辺尤度**を考えます。受検者 $i$ の反応の確率は

$$
P(\boldsymbol{x}_i)=\sum_{c=1}^{C}\pi_c\prod_{j=1}^{J}P_{jc}^{x_{ij}}(1-P_{jc})^{1-x_{ij}}
$$

で、データ全体の対数尤度は

$$
\ell=\sum_{i=1}^{N}\log\sum_{c=1}^{C}\pi_c\prod_{j=1}^{J}P_{jc}^{x_{ij}}(1-P_{jc})^{1-x_{ij}}
$$

です。DCM の推定は、この $\ell$ を最大にする $P_{jc}$（を決める項目パラメタ）と $\pi_c$ を求めることです（**周辺最尤推定法**）。

flexpydcm で DINA を推定します。

```python
spec = fx.Model.uniform(fx.DINA(), q_matrix=q)
res = fx.fit(spec, y)
print(res.loglik, res.converged)
```

```text:出力
-13081.840977938034 True
```

推定された $P_{jc}$ は `res.item_class_probs`（$J\times C$ の配列）、$\pi_c$ は `res.class_probs`（長さ $C$）に入っています。列の並びは上の `labels` と同じです。これを使って $\ell$ を手で計算します。小さな確率の積は桁あふれしやすいので、対数をとってから `logsumexp` で和をとります。

```python
P = res.item_class_probs                     # (J, C)
pi = res.class_probs                         # (C,)

# log P(x_i | alpha_c): (N, C)
log_lik_ic = X @ np.log(P) + (1 - X) @ np.log(1 - P)
log_joint = log_lik_ic + np.log(pi)          # log pi_c + log P(x_i | alpha_c)
loglik_by_hand = logsumexp(log_joint, axis=1).sum()
print(loglik_by_hand, res.loglik, np.isclose(loglik_by_hand, res.loglik))
```

```text:出力
-13081.840977938033 -13081.840977938034 True
```

一致しました。`X @ np.log(P)` は $\sum_j x_{ij}\log P_{jc}$ を全員・全クラスについて一度に計算する書き方です。

## 事後確率

反応を所与として受検者 $i$ がパタン $c$ である確率を求めたものが**事後確率**です。ベイズの定理から

$$
P(\boldsymbol{\alpha}_c\mid\boldsymbol{x}_i)=\frac{\pi_c\,P(\boldsymbol{x}_i\mid\boldsymbol{\alpha}_c)}{\sum_{c'}\pi_{c'}\,P(\boldsymbol{x}_i\mid\boldsymbol{\alpha}_{c'})}
$$

です。分子はさきほどの `log_joint`、分母はその `logsumexp` なので、ほぼ計算済みです。

```python
post_by_hand = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
print(np.abs(post_by_hand - res.posterior).max())
pd.DataFrame(res.posterior[:3], columns=labels).round(3)
```

```text:出力
2.220446049250313e-15
     000    001    010    011    100    101    110    111
0  0.007  0.001  0.029  0.001  0.032  0.132  0.788  0.010
1  0.000  0.000  0.000  0.000  0.000  0.013  0.000  0.986
2  0.992  0.003  0.003  0.000  0.003  0.000  0.000  0.000
```

`res.posterior` と小数点以下 14 桁まで一致します。1 人目は `110`（A1 と A2 を習得）の事後確率が 0.79、2 人目は `111` が 0.99、3 人目は `000` が 0.99 です。1 人目のように、事後確率が 1 つのパタンに集中しきらない受検者もいます。

事後確率は推定の中心にある量です。[第 7 章](./07-em-by-hand)の EM アルゴリズムでは、この事後確率を使ってパラメタを更新します。[第 10 章](./10-scoring)では、事後確率から受検者ごとのアトリビュート習得パタンを推定します。

## アトリビュートの習得率

アトリビュート $k$ を習得している人の割合は、$\alpha_k=1$ のパタンの割合を足したものです。

$$
P(\alpha_k=1)=\sum_{c=1}^{C}\pi_c\,\alpha_{ck}
$$

```python
prevalence_by_hand = pi @ patterns
pd.DataFrame({"by hand": prevalence_by_hand,
              "flexpydcm": res.attributes["prevalence"].to_numpy(),
              "true": pi_true @ patterns}, index=q.columns)
```

```text:出力
    by hand  flexpydcm  true
A1    0.548      0.548  0.55
A2    0.545      0.545  0.55
A3    0.541      0.541  0.55
```

推定値は真の値の近くに戻っています。

## パラメタの数を数える

モデル比較（[第 11 章](./11-model-comparison)）では、自由なパラメタの数が必要になります。DINA は項目ごとに当て推量とスリップの 2 つ、飽和の構造モデルは $2^K-1$ 個なので、

$$
2J+(2^K-1)=2\times12+7=31
$$

です。

```python
print(res.n_params)
res.parameters.head(4)
```

```text:出力
31
     item      param  estimate     se
0  item01  intercept     0.198  0.016
1  item01         A1     0.697  0.019
2  item02  intercept     0.184  0.015
3  item02         A2     0.714  0.019
```

flexpydcm の DINA は、項目のパラメタを `intercept`（$=g_j$）と、要求するアトリビュートすべての交互作用の係数（$=1-s_j-g_j$）で表します。この書き方の理由は第 4・5 章で説明します。

## まとめ

- DCM は、正答確率 $P_{jc}$ を決める**測定モデル**と、パタンの分布 $\pi_c$ を決める**構造モデル**を、局所独立の仮定でつないだもの。
- 推定は周辺尤度 $\ell=\sum_i\log\sum_c\pi_c\prod_j P_{jc}^{x_{ij}}(1-P_{jc})^{1-x_{ij}}$ の最大化。
- 事後確率 $P(\boldsymbol{\alpha}_c\mid\boldsymbol{x}_i)$ は $\pi_c$ と $P(\boldsymbol{x}_i\mid\boldsymbol{\alpha}_c)$ の積を正規化したもの。
- flexpydcm の `item_class_probs`・`class_probs`・`posterior`・`loglik` は、この式どおりの量である。

次の部では、測定モデル $P_{jc}$ の決め方、つまり項目モデルを見ていきます。
