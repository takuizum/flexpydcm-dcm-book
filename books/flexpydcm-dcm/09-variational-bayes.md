---
title: "変分ベイズ推定"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1ILDA1T2evS_fadNRsYMZAOw1_vPGA1Dh)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

ここまでの推定はすべて最尤法（EM）でした。この章では、ベイズ推定の一種である変分ベイズ（variational Bayes; VB）を扱います。VB は、EM と同じくらい速く、（EM でも可能でしたが）パラメタに事前分布を置けるので、受検者が少ないときや確率が境界に張りつくときに役立ちます。flexpydcm の `VB` は Yamaguchi & Okada (2020a, 2020b) のアルゴリズムです。

## 準備

[第 1 章](./01-from-irt-to-dcm)と同じ PISA 2000 読解のデータを、正誤を `y`、Q 行列を `q` として読み込みます。読み込みのコードは毎章同じなので、折りたたんでおきます。

:::details パッケージとデータを読み込むコード

```python
%pip install -q flexpydcm rdata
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

:::


## 最尤推定・MCMC と変分ベイズの違い

変分ベイズの具体的な式に入る前に、ここまでの最尤推定（EM）や、ベイズ推定でよく使われる MCMC と何が違うのかを整理しておきます。

### 最尤推定（EM）との違い

[第 7 章](./07-em-by-hand)・[第 8 章](./08-standard-errors)で扱った最尤推定では、項目の正答確率 $\boldsymbol{\theta}$ やクラスの割合 $\boldsymbol{\pi}$ を「未知の定数」とみなし、データの周辺尤度を最大にする **1 点（点推定値）** を求めます。推定値の不確かさは、対数尤度の山の曲がり具合から標準誤差として漸近的に近似します。そのため、受検者が少ないときや確率が境界に張りついたときには、推定値が 0 や 1 に飛んだり、標準誤差が `NaN` になったりします。

これに対して**ベイズ推定**では、パラメタも確率変数とみなし、データを見る前の仮定（事前分布）とデータ（尤度）を合わせて、**事後分布**そのものを求めます。推定値としては事後平均などの代表値を使い、不確かさも事後分布の広がり（事後標準偏差や信用区間）として直接得られます。なお、EM に事前分布（ペナルティ）を足して事後確率の最大値を求める MAP 推定も可能ですが、MAP 推定で得られるのもあくまで 1 点です。事後分布全体を扱う点がベイズ推定の大きな違いです。

### MCMC との違い

DCM の未知数は、受検者のアトリビュート習得パタン $\boldsymbol{Z}$、項目の正答確率 $\boldsymbol{\theta}$、クラスの割合 $\boldsymbol{\pi}$ の 3 つです。これらの同時事後分布 $p(\boldsymbol{Z},\boldsymbol{\theta},\boldsymbol{\pi}\mid\boldsymbol{X})$ はそのままでは解析的に扱えないため、実際のベイズ推定では近似計算を行います。代表的なアプローチが、**MCMC**（マルコフ連鎖モンテカルロ法）と**変分ベイズ（VB）**です。

- **MCMC**（ギブスサンプリングや HMC など）は、大量の乱数を発生させて真の事後分布から標本を得る（数値近似する）方法です。十分に長く計算すれば真の事後分布にいくらでも近づけられ、ACDM・LLM・高次モデルといったさまざまなモデルや自由な事前分布にも適用できます。一方、計算に時間がかかり、収束の診断やラベルスイッチングへの対処も必要になります。
- **変分ベイズ（VB）**は、真の事後分布を扱いやすい分布の形に制限し、元の事後分布に最も近い分布を**最適化**で探す方法です。乱数ではなく反復計算で解くため、EM と同じくらい速く、収束も追いやすいのが利点です。その代わり、近似の仮定に由来する誤差が残り、後で見るように事後標準偏差が小さめに出やすい傾向があります。

また、VB で EM のように各ステップを閉じた（解析的な）式で高速に更新するには、解析的に求められるようにモデルの定式化や事前分布（共役事前分布）をうまく選ぶ必要があります。この章で扱うアルゴリズムや flexpydcm の `VB` でも、解析的な更新式が得られるようにモデルと事前分布を設計しており、そのぶん対応するモデルや事前分布には一定の範囲があります（章末の「使えないもの」でまとめます）。

3 つの手法の違いを並べると次のようになります。

| 観点 | 最尤推定（EM） | ベイズ推定（MCMC） | 変分ベイズ（VB） |
|---|---|---|---|
| 求めるもの | パラメタの点推定値 | 事後分布からの乱数標本 | 事後分布の近似分布 |
| 事前分布 | 基本なし（MAP なら可） | 自由に置ける | 置ける（閉じた式では共役分布を選ぶ） |
| 不確かさの表現 | 標準誤差（漸近近似） | 事後分布の標本から計算 | 近似事後分布の標準偏差（小さめに出やすい） |
| 計算の速さ | 速い | 遅い | 速い（EM と同程度） |
| モデルの自由度 | 高い | 高い | 解析的に更新できる形に設計した範囲 |

## 変分ベイズの考え方

ここからは、VB が同時事後分布 $p(\boldsymbol{Z},\boldsymbol{\theta},\boldsymbol{\pi}\mid\boldsymbol{X})$ をどう近似するかを見ます。VB では、同時事後分布を互いに独立な部分の積で近似します（平均場近似）。

$$
p(\boldsymbol{Z},\boldsymbol{\theta},\boldsymbol{\pi}\mid\boldsymbol{X})\approx q(\boldsymbol{Z})\,q(\boldsymbol{\theta})\,q(\boldsymbol{\pi})
$$

近似の良さは、対数周辺尤度の下限である ELBO（evidence lower bound）で測ります。

$$
\log p(\boldsymbol{X})\ \ge\ \mathrm{ELBO}(q)=\mathbb{E}_q\bigl[\log p(\boldsymbol{X},\boldsymbol{Z},\boldsymbol{\theta},\boldsymbol{\pi})\bigr]-\mathbb{E}_q\bigl[\log q(\boldsymbol{Z},\boldsymbol{\theta},\boldsymbol{\pi})\bigr]
$$

ELBO を $q(\boldsymbol{Z})$、$q(\boldsymbol{\theta})$、$q(\boldsymbol{\pi})$ の順に 1 つずつ最大化することを繰り返します。正答確率にベータ分布、クラスの割合にディリクレ分布という共役な事前分布を置くと、各ステップは閉じた（事後分布が解析的に求まる）式になります。

- $q(\boldsymbol{\theta})$: 各項目・各縮約パタンの正答確率はベータ分布 $\mathrm{Beta}(a_{jl},b_{jl})$ に従う。$a$ は「そのパタンの人の正答数の期待値 + 事前分布の $a$」、$b$ は「誤答数の期待値 + 事前分布の $b$」
- $q(\boldsymbol{\pi})$: ディリクレ分布。各クラスの人数の期待値 + 事前分布の集中度
- $q(\boldsymbol{Z})$: 受検者ごとのクラスの事後確率。EM の E ステップと同じ形で、パラメタの代わりにその対数の期待値を使う

[第 7 章](./07-em-by-hand)の EM と見比べると、構造はほとんど同じです。EM が M ステップで「期待度数から確率を 1 点で求める」ところを、VB は「期待度数に事前分布を足して分布を求める」に置き換えています。

## もう一つの書き方: G 行列

各縮約パタンの正答確率はベータ分布に従うと述べました。Yamaguchi & Okada (2020b) は、この共役な形を導くために、飽和 DCM（G-DINA）を[第 5 章](./05-gdina-link)・[第 7 章](./07-em-by-hand)とは違う記法で書き直しています。推定するものは同じ「縮約パタンごとの正答確率」ですが、書き方を変えると、ベイズ推定の更新式がそのまま読み取れるようになります。論文中でも、既存の飽和 DCM の定式化は条件付き共役な事前分布を導くのに向いていない、と動機を書いています。

### クラスを one-hot ベクトルで表す

受検者 $i$ がどのクラスにいるかを、長さ $C=2^K$ で、属するクラスの要素だけが 1、ほかは 0 のベクトル $\mathbf{z}_i$ で表します（論文ではクラスの数を $H$ と書いています）。

項目 $j$ が要求するアトリビュートが $K_j^*$ 個なら、項目から見て区別できるのは縮約パタン $H_j^*=2^{K_j^*}$ 通りです。クラスを縮約パタンにまとめる $H_j^*\times C$ の 0/1 行列を $\mathbf{G}_j$ とします。クラス $c$ の縮約パタンが $h^*$ なら $g_{jh^*c}=1$、それ以外は 0 です。すると

$$
\mathbf{z}_{ji}=\mathbf{G}_j\mathbf{z}_i
$$

は、受検者 $i$ が項目 $j$ のどの縮約パタンにいるかを表す、長さ $H_j^*$ の one-hot ベクトルになります。$\mathbf{G}_j$ は Q 行列の第 $j$ 行だけで決まります。$K=3$、$\boldsymbol{q}_j=(1,1,0)$ の項目で作ってみます。

```python
import itertools


def g_matrix(q_row):
    """Q 行列の 1 行から G 行列（縮約パタン × クラス）を作る。"""
    q_row = np.asarray(q_row)
    classes = np.array(list(itertools.product([0, 1], repeat=len(q_row))))
    req = np.flatnonzero(q_row)
    reduced = np.array(list(itertools.product([0, 1], repeat=len(req))))
    G = (classes[None, :, req] == reduced[:, None, :]).all(axis=2).astype(int)
    return pd.DataFrame(
        G,
        index=["".join(map(str, r)) for r in reduced],
        columns=["".join(map(str, c)) for c in classes],
    )


g_matrix([1, 1, 0])
```

```text:出力
    000  001  010  011  100  101  110  111
00    1    1    0    0    0    0    0    0
01    0    0    1    1    0    0    0    0
10    0    0    0    0    1    1    0    0
11    0    0    0    0    0    0    1    1
```

どの列（クラス）にも 1 がちょうど 1 つあります。たとえばクラス `110` と `111` は 3 つ目のアトリビュートだけが違い、この項目にとっては同じ縮約パタン `11` です。PISA 読解の R110Q01 は 3 つのアトリビュートを要求するので、$\mathbf{G}_j$ は $8\times 32$ です。

```python
G = g_matrix(q.loc["R110Q01"])
print(G.shape, " 各列の 1 の数:", sorted(set(G.sum(axis=0))))
```

```text:出力
(8, 32)  各列の 1 の数: [1]
```

### 尤度がベルヌーイ分布の混合になる

縮約パタン $h^*$ の人の正答確率を $\theta_{jh^*}$ と書くと、項目反応関数は

$$
P(X_{ij}=1\mid\mathbf{z}_i)=\prod_{h^*=1}^{H_j^*}\theta_{jh^*}^{\,z_{jih^*}}
$$

です。$\mathbf{z}_{ji}$ は 1 か所だけが 1 なので、この積は自分の縮約パタンの $\theta_{jh^*}$ を 1 つ取り出しているだけです。尤度は

$$
P(\boldsymbol{X}\mid\boldsymbol{Z},\boldsymbol{\theta})=\prod_{i=1}^{N}\prod_{j=1}^{J}\prod_{h^*=1}^{H_j^*}\Bigl\{\theta_{jh^*}^{\,x_{ij}}(1-\theta_{jh^*})^{1-x_{ij}}\Bigr\}^{z_{jih^*}}
$$

となり、ベルヌーイ分布の混合です。$\theta_{jh^*}$ だけを見ればベルヌーイ分布の積なので、ベータ分布が共役な事前分布になります。$\mathbf{z}_i$ がクラスの割合 $\boldsymbol{\pi}$ のカテゴリカル分布に従うとすれば、$\boldsymbol{\pi}$ にはディリクレ分布が共役です。

### 更新式

受検者 $i$ がクラス $c$ にいる事後確率を $r_{ic}=\mathbb{E}_q[z_{ic}]$ とすると、縮約パタンへの所属の期待値は $\mathbb{E}_q[\mathbf{z}_{ji}]=\mathbf{G}_j\mathbf{r}_i$ です。事前分布を $\theta_{jh^*}\sim\mathrm{Beta}(a^0,b^0)$、$\boldsymbol{\pi}\sim\mathrm{Dirichlet}(\nu^0_1,\dots,\nu^0_C)$（$\nu^0_c$ は集中度）とすると、共役性から次の形になります。

$$
q(\theta_{jh^*})=\mathrm{Beta}\Bigl(a^0+\sum_{i=1}^{N}[\mathbf{G}_j\mathbf{r}_i]_{h^*}\,x_{ij},\ \ b^0+\sum_{i=1}^{N}[\mathbf{G}_j\mathbf{r}_i]_{h^*}\,(1-x_{ij})\Bigr)
$$

$$
q(\boldsymbol{\pi})=\mathrm{Dirichlet}\Bigl(\nu^0_1+\sum_{i}r_{i1},\ \dots,\ \nu^0_C+\sum_{i}r_{iC}\Bigr)
$$

$$
\log r_{ic}=\mathbb{E}_q[\log\pi_c]+\sum_{j=1}^{J}\sum_{h^*=1}^{H_j^*}g_{jh^*c}\Bigl\{x_{ij}\,\mathbb{E}_q[\log\theta_{jh^*}]+(1-x_{ij})\,\mathbb{E}_q[\log(1-\theta_{jh^*})]\Bigr\}+\text{const.}
$$

ベータ分布とディリクレ分布の対数の期待値はディガンマ関数で書けるので、どれも閉じた式です。前の節の箇条書きを式にしたものにあたります。

### 第 7 章の EM との対応

[第 7 章](./07-em-by-hand)の記号に戻すと、$r_{ic}$ は E ステップの事後確率 $w_{ic}$ です。$\mathbf{G}_j$ を掛けることは、[第 7 章](./07-em-by-hand)で「縮約パタンごとにまとめる」と言葉で書いた操作にあたります。

$$
\sum_{i}[\mathbf{G}_j\mathbf{r}_i]_{h^*}=\sum_{c:\,g_{jh^*c}=1}I_c=I_{jh^*},\qquad
\sum_{i}[\mathbf{G}_j\mathbf{r}_i]_{h^*}\,x_{ij}=\sum_{c:\,g_{jh^*c}=1}R_{jc}=R_{jh^*}
$$

EM の M ステップは $\hat\theta_{jh^*}=R_{jh^*}/I_{jh^*}$ で、VB の $q(\theta_{jh^*})$ は $\mathrm{Beta}(a^0+R_{jh^*},\ b^0+I_{jh^*}-R_{jh^*})$ です。同じ期待度数を、EM は割り算して 1 点にし、VB は事前分布に足して分布にしています。$a^0=b^0=1$ なら事後平均は $(R_{jh^*}+1)/(I_{jh^*}+2)$ で、期待度数 $I_{jh^*}$ が 0 に近い縮約パタンでは 0.5 に寄ります。あとの節で見る「境界に張りつかない」理由はこれです。

G-DINA の EM（de la Torre, 2011）も、縮約アトリビュートベクトル $\boldsymbol{\alpha}_{lj}^*$ を添え字にして、同じ $R_{jl}/I_{jl}$ で正答確率を更新します。[第 5 章](./05-gdina-link)の $\delta$（切片・主効果・交互作用）は、推定した確率から最小二乗で求める扱いです。書き方を並べると次のようになります。

| 書き方 | パラメタ | 主に使う場面 | 本の章 |
|---|---|---|---|
| $\delta$ とリンク関数 | 確率を変換した尺度（切片・主効果・交互作用） | G-DINA・LCDM・下位モデル | 第 5・6 章 |
| 縮約アトリビュートベクトル $\boldsymbol{\alpha}_{lj}^*$ の添え字 | 縮約パタンごとの正答確率 | G-DINA の EM（de la Torre, 2011） | [第 7 章](./07-em-by-hand) |
| one-hot の $\mathbf{z}_i$ と $\mathbf{G}_j$ | 縮約パタンごとの正答確率 $\theta_{jh^*}$ | 飽和 DCM の VB（Yamaguchi & Okada, 2020b） | この章 |

飽和モデルでは、3 つは同じ確率の組を別の記法で書いたものです。なお、DINA の VB（Yamaguchi & Okada, 2020a）は G 行列を使わず、これまでどおり当て推量とスリップにベータ分布を置いています。

## PISA 読解の DINA で EM と比べる

`method=fx.VB()` を渡すだけです。既定の事前分布は、正答確率が $\mathrm{Beta}(1,1)$（一様）、クラスの割合が集中度 1 のディリクレ分布（一様）です。

```python
spec = fx.Model.uniform(fx.DINA(), q_matrix=q)
res_vb = fx.fit(spec, y, method=fx.VB())
res_em = fx.fit(spec, y)
print(res_vb.summary())
```

```text:出力
Diagnostic classification model, variational Bayes (DINA)
  persons: 1095  items: 20  attributes: 5
  latent distribution: Saturated  permitted patterns: 32 of 32
  iterations: 129  converged: True
  ELBO: -12429.8952
  attribute prevalence: A1=0.649, A2=0.673, A3=0.697, A4=0.760, A5=0.656
IdentificationWarning: The standard errors of 9 of 71 free parameters cannot be computed: the information matrix is not positive definite there (log(00000/11111), log(00001/11111), log(00010/11111), log(00100/11111), log(00101/11111) and 4 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
```

`n_iter` を EM と比べます。

```python
print("VB iterations:", res_vb.n_iter, " EM iterations:", res_em.n_iter)
```

```text:出力
VB iterations: 129  EM iterations: 423
```

VB の収束の様子も見ておきます。flexpydcm は反復ごとの ELBO を残さないので、反復の上限 `max_iter` を変えて推定し直し、止まった時点の ELBO を並べます（初期値は毎回同じです）。

```python
import warnings

iters = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, res_vb.n_iter]
elbo = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")      # 収束していないという警告を出さない
    for k in iters:
        elbo.append(fx.fit(spec, y, method=fx.VB(max_iter=k)).elbo)
elbo = np.array(elbo)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
axes[0].plot(iters, elbo, marker="o")
axes[0].set_xlabel("iteration (max_iter)")
axes[0].set_ylabel("ELBO")
axes[1].semilogy(iters[:-1], elbo[-1] - elbo[:-1] + 1e-12, marker="o")
axes[1].set_xlabel("iteration (max_iter)")
axes[1].set_ylabel("distance to final ELBO")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/09-variational-bayes-1.png)

ELBO は反復のたびに増えています。座標ごとの最大化なので、ELBO は反復で減りません。20 回ほどで最終値との差が 0.5 を切り、右の片対数の図では、[第 7 章](./07-em-by-hand)の EM と同じように、ほぼ直線に近づいていきます。VB でも、収束の様子はこのように描いて確かめることができます。

VB の結果では、`parameters` が推定値と標準誤差の代わりに事後平均（`mean`）と事後標準偏差（`sd`）を返します。

```python
pv = res_vb.parameters
pe = res_em.parameters
pd.DataFrame({
    "item": pv["item"], "param": pv["param"],
    "VB mean": pv["mean"], "VB sd": pv["sd"],
    "EM estimate": pe["estimate"], "EM se": pe["se"],
}).head(8)
```

```text:出力
       item      param  VB mean  VB sd  EM estimate  EM se
0   R040Q02  intercept    0.414  0.022        0.413  0.025
1   R040Q02      A1:A3    0.353  0.028        0.355  0.032
2  R040Q03A  intercept    0.253  0.019        0.250  0.023
3  R040Q03A   A1:A3:A4    0.504  0.026        0.505  0.032
4  R040Q03B  intercept    0.059  0.011        0.075  0.034
5  R040Q03B      A4:A5    0.477  0.023        0.458  0.044
6   R040Q04  intercept    0.531  0.022        0.529  0.024
7   R040Q04   A2:A3:A4    0.409  0.024        0.409  0.027
```

```python
pd.DataFrame({
    "VB": res_vb.attributes.set_index("attribute")["prevalence"],
    "EM": res_em.attributes.set_index("attribute")["prevalence"],
})
```

```text:出力
              VB     EM
attribute              
A1         0.649  0.622
A2         0.673  0.665
A3         0.697  0.723
A4         0.760  0.773
A5         0.656  0.654
```

項目パラメタは、R040Q03B を除いてほぼ同じです。事後標準偏差は EM の標準誤差よりやや小さめで、R040Q03B では半分以下です。平均場近似は、パラメタと習得パタンの間の依存を切ってしまうので、事後分布のばらつきを小さく見積もる傾向があることが知られています。VB の `sd` は「下限に近い不確かさ」と読むのが安全です。

アトリビュートの習得率は、A1 と A3 で 0.03 ほど違います。VB の値は事前分布を含んだ事後平均なので、最尤推定値とは一致しません。

## 境界に張りつかない

[第 7 章](./07-em-by-hand)・[第 8 章](./08-standard-errors)で見たように、PISA 読解の G-DINA を EM で推定すると、いくつかの正答確率が下限（0.0001）に張りつき、標準誤差が求まりませんでした。VB で同じモデルを推定します。

```python
spec_g = fx.Model.uniform(fx.GDINA(), q_matrix=q)
res_g_vb = fx.fit(spec_g, y, method=fx.VB())
res_g_em = fx.fit(spec_g, y, method=fx.EM(max_iter=5000))
iv = res_g_vb.item_probabilities
ie = res_g_em.item_probabilities
both = iv.assign(EM=ie["probability"].to_numpy())
both[both["item"].isin(["R040Q03A", "R110Q01"])]
```

```text:出力
IdentificationWarning: The standard errors of 14 of 123 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: A4, R040Q03A: A1:A4, R040Q03A: A3:A4, R040Q03A: A1:A3:A4, R040Q03B: A5 and 9 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
        item pattern  probability     sd         EM
4   R040Q03A     000        0.092  0.019  8.258e-02
5   R040Q03A     001        0.187  0.123  1.000e-04
6   R040Q03A     010        0.650  0.048  5.695e-01
7   R040Q03A     011        0.666  0.070  6.424e-01
8   R040Q03A     100        0.300  0.033  2.429e-01
9   R040Q03A     101        0.560  0.062  5.356e-01
10  R040Q03A     110        0.368  0.046  6.325e-01
11  R040Q03A     111        0.912  0.015  9.096e-01
52   R110Q01     000        0.509  0.031  5.004e-01
53   R110Q01     001        0.752  0.041  7.153e-01
54   R110Q01     010        0.194  0.101  1.000e-04
55   R110Q01     011        0.352  0.163  1.000e-04
56   R110Q01     100        0.855  0.050  9.999e-01
57   R110Q01     101        0.863  0.057  9.183e-01
58   R110Q01     110        0.898  0.021  8.965e-01
59   R110Q01     111        0.947  0.011  9.488e-01
```

EM で 0.0001 だった R040Q03A の `001`、R110Q01 の `010` と `011` が、VB では 0.1〜0.4 ほどの値になり、事後標準偏差も大きくなっています。これらのパタンの人はほとんどいないので、データからは決まらず、一様な事前分布の平均（0.5）のほうへ引き寄せられた結果です。大きな `sd` は「データがこの値をほとんど決めていない」ことをそのまま表しています。

```python
print("VB iterations:", res_g_vb.n_iter, " EM iterations:", res_g_em.n_iter)
pd.DataFrame({
    "VB": res_g_vb.attributes.set_index("attribute")["prevalence"],
    "EM": res_g_em.attributes.set_index("attribute")["prevalence"],
})
```

```text:出力
VB iterations: 566  EM iterations: 2396
              VB     EM
attribute              
A1         0.647  0.634
A2         0.593  0.597
A3         0.545  0.572
A4         0.422  0.377
A5         0.525  0.572
```

G-DINA の EM は 2000 回を超える繰り返しが必要でしたが、VB はずっと少ない回数で収束します。一方、A4 と A5 の習得率は EM とかなり違います。[第 6 章](./06-reduced-models)・[第 7 章](./07-em-by-hand)で見たとおり、この Q 行列と G-DINA の組み合わせでは A4 の分類がほぼ 1 項目に頼っていて、尤度の山が平らです。[第 7 章](./07-em-by-hand)の多重スタートで見つかった、対数尤度がわずかに高い別の解（A4 が 0.44、A5 が 0.51）に近い値です。推定法を変えると別の山に行き着くのは、データがそこを決めていないことの表れです。

## 受検者が少ないとき

VB の利点が最もはっきりするのは、受検者が少ないときです。[第 4 章](./04-dina-dino)と同じ 15 項目・3 アトリビュートの DINA から 100 人のデータを 30 回生成し、DINA と G-DINA のそれぞれを EM と VB で推定します。項目×クラスの正答確率の RMSE、境界（0.002 未満か 0.998 より大）に張りついた確率の数、分類の正解率を比べます。

```python
qs = pd.DataFrame(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
     [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
     [1, 1, 1], [1, 1, 1], [1, 0, 0]],
    columns=["A1", "A2", "A3"],
    index=[f"item{j + 1:02d}" for j in range(15)],
)
true_spec = fx.Model.uniform(fx.DINA(), q_matrix=qs)
weights = 2 ** np.arange(qs.shape[1] - 1, -1, -1)      # パタン "A1A2A3" を数え上げ順の番号に

rows = []
for rep in range(30):
    sim = fx.simulate(true_spec, n_persons=100, guessing=0.2, slip=0.1, seed=rep)
    true_class = sim.attributes.to_numpy() @ weights
    for model_name, item_model in [("DINA", fx.DINA()), ("G-DINA", fx.GDINA())]:
        spec_s = fx.Model.uniform(item_model, q_matrix=qs)
        for method_name, method in [("EM", fx.EM(max_iter=5000)), ("VB", fx.VB())]:
            r = fx.fit(spec_s, sim.responses, method=method, se=None)
            p = r.item_class_probs
            rows.append({
                "model": model_name, "method": method_name,
                "RMSE": np.sqrt(((p - sim.item_class_probs) ** 2).mean()),
                "on boundary": ((p < 0.002) | (p > 0.998)).sum(),
                "accuracy": (r.posterior.argmax(axis=1) == true_class).mean(),
            })
pd.DataFrame(rows).groupby(["model", "method"]).mean()
```

```text:出力
                RMSE  on boundary  accuracy
model  method                              
DINA   EM      0.059        3.933     0.839
       VB      0.057        0.000     0.839
G-DINA EM      0.094        9.300     0.807
       VB      0.081        0.000     0.820
```

DINA では、EM と VB の差は小さく、違いは境界に張りつく確率がなくなることくらいです。パラメタの多い G-DINA では、VB のほうが RMSE が小さく、分類の正解率も少し高くなります。100 人で 8 クラスの G-DINA は、パタンによってはほとんど人がいないので、最尤推定では 0 や 1 に飛んでしまう確率を、事前分布がなだらかに抑えます。小標本での推定精度については、佐宗ら (2024) が推定法の違いに着目して詳しく調べています。

## 事前分布を変える

### クラスの割合: 集中度

`VB(class_prior=fx.DirichletPrior(c))` で、クラスの割合の事前分布の集中度 $c$ を変えられます。$c<1$ にすると、データに支持されないクラスの割合が 0 のほうへ縮みます。[第 4 章](./04-dina-dino)で見た、DINA で区別できないクラスがどうなるか見ます。

```python
classes = {}
for c in [1.0, 0.1]:
    r = fx.fit(spec, y, method=fx.VB(class_prior=fx.DirichletPrior(c)))
    classes[f"c={c}"] = r.classes.set_index("pattern")["proportion"]
    print(f"c={c}: ELBO {r.elbo:.1f}, classes below 0.005: {(r.class_probs < 0.005).sum()}")
groups = ["00000", "00001", "00010", "00100", "00101", "00110", "00011", "00111", "10000", "10010"]
pd.DataFrame(classes).loc[groups]
```

```text:出力
c=1.0: ELBO -12429.9, classes below 0.005: 9
c=0.1: ELBO -12407.7, classes below 0.005: 18
         c=1.0      c=0.1
pattern                  
00000    0.040  5.123e-02
00001    0.040  5.123e-02
00010    0.040  5.123e-02
00100    0.040  5.123e-02
00101    0.040  5.123e-02
00110    0.040  5.123e-02
00011    0.012  9.109e-05
00111    0.012  9.109e-05
10000    0.013  9.109e-05
10010    0.013  9.109e-05
```

区別できないクラスの組（`00000` から `00110` の 6 つ、`00011` と `00111`、`10000` と `10010`）は、どちらの $c$ でも組の中で同じ割合になります。データから区別できないので、事前分布が対称なら割合も対称に分かれます。$c=0.1$ では、`00011` の組と `10000` の組がほぼ 0 になり、割合の小さいクラスが 9 個から 18 個に増えました。事前分布の選び方ひとつで、どのクラスが「いる」ことになるかが変わります。$c<1$ はアトリビュート階層構造（[第 15 章](./15-structural-models)）を探る手がかりになりますが、結果は事前分布に強く依存するので、慎重に扱います。

### 正答確率: ベータ分布

`VB(item_prior=fx.BetaPrior(a, b))` で正答確率の事前分布を変えられます。ただし flexpydcm 0.1.1 では、この事前分布は**すべての項目・すべての縮約パタンの正答確率に共通**です。DINA で「当て推量 $g_j$ は小さく、習得者の正答確率 $1-s_j$ は大きい」という、パタンごとに違う事前分布は置けません。たとえば $\mathrm{Beta}(2,8)$（平均 0.2）にすると、当て推量だけでなく習得者の正答確率も下に引っぱられます。

```python
r_beta = fx.fit(spec, y, method=fx.VB(item_prior=fx.BetaPrior(2, 8)))
pd.DataFrame({
    "item": pv["item"], "param": pv["param"],
    "Beta(1,1)": pv["mean"], "Beta(2,8)": r_beta.parameters["mean"],
}).head(6)
```

```text:出力
       item      param  Beta(1,1)  Beta(2,8)
0   R040Q02  intercept      0.414      0.396
1   R040Q02      A1:A3      0.353      0.357
2  R040Q03A  intercept      0.253      0.240
3  R040Q03A   A1:A3:A4      0.504      0.487
4  R040Q03B  intercept      0.059      0.056
5  R040Q03B      A4:A5      0.477      0.455
```

1095 人いれば事前分布の影響は小さく、どのパラメタも 0.02 ほどしか動きません。

## 使えないもの

flexpydcm 0.1.1 の `VB` には次の制約があります。どれも、閉じた式の更新ができる範囲に限っているためです。

- 項目モデル: `GDINA`（恒等リンク）、`DINA`、`DINO` と、MC-DINA（[第 17 章](./17-beyond)）だけ。ACDM・LLM・RRUM・ロジットリンクの G-DINA は使えません。
- 構造モデル: 飽和モデルだけ。高次モデルや対数線形モデル（[第 15 章](./15-structural-models)）とは組み合わせられません。
- 標準誤差の代わりに事後標準偏差を返します。AIC・BIC は計算されず、ELBO は異なるモデルの比較に使える量ではありません（周辺尤度そのものではなく下限です）。
- 正答確率の事前分布はすべての確率に共通です（前の節）。

制約に当たると `SpecificationError` になります。

```python
try:
    fx.fit(fx.Model.uniform(fx.ACDM(), q_matrix=q), y, method=fx.VB())
except fx.errors.SpecificationError as e:
    print("SpecificationError:", e)
```

```text:出力
SpecificationError: VB supports GDINA, DINA and DINO items and MC-DINA models only, got ACDM.
```

## まとめ

- ベイズ推定は点推定（最尤推定）ではなく事後分布を求める。MCMC が大量の乱数標本で数値近似するのに対し、VB は扱いやすい分布への最適化で事後分布を近似する。
- VB は事後分布を $q(\boldsymbol{Z})q(\boldsymbol{\theta})q(\boldsymbol{\pi})$ で近似し、ELBO を座標ごとに最大化する。解析的に解けるようにモデルと共役な事前分布を選ぶことで各ステップが閉じた式になり、EM と同じくらい速い。
- 飽和 DCM の VB は、クラスを one-hot ベクトル $\mathbf{z}_i$、項目ごとの縮約を 0/1 の行列 $\mathbf{G}_j$ で書く。尤度がベルヌーイ分布の混合になり、ベータ分布・ディリクレ分布が共役になる。推定するのは EM と同じ縮約パタンごとの正答確率で、期待度数 $R_{jh^*}$・$I_{jh^*}$ も共通。
- 正答確率が境界に張りつかず、データが決めていないところは大きな事後標準偏差として現れる。
- 受検者が少なく、パラメタの多いモデル（G-DINA）で特に役立つ。
- 事後標準偏差は小さめに出やすい。クラスの割合の集中度は結果を大きく変えうる。
- flexpydcm 0.1.1 の VB は G-DINA（恒等リンク）・DINA・DINO・MC-DINA と飽和モデルに限られ、正答確率の事前分布は全確率で共通。

## 参考文献

- Blei, D. M., Kucukelbir, A., & McAuliffe, J. D. (2017). Variational inference: A review for statisticians. *Journal of the American Statistical Association*, 112(518), 859–877.
- de la Torre, J. (2011). The generalized DINA model framework. *Psychometrika*, 76(2), 179–199.
- Yamaguchi, K., & Okada, K. (2020a). Variational Bayes inference for the DINA model. *Journal of Educational and Behavioral Statistics*, 45(5), 569–597. https://doi.org/10.3102/1076998620911934
- Yamaguchi, K., & Okada, K. (2020b). Variational Bayes inference algorithm for the saturated diagnostic classification model. *Psychometrika*, 85(4), 973–995. https://doi.org/10.1007/s11336-020-09739-w
- 佐宗駿・岡元紀・宇佐美慧 (2024). 小サンプルサイズ下での認知診断モデルの推定精度の検討——モデルの誤設定の影響と推定法の違いに着目して——. 統計数理, 72(1), 121–146.
