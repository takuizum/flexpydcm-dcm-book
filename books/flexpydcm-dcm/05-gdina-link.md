---
title: "G-DINA とリンク関数"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1WbcPIubThkSdVQeiVjrPVhqPRsg84Y7I)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

DINA は「全部できるか、そうでないか」の 2 段階しか区別しません。この章の **G-DINA**（generalized DINA; de la Torre, 2011）は、要求するアトリビュートの習得の組み合わせごとに、正答確率を自由に決めるモデルです。主効果と交互作用という（線形モデルに親しんでいる人からすると）見慣れた形で書け、リンク関数を変えると LCDM などの別の名前のモデルになります。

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

## 縮約アトリビュートベクトルと縮約パタン

項目 $j$ が要求するアトリビュートの数を $K_j^*$ とします。項目 $j$ の正答確率は、要求するアトリビュートの習得状況だけで決まるので、$2^K$ 個のパタンを、要求するアトリビュートだけに注目した $2^{K_j^*}$ 個のパタンにまとめられます。要求するアトリビュートだけを取り出したベクトルが**縮約アトリビュートベクトル**（reduced attribute vector）$\boldsymbol{\alpha}_{lj}^*$ で、その値が**縮約アトリビュートパタン**（reduced attribute pattern、略して縮約パタン）です（[第 0 章](./00-introduction)）。

たとえば R040Q02 は A1 と A3 を要求するので、$K_j^*=2$ で、縮約パタンは `00`・`01`・`10`・`11`（左が A1、右が A3）の 4 つです。A2・A4・A5 の習得状況が違う 8 パタンずつが、それぞれ同じ縮約パタンにまとめられます。

## G-DINA の式

G-DINA は、各縮約パタンの正答確率を、主効果と交互作用の和で表します。$K_j^*=2$ なら

$$
P(X_j=1\mid\boldsymbol{\alpha}_{lj}^*)=\delta_{j0}+\delta_{j1}\alpha_{l1}+\delta_{j2}\alpha_{l2}+\delta_{j12}\alpha_{l1}\alpha_{l2}
$$

です。一般には

$$
P(X_j=1\mid\boldsymbol{\alpha}_{lj}^*)=\delta_{j0}+\sum_{k=1}^{K_j^*}\delta_{jk}\alpha_{lk}+\sum_{k<k'}\delta_{jkk'}\alpha_{lk}\alpha_{lk'}+\cdots+\delta_{j12\cdots K_j^*}\prod_{k=1}^{K_j^*}\alpha_{lk}
$$

で、項目ごとのパラメタは $2^{K_j^*}$ 個あります。縮約パタンの数と同じなので、G-DINA は縮約パタンごとの正答確率を何の制約もなく推定するモデル（項目ごとの飽和モデル）だといえます。

パラメタの意味は次のとおりです。

- $\delta_{j0}$（切片）: 要求するアトリビュートを何も習得していないときの正答確率。
- $\delta_{jk}$（主効果）: アトリビュート $k$ だけを習得したときの、正答確率の増え方。
- $\delta_{jkk'}$（交互作用）: $k$ と $k'$ の両方を習得したときに、主効果の和を超えて上乗せされる分。

DINA は、切片と最高次の交互作用 $\delta_{j12\cdots K_j^*}$ 以外をすべて 0 にした G-DINA です。[第 4 章](./04-dina-dino)の flexpydcm の推定結果から当て推量とスリップのパラメタを取り出す際に、G-DINA の特殊な場合として推定結果が保存されていましたが、それはこのような関係が成り立つからです。

## PISA 読解に G-DINA を当てはめる

[第 1 章](./01-from-irt-to-dcm)と同じく、反復の上限を増やして推定します。

```python
spec = fx.Model.uniform(fx.GDINA(), q_matrix=q)
res = fx.fit(spec, y, method=fx.EM(max_iter=5000))
print(res.loglik, res.n_params, res.converged)
```

```text:出力
-11945.354720192758 123 True
IdentificationWarning: The standard errors of 14 of 123 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: A4, R040Q03A: A1:A4, R040Q03A: A3:A4, R040Q03A: A1:A3:A4, R040Q03B: A5 and 9 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
```

警告は[第 1 章](./01-from-irt-to-dcm)と同じもので、[第 8 章](./08-standard-errors)で扱います。

R040Q02 のパラメタと、縮約パタンごとの正答確率を見ます。

```python
p = res.parameters
p[p["item"] == "R040Q02"]
```

```text:出力
      item      param  estimate     se
0  R040Q02  intercept     0.198  0.038
1  R040Q02         A1     0.290  0.060
2  R040Q02         A3     0.603  0.065
3  R040Q02      A1:A3    -0.286  0.083
```

```python
ip = res.item_probabilities
ip[ip["item"] == "R040Q02"]
```

```text:出力
      item pattern  probability
0  R040Q02      00        0.198
1  R040Q02      01        0.801
2  R040Q02      10        0.488
3  R040Q02      11        0.805
```

縮約パタン `00` の正答確率 0.198 が切片です。`10`（A1 だけ）は 0.198 + 0.290、`01`（A3 だけ）は 0.198 + 0.603、`11`（両方）は 4 つすべての和です。交互作用が −0.286 と負なので、両方を習得しても A3 だけのときとほとんど変わりません。この項目では A3 を習得していれば A1 は習得していなくてもこの項目に正答できる可能性は高い、と解釈できそうです。つまり、DINA の「両方そろって初めて正答しやすくなる」という仮定とは合いません。

いくつかの項目の縮約パタンごとの正答確率を図にします。

```python
items = ["R040Q02", "R077Q02", "R088Q01", "R216Q02"]
fig, axes = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
for ax, item in zip(axes, items):
    d = ip[ip["item"] == item]
    ax.bar(d["pattern"], d["probability"])
    req = "+".join(q.columns[q.loc[item] == 1])
    ax.set_title(f"{item} ({req})")
    ax.set_ylim(0, 1)
    ax.set_xlabel("reduced attribute pattern")
axes[0].set_ylabel("P(correct)")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/05-gdina-link-1.png)

項目によって形がずいぶん違います。両方そろって初めて上がる DINA 型の項目もあれば、どちらか一方で十分上がる項目、それぞれが少しずつ足し合わさる項目もあります。G-DINA はこの違いをすべて許すので、項目ごとにどの形に近いかを調べられます（[第 6 章](./06-reduced-models)、[第 11 章](./11-model-comparison)）。

## リンク関数

G-DINA の右辺の和を $\eta$ と書くと、ここまでの式は $P=\eta$ でした。一般化線形モデルと同じように、$P$ を変換してから主効果と交互作用の和で表すこともできます。この変換を**リンク関数**と呼びます。

| リンク | 式 | 別名・特徴 |
|---|---|---|
| identity | $P=\eta$ | G-DINA。パラメタが確率の差として読める |
| logit | $\log\dfrac{P}{1-P}=\eta$ | LCDM（Henson et al., 2009）。主効果がオッズ比の対数 |
| log | $\log P=\eta$ | 主効果が確率の比の対数 |

対数線形認知診断モデル（LCDM）は、logit リンクの G-DINA と同じモデルです。

大事なのは、**飽和 G-DINA ではリンク関数を変えても当てはまりは変わらない**ことです。縮約パタンごとの正答確率は $2^{K_j^*}$ 個とも自由なので、どんな単調な変換をかけても、同じ確率の組を表せます。変わるのはパラメタの尺度だけです。3 つのリンクで推定して確かめます。

```python
fits = {}
for link in ["identity", "logit", "log"]:
    fits[link] = fx.fit(fx.Model.uniform(fx.GDINA(link=link), q_matrix=q), y,
                        method=fx.EM(max_iter=5000), se=None)
    print(f"{link:8s} loglik = {fits[link].loglik:.4f}  params = {fits[link].n_params}")
```

```text:出力
identity loglik = -11945.3547  params = 123
logit    loglik = -11945.3547  params = 123
log      loglik = -11945.3548  params = 123
```

対数尤度は小数第 3 位まで一致し、パラメタ数も同じです（わずかな差は収束の判定の誤差です）。R040Q02 のパラメタを並べると、尺度が違うことが分かります。

```python
pd.DataFrame({
    link: fits[link].parameters.query("item == 'R040Q02'").set_index("param")["estimate"]
    for link in fits
})
```

```text:出力
           identity  logit    log
param                            
intercept     0.198 -1.400 -1.620
A1            0.290  1.351  0.902
A3            0.603  2.791  1.398
A1:A3        -0.286 -1.325 -0.897
```

縮約パタンごとの正答確率は、どのリンクでも同じです。

```python
pd.DataFrame({
    link: fits[link].item_probabilities.query("item == 'R040Q02'").set_index("pattern")["probability"]
    for link in fits
})
```

```text:出力
         identity  logit    log
pattern                        
00          0.198  0.198  0.198
01          0.801  0.801  0.801
10          0.488  0.488  0.488
11          0.805  0.805  0.805
```

リンク関数の違いはパラメタに制約を置いた際にモデルの解釈性として現れます。たとえば「交互作用を 0 にする」=「主効果のみを推定する」という制約は、習得するアトリビュートの個数が増えるにつれて、identity では「確率が足し算で増える」、logit では「オッズが掛け算で増える」、log では「確率が掛け算で増える」という、別々のモデルになります。このことは次の章の下位モデルで詳しく見ていきます。

## まとめ

- G-DINA は縮約パタンごとの正答確率を、切片・主効果・交互作用の和で表す、項目ごとの飽和モデル。
- DINA は、切片と最高次の交互作用だけを残した G-DINA。
- リンク関数（identity・logit・log）を変えても、飽和 G-DINA の当てはまりは同じで、パラメタの尺度だけが変わる。logit リンクのものが LCDM。
- 交互作用を落とすなどの制約を置くと、リンク関数ごとに別のモデルになる。

:::message
関連するチュートリアル: 「チュートリアル 1: 項目モデルの選択」。
:::

## 参考文献

- de la Torre, J. (2011). The generalized DINA model framework. *Psychometrika*, 76(2), 179–199.
- Henson, R. A., Templin, J. L., & Willse, J. T. (2009). Defining a family of cognitive diagnosis models using log-linear models with latent variables. *Psychometrika*, 74(2), 191–210.
