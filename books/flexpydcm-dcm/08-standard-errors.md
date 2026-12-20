---
title: "標準誤差"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1UeRS7za6LkEw-yVbDTsvTI3iZLfpRk4e)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

推定値を報告する際は、その精度も報告した方が良いです。この章では、DCM の項目パラメタの標準誤差を求める 3 つの方法（観測情報量・OPG・サンドイッチ）と、flexpydcm がそれを自動微分で計算する仕組みを見ます。標準誤差が本当に推定値のばらつきを表しているかをシミュレーションで確かめ、境界にある推定値で標準誤差が出ない理由も扱います。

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

import numpy as np
import pandas as pd
import rdata
import flexpydcm as fx

pd.set_option("display.precision", 4)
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

## 3 つの標準誤差

パラメタをまとめて $\boldsymbol{\theta}$、受検者 $i$ の対数尤度を $\ell_i(\boldsymbol{\theta})=\log P(\boldsymbol{x}_i)$ と書きます。最尤推定量 $\hat{\boldsymbol{\theta}}$ の共分散行列の推定には、次の 3 つがよく使われます。

**観測情報量**（ヘッセ行列）: 対数尤度の 2 階微分の符号を変えたもの

$$
\mathbf{H}=-\sum_{i=1}^{N}\frac{\partial^2\ell_i}{\partial\boldsymbol{\theta}\,\partial\boldsymbol{\theta}^\top}\Bigg|_{\hat{\boldsymbol{\theta}}},\qquad
\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\theta}})=\mathbf{H}^{-1}
$$

**OPG**（outer product of gradients）: 受検者ごとのスコア（1 階微分）の外積の和

$$
\mathbf{B}=\sum_{i=1}^{N}\frac{\partial\ell_i}{\partial\boldsymbol{\theta}}\frac{\partial\ell_i}{\partial\boldsymbol{\theta}^\top}\Bigg|_{\hat{\boldsymbol{\theta}}},\qquad
\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\theta}})=\mathbf{B}^{-1}
$$

**サンドイッチ**: 両方を組み合わせたもの

$$
\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\theta}})=\mathbf{H}^{-1}\mathbf{B}\mathbf{H}^{-1}
$$

式の右端にある $\big|_{\hat{\boldsymbol{\theta}}}$ は「微分した式に最尤推定値 $\boldsymbol{\theta}=\hat{\boldsymbol{\theta}}$ を代入して評価する」という意味の記号です。また $\boldsymbol{\theta}$ は全パラメタをまとめたベクトルなので、$\frac{\partial^2\ell_i}{\partial\boldsymbol{\theta}\,\partial\boldsymbol{\theta}^\top}$ はすべてのパラメタのペアについての 2 階偏微分を並べた行列になります（対角成分が各パラメタの 2 階微分、非対角成分が 2 つのパラメタによる交差 2 階微分）。標準誤差は、こうして求めた共分散行列 $\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\theta}})$ の対角成分（各パラメタの分散）の平方根です。

直感的には、観測情報量 $\mathbf{H}$ は対数尤度の山の頂上（$\hat{\boldsymbol{\theta}}$）における「曲がり具合（尖り具合）」を表しています。頂上が鋭く尖っている（$\mathbf{H}$ が大きい）ほど、パラメタが少しずれただけで尤度が大きく落ちるため推定は確からしく、逆行列 $\mathbf{H}^{-1}$ から得られる標準誤差は小さくなります。逆に、山がなだらか（$\mathbf{H}$ が小さい）ほど推定値は揺れやすく、標準誤差は大きくなります。一方、$\mathbf{B}$ は頂上における受検者ごとの勾配（1 階微分）のばらつきを足し合わせたものです。

モデルが正しければ $\mathbf{H}$ と $\mathbf{B}$ は同じものの推定量で、3 つはほぼ一致します。モデルが正しくないとき、サンドイッチは推定量のばらつきを正しく表す（頑健な）推定になります。R の GDINA パッケージは、Wald 検定の既定に OPG を使っています。

DCM の対数尤度は[第 3 章](./03-general-form)の式で書けるので、2 階微分を手で導くこともできますが、構造モデルや項目モデルが変わるたびに式を書き直すのは大変です。flexpydcm は、周辺対数尤度を JAX で書き、**自動微分**で $\mathbf{H}$ と受検者ごとのスコアを計算します。モデルの形にかかわらず、同じ仕組みで 3 つの標準誤差が求まります。

## PISA 読解の DINA で比べる

`fit` の `se` で方法を選びます（既定は `"hessian"`）。

```python
spec = fx.Model.uniform(fx.DINA(), q_matrix=q)
fits = {m: fx.fit(spec, y, se=m) for m in ["hessian", "opg", "sandwich"]}
table = fits["hessian"].parameters[["item", "param", "estimate"]].copy()
for m, r in fits.items():
    table[f"se ({m})"] = r.parameters["se"].to_numpy()
table.head(8)
```

```text:出力
IdentificationWarning: The standard errors of 9 of 71 free parameters cannot be computed: the information matrix is not positive definite there (log(00000/11111), log(00001/11111), log(00010/11111), log(00100/11111), log(00101/11111) and 4 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 1 of 71 free parameters cannot be computed: the information matrix is not positive definite there (log(10011/11111)). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
       item      param  estimate  se (hessian)  se (opg)  se (sandwich)
0   R040Q02  intercept    0.4132        0.0248    0.0263         0.0278
1   R040Q02      A1:A3    0.3548        0.0318    0.0335         0.0339
2  R040Q03A  intercept    0.2498        0.0227    0.0239         0.0259
3  R040Q03A   A1:A3:A4    0.5049        0.0320    0.0334         0.0349
4  R040Q03B  intercept    0.0753        0.0343    0.0338         0.0394
5  R040Q03B      A4:A5    0.4581        0.0438    0.0435         0.0506
6   R040Q04  intercept    0.5294        0.0242    0.0257         0.0292
7   R040Q04   A2:A3:A4    0.4092        0.0273    0.0295         0.0308
```

警告は、一部のクラスの割合の標準誤差が計算できないことを知らせています（この章の後半で扱います）。項目パラメタの標準誤差を比べると、3 つは近い値ですが、サンドイッチがやや大きめです。全パラメタで比を見ます。

```python
(table[["se (opg)", "se (sandwich)"]].div(table["se (hessian)"], axis=0)).describe().loc[["mean", "min", "max"]]
```

```text:出力
      se (opg)  se (sandwich)
mean    1.2766         1.0687
min     0.9744         0.8540
max     3.8784         1.2080
```

サンドイッチの標準誤差はヘッセ行列のものより平均して 7% ほど大きくなっています。OPG は平均こそ 1.28 倍ですが、最大で 3.9 倍とばらつきが大きく、一部のパラメタで大きく外れます。OPG は 1 次の微分だけで計算できる手軽さの代わりに、標本によっては不安定になりがちです。

サンドイッチとヘッセ行列の標準誤差は、モデルが正しくないとずれていきます。[第 6 章](./06-reduced-models)で見たように、PISA には DINA よりずっとよく当てはまるモデルがあるので、DINA の仮定どおりの標準誤差（ヘッセ行列）は、精度を少し楽観的に見積もっている可能性があります。

## 共分散行列を使う

`res.vcov` は推定したすべての自由なパラメタの共分散行列で、行と列の並びは `res.free_parameters` のとおりです。

```python
res = fits["hessian"]
print(res.vcov.shape)
res.free_parameters.head(6)
```

```text:出力
(71, 71)
  block      item      param  estimate
0  item   R040Q02  intercept    0.4132
1  item   R040Q02      A1:A3    0.3548
2  item  R040Q03A  intercept    0.2498
3  item  R040Q03A   A1:A3:A4    0.5049
4  item  R040Q03B  intercept    0.0753
5  item  R040Q03B      A4:A5    0.4581
```

項目パラメタ 40 個（20 項目 × 2）と、構造パラメタ 31 個の合わせて 71 個です。

共分散行列があれば、パラメタの関数の標準誤差も求められます（デルタ法）。flexpydcm の DINA は切片 $\delta_{j0}=g_j$ と係数 $\delta_{j1}=1-s_j-g_j$ を推定するので、スリップ $s_j=1-\delta_{j0}-\delta_{j1}$ の標準誤差は

$$
\operatorname{Var}(\hat s_j)=\operatorname{Var}(\hat\delta_{j0})+\operatorname{Var}(\hat\delta_{j1})+2\operatorname{Cov}(\hat\delta_{j0},\hat\delta_{j1})
$$

から計算します。

```python
fp = res.free_parameters.reset_index(drop=True)
rows = []
for item in q.index[:5]:
    idx = fp.index[(fp["block"] == "item") & (fp["item"] == item)].to_numpy()
    a = np.array([-1.0, -1.0])                    # s = 1 - d0 - d1
    est = 1 - fp.loc[idx, "estimate"].sum()
    se = np.sqrt(a @ res.vcov[np.ix_(idx, idx)] @ a)
    rows.append({"item": item, "slip": est, "se(slip)": se})
pd.DataFrame(rows)
```

```text:出力
       item    slip  se(slip)
0   R040Q02  0.2320    0.0184
1  R040Q03A  0.2453    0.0217
2  R040Q03B  0.4667    0.0241
3   R040Q04  0.0614    0.0123
4   R040Q06  0.2284    0.0192
```

## 標準誤差は本当にばらつきを表しているか

標準誤差は「同じ条件でデータを取り直したら、推定値がどれくらいばらつくか」の推定です。生成データで実際に取り直して確かめます。[第 4 章](./04-dina-dino)と同じ 15 項目・3 アトリビュートの DINA で、1000 人のデータを 50 回生成し、推定値の標準偏差（本当のばらつき）と、標準誤差の平均を比べます。

```python
qs = pd.DataFrame(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
     [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
     [1, 1, 1], [1, 1, 1], [1, 0, 0]],
    columns=["A1", "A2", "A3"],
    index=[f"item{j + 1:02d}" for j in range(15)],
)
spec_s = fx.Model.uniform(fx.DINA(), q_matrix=qs)
est, ses = [], []
for rep in range(50):
    sim = fx.simulate(spec_s, n_persons=1000, guessing=0.2, slip=0.1, seed=rep)
    r = fx.fit(spec_s, sim.responses, se="hessian")
    est.append(r.parameters["estimate"].to_numpy())
    ses.append(r.parameters["se"].to_numpy())
est, ses = np.array(est), np.array(ses)
check = r.parameters[["item", "param"]].copy()
check["SD of estimates"] = est.std(axis=0, ddof=1)
check["mean SE"] = ses.mean(axis=0)
check.head(6)
```

```text:出力
     item      param  SD of estimates  mean SE
0  item01  intercept           0.0216   0.0200
1  item01         A1           0.0306   0.0257
2  item02  intercept           0.0218   0.0216
3  item02         A2           0.0263   0.0280
4  item03  intercept           0.0230   0.0215
5  item03         A3           0.0272   0.0283
```

```python
ratio = check["mean SE"] / check["SD of estimates"]
print(f"mean SE / SD of estimates: mean {ratio.mean():.2f}, range {ratio.min():.2f}-{ratio.max():.2f}")
```

```text:出力
mean SE / SD of estimates: mean 1.02, range 0.84-1.31
```

標準誤差の平均と推定値の標準偏差の比は、平均して 1 に近くなっています。50 回の繰り返しでは標準偏差そのものにも 1 割ほどの揺れがあるので、項目ごとの比が 0.84〜1.31 の範囲に散らばるのは自然です。モデルが正しく、受検者が十分いれば、標準誤差は推定値のばらつきをよく表します。

## 境界にある推定値

[第 1 章](./01-from-irt-to-dcm)と同じ G-DINA を PISA 読解に当てはめると、標準誤差が `NaN` になるパラメタが出ます。

```python
res_g = fx.fit(fx.Model.uniform(fx.GDINA(), q_matrix=q), y, method=fx.EM(max_iter=5000))
pg = res_g.parameters
print(pg["se"].isna().sum(), "of", len(pg), "standard errors are NaN")
pg[pg["se"].isna()]
```

```text:出力
8 of 92 standard errors are NaN
IdentificationWarning: The standard errors of 14 of 123 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: A4, R040Q03A: A1:A4, R040Q03A: A3:A4, R040Q03A: A1:A3:A4, R040Q03B: A5 and 9 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
        item     param    estimate  se
7   R040Q03A        A4 -8.2481e-02 NaN
9   R040Q03A     A1:A4  3.7521e-01 NaN
10  R040Q03A     A3:A4  1.5544e-01 NaN
11  R040Q03A  A1:A3:A4 -1.7105e-01 NaN
14  R040Q03B        A5 -5.7644e-16 NaN
54   R110Q01        A2 -5.0033e-01 NaN
58   R110Q01     A2:A5 -2.1483e-01 NaN
59   R110Q01  A1:A2:A5  3.4873e-01 NaN
```

`NaN` は 3 項目に集まっています。どの項目にも、正答確率が下限（0.0001）に張りついた縮約パタンがあります。`item_probabilities` で確かめます。

```python
ip = res_g.item_probabilities
ip[ip["probability"] < 0.001]
```

```text:出力
        item pattern  probability
5   R040Q03A     001       0.0001
12  R040Q03B      00       0.0001
13  R040Q03B      01       0.0001
17   R040Q04     001       0.0001
54   R110Q01     010       0.0001
55   R110Q01     011       0.0001
```

R040Q03A のパタン `001` は[第 7 章](./07-em-by-hand)で見たとおりです。境界にある推定値では、対数尤度がその方向にまだ上っている途中の状態で止まっているので、山の頂上の曲がり具合から精度を測るという標準誤差の前提が成り立ちません。flexpydcm は計算した分散が 0 以下になったパラメタの標準誤差を `NaN` として返し、`IdentificationWarning` で知らせます。境界の近くではこの警告が発生しやすい傾向があります。警告の 14 個には、`parameters` の 8 個のほかに、クラスの割合のパラメタも含まれます。ただし R040Q04 のように、境界に張りついたパタンがあっても標準誤差が計算できてしまう項目もあります。数値が出ているからといって安心はできません。

:::message
標準誤差が `NaN` のパラメタがあるときは、推定値そのものも疑ってください。多くの場合、そのパラメタはデータから決まっておらず、下位モデルや単調性制約で減らすべきパラメタです。
:::

## まとめ

- 標準誤差には観測情報量（ヘッセ行列）・OPG・サンドイッチの 3 つがあり、`fit(..., se=...)` で選ぶ。モデルが正しくない恐れがあるときはサンドイッチが頑健。
- flexpydcm は周辺対数尤度を自動微分して、どのモデルでも同じ仕組みで標準誤差を求める。
- `res.vcov` と `res.free_parameters` で、パラメタの関数の標準誤差をデルタ法で計算できる。
- モデルが正しければ、標準誤差は推定値のばらつきをよく表す。境界にある推定値では標準誤差が `NaN` になることがあり、数値が出ても信用しにくい。
