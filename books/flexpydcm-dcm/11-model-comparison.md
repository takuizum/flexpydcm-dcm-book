---
title: "モデルの比較"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1z8lVbEL0PS-VbqjghJ0KoNKSNlSDhAWz)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

[第 6 章](./06-reduced-models)では、PISA 読解に 6 つの項目モデルを当てはめ、AIC・BIC で LLM を選びました。この章では、モデル比較の方法をもう少し丁寧に見ます。テスト全体のモデルを比べる情報量規準と尤度比検定、そして項目ごとに G-DINA を下位モデルに置き換えられるかを調べる Wald 検定と尤度比検定です。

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


```python
models = {"DINA": fx.DINA(), "ACDM": fx.ACDM(), "LLM": fx.LLM(), "GDINA": fx.GDINA()}
fits = {
    name: fx.fit(fx.Model.uniform(m, q_matrix=q), y, method=fx.EM(max_iter=5000))
    for name, m in models.items()
}
```

```text:出力
IdentificationWarning: The standard errors of 9 of 71 free parameters cannot be computed: the information matrix is not positive definite there (log(00000/11111), log(00001/11111), log(00010/11111), log(00100/11111), log(00101/11111) and 4 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 7 of 93 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03B: A5, R088Q07: intercept, R088Q07: A5, log(00000/11111), log(00111/11111) and 2 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 14 of 123 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: A4, R040Q03A: A1:A4, R040Q03A: A3:A4, R040Q03A: A1:A3:A4, R040Q03B: A5 and 9 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
```

警告は、標準誤差が計算できないパラメタがあることを知らせるものです（[第 8 章](./08-standard-errors)）。この章の情報量規準と尤度比検定は対数尤度だけを使うので、影響を受けません。

## テスト全体の比較

まず、テスト全体のすべての項目に同じモデルを当てはめる前提で、モデルどうしを比べる 2 つの方法を見ます。

### 情報量規準（AIC・BIC）

パラメタ数 $p$、受検者数 $N$、最大対数尤度 $\hat\ell$ のとき、

$$
\mathrm{AIC}=-2\hat\ell+2p,\qquad \mathrm{BIC}=-2\hat\ell+p\log N
$$

です。データへの当てはまりを表す $-2\hat\ell$ に、パラメタ数への罰則を足した指標で、どちらも小さいほど良いモデルです。BIC はパラメタ 1 個あたりの罰則が $\log 1095\approx 7.0$ で、AIC の 2 より重いので、パラメタの少ないモデルを選びやすくなります。

```python
pd.DataFrame({
    name: {"loglik": r.loglik, "n_params": r.n_params, "AIC": r.aic, "BIC": r.bic}
    for name, r in fits.items()
}).T
```

```text:出力
          loglik  n_params        AIC        BIC
DINA  -12222.400      71.0  24586.800  24941.694
ACDM  -12000.237      93.0  24186.475  24651.336
LLM   -11971.942      93.0  24129.884  24594.745
GDINA -11945.355     123.0  24136.709  24751.526
```

AIC では LLM と G-DINA の差は 7 ほどしかなく、BIC では LLM がはっきり選ばれます。どちらの規準でも DINA は大きく劣ります。情報量規準は入れ子になっていないモデルどうし（たとえば ACDM と LLM）も比べられるのが利点です。

### 尤度比検定

モデル A がモデル B の特殊な場合（入れ子）なら、尤度比検定が使えます。DINA・ACDM・LLM は、どれも G-DINA のパラメタに制約をかけたモデルです（[第 5 章](./05-gdina-link)・[第 6 章](./06-reduced-models)）。制約をかけたことで対数尤度がどれだけ下がったかを 2 倍した統計量は、制約が正しければ自由度 $p_{\text{full}}-p_{\text{restricted}}$ の $\chi^2$ 分布に従います。

$$
X^2=2(\hat\ell_{\text{full}}-\hat\ell_{\text{restricted}})\ \sim\ \chi^2_{p_{\text{full}}-p_{\text{restricted}}}
$$

`fx.lr_test(restricted, full)` で計算します。

```python
pd.concat(
    {name: fx.lr_test(fits[name], fits["GDINA"]).loc["full", ["x2", "df", "p"]] for name in ["DINA", "ACDM", "LLM"]},
    axis=1,
).T
```

```text:出力
           x2    df          p
DINA  554.090  52.0  3.934e-85
ACDM  109.765  30.0  5.023e-11
LLM    53.175  30.0  5.674e-03
```

3 つとも 5% 水準で棄却されます。LLM でも $p=0.006$ で、「すべての項目が LLM」という制約はデータと合わない部分があることになります。一方で BIC は LLM を選びました。検定は「制約が厳密に正しいか」を問うので、受検者が多ければ小さなずれでも棄却します。BIC は「どちらのモデルがデータを生んだ可能性が高いか」を、パラメタ数を割り引いて比べます。評価基準が違うので、答えが食い違うことは珍しくありません。

:::message alert
`lr_test` は、2 つのモデルが入れ子かどうかを確かめません。入れ子でないモデル（ACDM と LLM など）に使うと、意味のない値が返ります。また、制約がパラメタを境界に置く場合（クラスの割合を 0 にするなど）には $\chi^2$ 分布が成り立ちません。アトリビュート階層構造の検定（[第 15 章](./15-structural-models)）がこれにあたります。
:::

## 項目ごとの比較

テスト全体を 1 つのモデルにそろえる必要はありません。項目ごとに「G-DINA を下位モデルに置き換えてよいか」を検定できます。方法には、G-DINA を 1 回推定するだけで全項目をまとめて検定できる **Wald 検定** と、1 項目ずつ推定し直して対数尤度を比べる **尤度比検定** の 2 つがあります。

### 項目ごとの Wald 検定

[第 5 章](./05-gdina-link)で見たとおり、飽和モデルである G-DINA は項目 $j$ の縮約パタンごとの正答確率ベクトル $\hat{\boldsymbol{p}}_j$ を制約なしで推定し、リンク関数（identity・logit・log）を変えても $\hat{\boldsymbol{p}}_j$ は変わりません。一方、下位モデルは $\boldsymbol{p}_j$（あるいはリンク関数 $h$ で変換した値）のあいだに特定の等式が成り立つと仮定するモデルです。たとえば 2 つのアトリビュートを要求する項目（$K_j^*=2$、縮約パタンは `00`・`01`・`10`・`11`）なら、各下位モデルの制約は次の等式で表せます。

| 下位モデル | $h(p)$ | 制約の等式 | 制約の数 |
| :--- | :--- | :--- | :---: |
| **DINA** | $p$ | $p_{01}-p_{00}=0$, $p_{10}-p_{00}=0$（`11` 以外はすべて同じ） | 2 |
| **DINO** | $p$ | $p_{10}-p_{01}=0$, $p_{11}-p_{01}=0$（`00` 以外はすべて同じ） | 2 |
| **ACDM** | $p$ | $p_{00}-p_{01}-p_{10}+p_{11}=0$（確率の尺度で交互作用が 0） | 1 |
| **LLM** | $\operatorname{logit}(p)$ | $h(p_{00})-h(p_{01})-h(p_{10})+h(p_{11})=0$（ロジット尺度で交互作用が 0） | 1 |
| **RRUM** | $\log(p)$ | $h(p_{00})-h(p_{01})-h(p_{10})+h(p_{11})=0$（対数尺度で交互作用が 0） | 1 |

ACDM・LLM・RRUM の等式は $(h(p_{11})-h(p_{10}))-(h(p_{01})-h(p_{00}))=0$ を整理したもので、2 つ目のアトリビュートを習得したときの伸び幅が 1 つ目の有無で変わらないこと（交互作用 $\delta_{j12}=0$）を表します。係数を並べた**制約行列** $\mathbf{R}$ を使うと、どの下位モデルの制約も $\mathbf{R}\,h(\boldsymbol{p}_j)=\mathbf{0}$ と統一して書けます。$K_j^*=2$ の例なら

$$
\mathbf{R}_{\text{DINA}}=\begin{pmatrix}-1 & 1 & 0 & 0 \\ -1 & 0 & 1 & 0\end{pmatrix},\qquad
\mathbf{R}_{\text{ACDM}}=\mathbf{R}_{\text{LLM}}=\mathbf{R}_{\text{RRUM}}=\begin{pmatrix}1 & -1 & -1 & 1\end{pmatrix}
$$

です（DINO も同様で、$K_j^*\ge 3$ でも等しくなる確率どうしの差や 2 次以上の交互作用を並べるだけです）。

下位モデルが正しくても、推定値 $\hat{\boldsymbol{p}}_j$ には標本誤差があるため $\mathbf{R}\,h(\hat{\boldsymbol{p}}_j)$ は厳密には $\mathbf{0}$ になりません。このずれが推定のばらつきで説明できる範囲かを、共分散行列で標準化して測るのが **Wald 統計量**です（de la Torre & Lee, 2013; Ma, Iaconangelo & de la Torre, 2016）。

$$
W_j=\bigl(\mathbf{R}\,h(\hat{\boldsymbol{p}}_j)\bigr)^\top\bigl(\mathbf{R}\,\hat{\mathbf{V}}_j\,\mathbf{R}^\top\bigr)^{-1}\bigl(\mathbf{R}\,h(\hat{\boldsymbol{p}}_j)\bigr)\ \sim\ \chi^2_{\mathrm{rank}\,\mathbf{R}}
$$

$\hat{\mathbf{V}}_j$ は $h(\hat{\boldsymbol{p}}_j)$ の共分散行列で、[第 8 章](./08-standard-errors)の `vcov` からデルタ法で求めます。制約が 1 本だけのとき（$K_j^*=2$ の ACDM・LLM・RRUM）は、ずれ $d=\mathbf{R}\,h(\hat{\boldsymbol{p}}_j)$ を標準誤差で割って 2 乗した $(d/\operatorname{SE}(d))^2$（$z$ 検定の 2 乗）にそのまま一致し、制約が複数あるときは成分どうしの相関も込めて行列に一般化した形です。自由度 $\mathrm{rank}\,\mathbf{R}$ は独立な制約の本数（G-DINA とのパラメタ数の差）にあたります。G-DINA を 1 回推定するだけで、すべての項目・すべての下位モデルを検定できるのが利点です。

R の GDINA パッケージは、この検定の共分散行列に OPG（[第 8 章](./08-standard-errors)）を使います。flexpydcm でも `se="opg"` で推定した結果を使います。

```python
res_g = fx.fit(fx.Model.uniform(fx.GDINA(), q_matrix=q), y, method=fx.EM(max_iter=5000), se="opg")
wald = res_g.item_model_tests()
wald.pivot(index="item", columns="model", values="p")
```

```text:出力
IdentificationWarning: The standard errors of 1 of 123 free parameters cannot be computed: the information matrix is not positive definite there (log(11100/11111)). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
FlexpydcmWarning: The Wald statistics are not valid for R040Q03A, R040Q03B, R040Q04, R110Q01: a success probability is at the bound of the EM or the covariance of the item's parameters is not positive semidefinite; x2 and p are NaN. Use test='lr' for these items.
model          ACDM       DINA       DINO    LLM       RRUM
item                                                       
R040Q02   3.519e-04  8.591e-22  2.443e-08  0.004  2.949e-05
R040Q03A        NaN        NaN        NaN    NaN        NaN
R040Q03B        NaN        NaN        NaN    NaN        NaN
R040Q04         NaN        NaN        NaN    NaN        NaN
R040Q06   7.997e-01  1.296e-12  1.307e-18  0.975  1.365e-02
R077Q02   2.366e-01  1.539e-13  2.871e-01  0.425  1.560e-01
R077Q04   2.231e-01  4.780e-04  2.880e-02  0.360  1.731e-01
R077Q06   7.772e-03  7.789e-04  1.289e-16  0.041  2.292e-01
R088Q01   6.836e-01  5.904e-13  8.098e-16  0.608  1.177e-02
R088Q07   9.744e-01  1.244e-10  1.499e-21  0.703  9.582e-02
R110Q01         NaN        NaN        NaN    NaN        NaN
R110Q04   2.641e-01  1.074e-09  1.437e-15  0.004  5.796e-01
R110Q06   9.043e-01  4.455e-05  6.769e-08  0.332  3.849e-01
R216Q02   5.683e-02  5.552e-13  1.025e-26  0.382  3.442e-01
R216Q03T  1.145e-11  1.811e-09  1.295e-78  0.380  7.241e-01
R216Q04   2.218e-03  3.492e-12  6.307e-29  0.359  1.010e-01
R216Q06   4.088e-01  4.523e-31  9.587e-07  0.384  5.575e-01
R236Q01   9.494e-04  4.451e-06  3.848e-26  0.049  5.479e-01
```

1 つのアトリビュートしか測らない R110Q05 と R216Q01 は、下位モデルがすべて同じになるので検定されません。表は $p$ 値で、小さいほど「その下位モデルに置き換えられない」ことを示します。NaN になった 4 項目を除く 14 項目では、DINA はすべてで棄却され、DINO も多くの項目で棄却されます。ACDM・LLM・RRUM は多くの項目で棄却されません。`adj_p` は Holm 法で多重性を調整した $p$ 値です。

警告のとおり、R040Q03A・R040Q03B・R040Q04・R110Q01 の 4 項目は統計量が NaN になっています。既定の `se="hessian"` の結果で検定しても、同じ 4 項目が NaN になります。

```python
wald_h = fits["GDINA"].item_model_tests()
wald_h.loc[wald_h["x2"].isna(), "item"].unique().tolist()
```

```text:出力
FlexpydcmWarning: The Wald statistics are not valid for R040Q03A, R040Q03B, R040Q04, R110Q01: a success probability is at the bound of the EM or the covariance of the item's parameters is not positive semidefinite; x2 and p are NaN. Use test='lr' for these items.
['R040Q03A', 'R040Q03B', 'R040Q04', 'R110Q01']
```

[第 7 章](./07-em-by-hand)・[第 8 章](./08-standard-errors)で見たとおり、これらの項目には正答確率が境界（0 や 1）に張りついたパタンがあります。Wald 検定は、推定値が境界から離れていて、共分散行列 $\hat{\mathbf{V}}_j$ が正定値であること（$\mathbf{R}\,\hat{\mathbf{V}}_j\,\mathbf{R}^\top$ の逆行列が安定して計算できること）を前提にしています。境界ではこの前提が崩れ、共分散の推定法を変えても統計量は当てになりません。そこで flexpydcm は、この条件を満たさない項目の統計量を NaN にして、警告で尤度比検定（`test="lr"`）をすすめます。

### 項目ごとの尤度比検定

`test="lr"` では、注目する 1 項目だけを下位モデルに置き換えてテスト全体を推定し直し、すべて G-DINA のモデルとの尤度比検定を行います（Sorrel et al., 2017）。テスト全体の尤度比検定と同じく対数尤度の差だけを使うため、共分散行列 $\hat{\mathbf{V}}_j$ の逆行列が不要で、確率が境界に近い項目でも安定して判定できます。一方で、項目数 × 下位モデル数だけ推定し直すので時間がかかります。ここでは 3 項目に絞って実行します（1 分ほどかかります）。

```python
lr = res_g.item_model_tests(y, test="lr", items=["R040Q04", "R110Q01", "R216Q03T"])
lr.pivot(index="item", columns="model", values="p")
```

```text:出力
model          ACDM       DINA       DINO    LLM       RRUM
item                                                       
R040Q04   7.188e-08  3.083e-28  1.347e-09  0.061  2.550e-09
R110Q01   3.551e-02  1.072e-12  1.661e-01  0.431  1.370e-02
R216Q03T  8.719e-08  4.026e-09  9.654e-32  0.370  6.780e-01
```

Wald 検定と比べます。

```python
wald[wald["item"].isin(["R040Q04", "R110Q01", "R216Q03T"])].pivot(index="item", columns="model", values="p")
```

```text:出力
model          ACDM       DINA       DINO   LLM   RRUM
item                                                  
R040Q04         NaN        NaN        NaN   NaN    NaN
R110Q01         NaN        NaN        NaN   NaN    NaN
R216Q03T  1.145e-11  1.811e-09  1.295e-78  0.38  0.724
```

R216Q03T では、2 つの検定はよく一致します。R040Q04 と R110Q01 は Wald 検定では判定できませんでしたが、尤度比検定なら判定できます。R040Q04 では LLM が $p=0.06$ で棄却すれすれ、R110Q01 では DINO と LLM が棄却されません。実務では、まず高速な Wald 検定を全項目にかけ、境界付近などで NaN になった項目だけ尤度比検定で補う使い分けが現実的です（Sorrel et al., 2017）。

## 項目ごとにモデルを選ぶ

Wald 検定の結果から、項目ごとにモデルを選んでみます。Ma, Iaconangelo & de la Torre (2016) の手順にならい、5% 水準で棄却されなかった下位モデルのうち、DINA か DINO が残っていればそのうち $p$ の大きいほうを、残っていなければ ACDM・LLM・RRUM のうち $p$ の大きいものを選びます。すべて棄却されたら G-DINA のままにします。

```python
item_models = {"DINA": fx.DINA(), "DINO": fx.DINO(), "ACDM": fx.ACDM(), "LLM": fx.LLM(), "RRUM": fx.RRUM()}
choice = {}
for item, rows in wald.groupby("item"):
    p = rows.set_index("model")["p"]
    kept = p[p > 0.05]
    simple = kept.reindex(["DINA", "DINO"]).dropna()
    if kept.empty:
        choice[item] = "GDINA"
    elif not simple.empty:
        choice[item] = simple.idxmax()
    else:
        choice[item] = kept.idxmax()
pd.Series(choice).value_counts()
```

```text:出力
GDINA    5
RRUM     5
LLM      4
ACDM     3
DINO     1
Name: count, dtype: int64
```

Wald 検定が NaN だった 4 項目は、この規則では G-DINA のままになります。選んだモデルを `Model.from_items` で組み合わせて推定し、テスト全体を 1 つのモデルにそろえた場合と比べます。

```python
spec_mixed = fx.Model.from_items(
    {item: item_models[choice[item]] if choice.get(item, "GDINA") != "GDINA" else fx.GDINA() for item in q.index},
    q_matrix=q,
)
res_mixed = fx.fit(spec_mixed, y, method=fx.EM(max_iter=5000))
pd.DataFrame({
    name: {"loglik": r.loglik, "n_params": r.n_params, "AIC": r.aic, "BIC": r.bic}
    for name, r in {"item-wise": res_mixed, "LLM": fits["LLM"], "GDINA": fits["GDINA"]}.items()
}).T
```

```text:出力
IdentificationWarning: The standard errors of 7 of 106 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: A4, R040Q03A: A3:A4, R040Q03B: A5, log(00010/11111), log(00111/11111) and 2 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
              loglik  n_params        AIC        BIC
item-wise -11952.867     106.0  24117.733  24647.575
LLM       -11971.942      93.0  24129.884  24594.745
GDINA     -11945.355     123.0  24136.709  24751.526
```

項目ごとに選んだモデルは、AIC では LLM や G-DINA より小さくなりますが、BIC では LLM に及びません。パラメタが LLM より 13 多いためで、Wald 検定ができなかった 4 項目を G-DINA のまま残したことも影響します。項目ごとの検定は「棄却されないモデル」を選ぶだけで、尤度とパラメタ数の釣り合いが最もよいモデルを選ぶわけではありません。特に DINA・DINO を優先する規則は、パラメタの少なさを重視しています。

項目ごとの選択は、解釈のしやすさ（この項目は「すべて必要」、この項目は「どれか 1 つで足りる」）を得るためのものと考えるのがよいでしょう。全体の当てはまりは、情報量規準と次の章の適合度で確かめます。

## まとめ

- AIC・BIC は入れ子でないモデルも比べられる。BIC はパラメタの少ないモデルを選びやすい。
- 入れ子のモデルは `fx.lr_test` で尤度比検定できる。検定と BIC の答えが食い違うのは、問いが違うため。
- `item_model_tests()` は項目ごとに下位モデルへの置き換えを Wald 検定する。共分散は `se="opg"` が R の GDINA パッケージと同じ。
- 境界に張りついた確率がある項目では Wald 検定が使えず、flexpydcm は NaN と警告を返す。そうした項目は `test="lr"` で確かめる。
- 項目ごとに選んだモデルが、全体として最もよく当てはまるとは限らない。

## 参考文献

- de la Torre, J., & Lee, Y.-S. (2013). Evaluating the Wald test for item-level comparison of saturated and reduced models in cognitive diagnosis. *Journal of Educational Measurement*, 50(4), 355–373.
- Ma, W., Iaconangelo, C., & de la Torre, J. (2016). Model similarity, model selection, and attribute classification. *Applied Psychological Measurement*, 40(3), 200–217.
- Sorrel, M. A., Abad, F. J., Olea, J., de la Torre, J., & Barrada, J. R. (2017). Inferential item-fit evaluation in cognitive diagnosis modeling. *Applied Psychological Measurement*, 41(8), 614–631.
