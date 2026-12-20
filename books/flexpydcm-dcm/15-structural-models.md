---
title: "構造モデル: アトリビュートどうしの関係"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1cznmx9E2WYWRiXXUcP-ul3ZeX4RrHFiz)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

ここまでの章では、アトリビュート習得パタンの分布（各クラスの割合 $\pi_c$）に何の制約も置きませんでした。これを飽和モデル（saturated model）と呼びます。DCM は、項目への反応を表す測定モデル（DINA や G-DINA）と、アトリビュート習得パタンの分布を表す構造モデルの 2 つからできています。この章では構造モデルを取り替えて、アトリビュートどうしの関係を調べます。

## 準備

```python
%pip install -q flexpydcm
```

```python
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd
import flexpydcm as fx

pd.set_option("display.precision", 3)
pd.set_option("display.width", 100)

frac = fx.datasets.load_fraction_subtraction()
yf, qf = frac.responses, frac.q_matrix
short = {name: f"a{k + 1}" for k, name in enumerate(qf.columns)}
yf.shape
```

```text:出力
(536, 20)
```

この章では分数の引き算のデータ（536 人 × 20 項目、8 アトリビュート）を使います。アトリビュートが 8 個あると、クラスは $2^8=256$ 個です。飽和モデルでは、その割合に 255 個のパラメタを使います。536 人のデータに対しては明らかに多すぎます。

## 構造モデル

flexpydcm には、次の構造モデルがあります。$\boldsymbol{\alpha}_c=(\alpha_{c1},\dots,\alpha_{cK})$ はクラス $c$ の習得パタンです。

**飽和モデル**（`fx.Saturated()`）: すべてのクラスの割合を自由に推定します。パラメタは $2^K-1$ 個です。

**独立モデル**（`fx.Independent()`）: アトリビュートどうしが独立だと考えます。アトリビュート $k$ の習得確率を $p_k$ として

$$
\pi_c=\prod_{k=1}^{K}p_k^{\alpha_{ck}}(1-p_k)^{1-\alpha_{ck}}
$$

で、パラメタは $K$ 個です。

**対数線形モデル**（`fx.LogLinear(max_order=2)`; Xu & von Davier, 2008）: クラスの割合の対数を、アトリビュートの主効果と交互作用で表します。2 次までなら

$$
\log\pi_c=\sum_k\lambda_k\alpha_{ck}+\sum_{k<k'}\lambda_{kk'}\alpha_{ck}\alpha_{ck'}-\log Z
$$

で、パラメタは $K+K(K-1)/2$ 個です（$K=8$ なら 36 個）。`max_order=1` は独立モデル、`max_order=K` は飽和モデルと同じです。

**高次モデル**（`fx.HigherOrder()`; de la Torre & Douglas, 2004）: アトリビュートの背後に連続的な能力 $\theta\sim N(0,1)$ があり、$\theta$ を与えるとアトリビュートは独立だと考えます。

$$
P(\alpha_k=1\mid\theta)=\frac{1}{1+\exp\{-(a_k\theta+d_k)\}}
$$

IRT の 2 パラメタ・ロジスティックモデルを、項目の代わりにアトリビュートに当てはめた形です。傾き $a_k$ をアトリビュートごとに推定する（`slopes="free"`）、共通にする（`"equal"`）、1 に固定する（`"fixed"`、ラッシュ型）の 3 通りがあります。

分数の引き算のデータで図にすると次のようになります。下の 2 層（アトリビュートと項目）は測定モデルで、アトリビュートの上に $\theta$ を 1 つ置いたものが高次の構造モデルです。

![高次モデルの構造](/images/flexpydcm-dcm/15-structural-models-higher-order.png)

## 適合度の比較

測定モデルは DINA に固定し、構造モデルだけを取り替えます。`Model.with_latent()` で構造モデルを指定します。

```python
base = fx.Model.uniform(fx.DINA(), q_matrix=qf)
latents = {
    "Saturated": fx.Saturated(),
    "LogLinear(2)": fx.LogLinear(max_order=2),
    "Independent": fx.Independent(),
    "HO free": fx.HigherOrder(slopes="free"),
    "HO equal": fx.HigherOrder(slopes="equal"),
    "HO fixed": fx.HigherOrder(slopes="fixed"),
}
res = {name: fx.fit(base.with_latent(dist), yf, method=fx.EM(max_iter=5000))
       for name, dist in latents.items()}
pd.DataFrame({name: {"loglik": r.loglik, "n_params": r.n_params, "AIC": r.aic, "BIC": r.bic,
                     "n_iter": r.n_iter}
              for name, r in res.items()}).T
```

```text:出力
IdentificationWarning: The standard errors of 86 of 295 free parameters cannot be computed: the information matrix is not positive definite there (log(00000000/11111111), log(00000001/11111111), log(00000100/11111111), log(00000101/11111111), log(00001000/11111111) and 81 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 18 of 76 free parameters cannot be computed: the information matrix is not positive definite there (convert_whole, separate_whole, simplify_first, common_denominator, borrow_whole and 13 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: 2 structural parameters are beyond ±20 (intercept[subtract_numerators], slope[subtract_numerators]): they diverge, and the model may not be identified by these data. Simplify the structural model.
                loglik  n_params       AIC        BIC  n_iter
Saturated    -4402.300     295.0  9394.600  10658.419   346.0
LogLinear(2) -4408.791      76.0  8969.582   9295.176   333.0
Independent  -4555.881      48.0  9207.761   9413.400    71.0
HO free      -4421.797      56.0  8955.594   9195.506   461.0
HO equal     -4431.560      49.0  8961.120   9171.042   129.0
HO fixed     -4509.631      48.0  9115.262   9320.901    67.0
```

対数尤度が最も高いのは、当然ながら飽和モデルです。しかしパラメタが多すぎるので、BIC は最も悪くなります。BIC が最も小さいのは傾きが共通の高次モデルで、傾きが自由な高次モデル、2 次の対数線形モデルが続きます。独立モデルは対数尤度が大きく下がり、アトリビュートどうしに関係があることが分かります。

表の上の警告は、飽和モデルと 2 次の対数線形モデルに標準誤差が計算できないパラメタがあること、傾きが自由な高次モデルで `subtract_numerators` のパラメタが発散していることを知らせています。高次モデルの推定値を次に見ます。

### 高次モデルの傾き

傾きが自由な高次モデルの推定値を見ます。

```python
res["HO free"].latent
```

```text:出力
                             param  estimate         se
0         intercept[convert_whole]    -0.307      0.613
1        intercept[separate_whole]     3.068      0.471
2        intercept[simplify_first]     3.313      1.720
3    intercept[common_denominator]     0.956      0.250
4          intercept[borrow_whole]    -0.105      0.238
5         intercept[column_borrow]     3.644      1.873
6   intercept[subtract_numerators]    54.299  13340.255
7         intercept[reduce_answer]     2.492      0.445
8             slope[convert_whole]    10.321      6.899
9            slope[separate_whole]     3.131      0.747
10           slope[simplify_first]    -0.093      1.827
11       slope[common_denominator]     3.570      0.595
12             slope[borrow_whole]     3.601      0.642
13            slope[column_borrow]     3.349      3.607
14      slope[subtract_numerators]    59.913  14822.505
15            slope[reduce_answer]     3.008      0.817
```

`subtract_numerators`（分子を引く）の傾きと切片が 50 を超え、標準誤差も非常に大きくなっています。このアトリビュートの習得はほぼ $\theta$ だけで決まる、というところまで推定値が走ってしまっています。`simplify_first` の傾きはほぼ 0 で、標準誤差も大きく、推定が非常に不安定だったことを示しています。アトリビュートが 8 個で 536 人だと、傾きを 8 個別々に推定するのは無理があります。傾きを共通にすると安定します。

```python
res["HO equal"].latent
```

```text:出力
                            param  estimate     se
0        intercept[convert_whole]    -0.081  0.264
1       intercept[separate_whole]     3.750  0.392
2       intercept[simplify_first]     2.346  0.757
3   intercept[common_denominator]     1.076  0.249
4         intercept[borrow_whole]    -0.110  0.241
5        intercept[column_borrow]     4.260  1.166
6  intercept[subtract_numerators]     3.989  0.407
7        intercept[reduce_answer]     3.076  0.377
8                           slope     3.821  0.355
```

共通の傾きは約 3.8 と大きく、アトリビュートどうしが強く関係していることを表しています。分数の引き算の技能は、背後にある 1 つの「分数の力」でかなり説明できるということです。

### 習得率は構造モデルでどう変わるか

```python
pd.DataFrame({name: r.attributes.set_index("attribute")["prevalence"]
              for name, r in res.items()}).rename(index=short)
```

```text:出力
           Saturated  LogLinear(2)  Independent  HO free  HO equal  HO fixed
attribute                                                                   
a1             0.581         0.554        0.756    0.488     0.492     0.591
a2             0.769         0.783        0.935    0.803     0.813     0.893
a3             0.717         0.729        0.967    0.965     0.711     0.925
a4             0.689         0.667        0.868    0.595     0.601     0.734
a5             0.603         0.569        0.758    0.490     0.490     0.617
a6             0.792         0.777        0.993    0.832     0.844     0.962
a7             0.811         0.817        0.662    0.822     0.828     0.762
a8             0.818         0.794        0.937    0.763     0.767     0.898
```

習得率は構造モデルによってかなり変わります。独立モデルは、多くのアトリビュートで他のモデルより 0.1〜0.2 高く出ています。ラッシュ型の高次モデル（HO fixed）も高めです。傾きを 1 に固定すると、アトリビュートどうしの強い関係を表せないためです。BIC が良かった HO equal と LogLinear(2) は互いに近い値ですが、HO free は a3（`simplify_first`）だけ 0.965 と大きく外れています。上で見たように、このアトリビュートの傾きが定まらなかったためです。

### 尤度比検定

独立モデルと 2 次の対数線形モデルは、飽和モデルの特殊な場合なので、尤度比検定で比べられます。

```python
pd.concat({
    "Independent": fx.lr_test(res["Independent"], res["Saturated"]).loc["full"],
    "LogLinear(2)": fx.lr_test(res["LogLinear(2)"], res["Saturated"]).loc["full"],
}, axis=1).T[["x2", "df", "p"]]
```

```text:出力
                   x2     df      p
Independent   307.162  247.0  0.005
LogLinear(2)   12.982  219.0  1.000
```

独立モデルは棄却され、2 次の対数線形モデルは棄却されません。ただし、256 クラスの多くは割合がほぼ 0 で、自由度も 200 を超えます。このような場合、$\chi^2$ 分布による近似はあまり当てになりません。BIC の結果と合わせて読むのが安全です。

## アトリビュート階層構造

アトリビュートの間に「A を習得していないと B は習得できない」という前提関係を考えることがあります。これをアトリビュート階層構造（attribute hierarchy）と呼びます（Leighton, Gierl & Hunka, 2004; Templin & Bradshaw, 2014）。階層構造を置くと、前提を満たさない習得パタン（B だけを習得している、など）は割合が 0 に固定され、クラスの数が減ります。

### 仮説

内容から 2 つの仮説を考えます。

- **H1: `separate_whole` → `borrow_whole`**。整数部分から 1 を借りるには、まず帯分数を整数部分と分数部分に分けられる必要がある
- **H2: H1 に加えて `borrow_whole` → `convert_whole`**。3 を $15/5$ に直す操作と、3 から 1 を借りて $2\,5/5$ にする操作は似ているので、借りることができなければ整数を分数に直すこともできない

![アトリビュート階層構造 H1 と H2](/images/flexpydcm-dcm/15-structural-models-hierarchy.png)

階層構造は `Model.with_hierarchy()` に、（前提, アトリビュート）の組のリストで渡します。まず飽和モデルに置いてみます。

```python
hierarchies = {
    "H1": [("separate_whole", "borrow_whole")],
    "H2": [("separate_whole", "borrow_whole"), ("borrow_whole", "convert_whole")],
}
res_h = {name: fx.fit(base.with_hierarchy(h), yf, method=fx.EM(max_iter=5000))
         for name, h in hierarchies.items()}

rows = {"none": res["Saturated"], **res_h}
pd.DataFrame({name: {"n_classes": (r.classes["proportion"] > 0).sum(), "loglik": r.loglik,
                     "n_params": r.n_params, "BIC": r.bic}
              for name, r in rows.items()}).T
```

```text:出力
IdentificationWarning: The standard errors of 47 of 231 free parameters cannot be computed: the information matrix is not positive definite there (log(00000000/11111111), log(00000001/11111111), log(00000100/11111111), log(00000101/11111111), log(00010000/11111111) and 42 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 33 of 167 free parameters cannot be computed: the information matrix is not positive definite there (log(00000000/11111111), log(00000001/11111111), log(00000011/11111111), log(00000100/11111111), log(00000101/11111111) and 28 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
      n_classes    loglik  n_params        BIC
none      256.0 -4402.300     295.0  10658.419
H1        192.0 -4402.300     231.0  10256.235
H2        128.0 -4467.614     167.0   9984.678
```

H1 はクラスを 256 個から 192 個に減らしますが、対数尤度は小数点以下まで変わりません。データが H1 を強く支持している、と読みたくなりますが、そうではありません。Q 行列を見ると理由が分かります。

```python
pd.crosstab(qf["separate_whole"], qf["borrow_whole"])
```

```text:出力
borrow_whole    0  1
separate_whole      
0               7  0
1               5  8
```

`borrow_whole` を求める 8 項目は、すべて `separate_whole` も求めています。DINA では、`borrow_whole` だけを習得して `separate_whole` を習得していない人は、`borrow_whole` を習得していない人とすべての項目で理想反応が同じです。つまり H1 が禁じるクラスは、もともとデータから区別できないパタンでした（[第 4 章](./04-dina-dino)で見た「区別できないパタン」と同じことです）。どんなデータでも、H1 で尤度は変わりません。この Q 行列では、H1 はデータで確かめられない仮説で、置くかどうかは内容で決めることになります。逆に言えば、区別できないパタンを階層構造で取り除くと、推定値の解釈が楽になります。

H2 は違います。`convert_whole` を求める F7 と F15 は `borrow_whole` を求めないので、H2 が禁じるクラスは区別できます。対数尤度は 65 ほど下がりました。一方、パラメタが 64 個減るので BIC は良くなっています。飽和モデルを土台にすると、クラスの割合のパラメタが多すぎるため、パラメタを減らすだけで BIC が良くなってしまいます。

### 高次モデルを利用した比較

そこで、BIC が最も良かった傾き共通の高次モデルの上で階層構造を比べます。高次モデルでは、階層構造を置いてもパラメタ数は変わらないので、対数尤度をそのまま比べられます。

```python
ho = base.with_latent(fx.HigherOrder(slopes="equal"))
res_ho = {"none": res["HO equal"],
          **{name: fx.fit(ho.with_hierarchy(h), yf, method=fx.EM(max_iter=5000))
             for name, h in hierarchies.items()}}
pd.DataFrame({name: {"loglik": r.loglik, "n_params": r.n_params, "BIC": r.bic}
              for name, r in res_ho.items()}).T
```

```text:出力
        loglik  n_params       BIC
none -4431.560      49.0  9171.042
H1   -4432.187      49.0  9172.297
H2   -4484.732      49.0  9277.386
```

H1 では対数尤度がほとんど変わらず、H2 でははっきり下がり、BIC も 100 以上悪くなります。H2 は支持されません。整数を分数に直すことと整数から 1 を借りることは、この受検者たちの中では別の技能だったということです（[第 14 章](./14-llm-q-matrix)で、F7 と F19 について `convert_whole` を求める専門家の行のほうがデータに合っていたことと、つじつまが合います）。

:::message
階層構造の尤度比検定は、クラスの割合を 0 という境界に固定する検定です。このような検定では、尤度比統計量は普通の $\chi^2$ 分布に従いません。Templin & Bradshaw (2014) はこの問題を論じ、別の参照分布を提案しています。また上で見たように、Q 行列によっては階層構造をデータで確かめられないことがあります。階層構造を検定する前に、禁じるクラスが区別できるかを Q 行列で確かめてください。
:::

## 構造モデルを選ぶときの考え方

- **アトリビュートが多く人数が少ないとき**は、飽和モデルはパラメタが多すぎます。高次モデルや 2 次の対数線形モデルが現実的です。
- **高次モデルの傾き**を自由にすると、推定が不安定になることがあります。推定値と標準誤差を見て、走っていたら傾きを共通にします。
- **アトリビュート階層構造**は、内容から立てた仮説をデータで確かめるのに使います。ただし、禁じるクラスが Q 行列で区別できなければ、データでは確かめられません。飽和モデルを土台にすると、パラメタが減るだけで BIC が良くなるので注意します。
- 構造モデルを変えると習得率は変わります。習得率を報告するときは、どの構造モデルで推定したかを書きます。

## まとめ

- DCM は測定モデルと構造モデルからなり、構造モデルはアトリビュート習得パタンの分布を表す。
- flexpydcm では `Model.with_latent()` で飽和・独立・対数線形・高次モデルを選べる。
- 分数の引き算では、傾き共通の高次モデルが BIC で最も良く、アトリビュートどうしの関係は強かった。
- `Model.with_hierarchy()` で階層構造を置ける。「整数部分を分ける → 1 を借りる」はこの Q 行列では確かめられず、「1 を借りる → 整数を分数に直す」は支持されなかった。

次の[第 16 章](./16-pisa-walkthrough)では、これまでの手法を組み合わせて、PISA のデータを最初から最後まで通して分析します。

## 参考文献

- de la Torre, J., & Douglas, J. A. (2004). Higher-order latent trait models for cognitive diagnosis. *Psychometrika*, 69(3), 333–353. https://doi.org/10.1007/BF02295640
- Leighton, J. P., Gierl, M. J., & Hunka, S. M. (2004). The attribute hierarchy method for cognitive assessment: A variation on Tatsuoka's rule-space approach. *Journal of Educational Measurement*, 41(3), 205–237. https://doi.org/10.1111/j.1745-3984.2004.tb01163.x
- Templin, J., & Bradshaw, L. (2014). Hierarchical diagnostic classification models: A family of models for estimating and testing attribute hierarchies. *Psychometrika*, 79(2), 317–339. https://doi.org/10.1007/s11336-013-9362-0
- Xu, X., & von Davier, M. (2008). Fitting the structured general diagnostic model to NAEP data. *ETS Research Report Series*. https://doi.org/10.1002/j.2333-8504.2008.tb02113.x
