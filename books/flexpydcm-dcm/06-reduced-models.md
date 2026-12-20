---
title: "下位モデル"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1EUwbpwO-dD5wCpri9D6b5tQHbtCOBem2)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

G-DINA は柔軟ですが、項目ごとのパラメタが $2^{K_j^*}$ 個あり、受検者が少ないと推定が不安定になります。[第 1 章](./01-from-irt-to-dcm)の A4 のように、解釈できない推定値が得られることもあります。この章では、G-DINA に制約を置いた**下位モデル**（reduced model）と、項目ごとにモデルを選ぶ方法、単調性制約、パラメタの固定と等値制約を扱います。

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

## 交互作用を落とした 3 つのモデル

[第 5 章](./05-gdina-link)の最後で見たように、G-DINA から交互作用をすべて落とすと、リンク関数ごとに別のモデルができます。どれも主効果だけを持つので、項目ごとのパラメタは $K_j^*+1$ 個です。

| モデル | 式 | 意味 |
|---|---|---|
| ACDM（additive CDM; de la Torre, 2011） | $P=\delta_{j0}+\sum_k\delta_{jk}\alpha_k$ | 確率が足し算で増える |
| LLM（linear logistic model; Maris, 1999） | $\operatorname{logit}P=\delta_{j0}+\sum_k\delta_{jk}\alpha_k$ | オッズが掛け算で増える |
| RRUM（reduced reparameterized unified model; Hartz, 2002） | $\log P=\delta_{j0}+\sum_k\delta_{jk}\alpha_k$ | 確率が掛け算で増える |

3 つとも、要求するアトリビュートを 1 つ習得するごとに正答確率が上がり、ほかのアトリビュートの不足をある程度補える**補償的**な性質を持ちます。ただし確率の増え方が違います。ACDM は何をいくつ習得していても同じ幅だけ上がり、LLM はオッズが一定の倍率で増えるため、正答確率は 0.5 付近で最も大きく上がり、0 や 1 に近づくほど上がり幅が緩やかになります。RRUM は「すべてそろったときの確率」に、欠けているアトリビュートごとの割引をかけていく形になります。

PISA 読解に、ここまでのモデルをすべて当てはめて比べます。

```python
models = {
    "DINA": fx.DINA(),
    "DINO": fx.DINO(),
    "ACDM": fx.ACDM(),
    "LLM": fx.LLM(),
    "RRUM": fx.RRUM(),
    "GDINA": fx.GDINA(),
}
fits = {}
rows = []
for name, m in models.items():
    r = fx.fit(fx.Model.uniform(m, q_matrix=q), y, method=fx.EM(max_iter=5000), se=None)
    fits[name] = r
    rows.append({"model": name, "loglik": r.loglik, "n_params": r.n_params,
                 "AIC": r.aic, "BIC": r.bic, "converged": r.converged})
pd.DataFrame(rows).set_index("model")
```

```text:出力
          loglik  n_params        AIC        BIC  converged
model                                                      
DINA  -12222.400        71  24586.800  24941.694       True
DINO  -12221.373        71  24584.746  24939.640       True
ACDM  -12000.237        93  24186.475  24651.336       True
LLM   -11971.942        93  24129.884  24594.745       True
RRUM  -12001.472        93  24188.944  24653.805       True
GDINA -11945.355       123  24136.709  24751.526       True
```

パラメタ数は、DINA・DINO の 71 から、主効果だけの 3 モデルの 93、G-DINA の 123 まで増えます（どれも構造モデルの 31 を含みます）。対数尤度はパラメタが多いほど大きくなりますが、AIC でも BIC でも、最も小さいのは主効果だけの LLM です。G-DINA の交互作用の多くは、データを説明するのにあまり役立っていないようです。DINA と DINO は、パラメタが少ないぶんを差し引いても当てはまりは悪いです。

モデルの違いを、要求するアトリビュートが 2 つ（A1 と A3）の項目 R040Q02 で見ます。縮約パタン 00・01・10・11 の正答確率を、6 つのモデルで並べます。

```python
item = "R040Q02"
fig, ax = plt.subplots(figsize=(8, 3.5))
width = 0.13
for m, (name, r) in enumerate(fits.items()):
    d = r.item_probabilities.query("item == @item")
    ax.bar(np.arange(len(d)) + (m - 2.5) * width, d["probability"], width, label=name)
ax.set_xticks(np.arange(len(d)), d["pattern"])
ax.set_xlabel("reduced attribute pattern (A1, A3)")
ax.set_ylabel("P(correct)")
ax.set_ylim(0, 1)
ax.legend(ncol=3, fontsize=8)
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/06-reduced-models-1.png)

DINA は `11` だけが高く、ほかの 3 つは同じ 0.41 です。DINO は逆に `00` だけが低く、ほかの 3 つは同じ 0.77 です。主効果だけの 3 モデル（ACDM・LLM・RRUM）は、`01`（A3 だけ）で大きく上がり、`10`（A1 だけ）では少ししか上がりません。G-DINA では `01` が 0.80 で、`11` の 0.81 とほとんど同じです。A3 を習得していれば A1 は習得していなくても正答できる可能性が高いという形で、[第 5 章](./05-gdina-link)で見た負の交互作用です。主効果だけのモデルはこの形を表せないので、`01` では G-DINA より低めになります。

## 項目ごとに違うモデル

`Model.from_items` に、項目名とモデルの対応を辞書で渡すと、項目ごとに違うモデルを使えます。アトリビュートを 1 つしか要求しない項目は、どのモデルでも同じ（切片と主効果 1 つ）になるので、どれを指定してもかまいません。

ここでは例として、[第 5 章](./05-gdina-link)の図で「両方そろって初めて上がる」形に近かった項目を DINA に、ほかを LLM にしてみます。項目ごとのモデルをデータ駆動で選ぶ方法（Wald 検定・尤度比検定）は[第 11 章](./11-model-comparison)で扱います。

```python
item_models = {item: fx.LLM() for item in q.index}
for item in ["R077Q02", "R216Q02"]:
    item_models[item] = fx.DINA()

spec_mixed = fx.Model.from_items(item_models, q_matrix=q)
res_mixed = fx.fit(spec_mixed, y, se=None)
print(f"loglik = {res_mixed.loglik:.2f}, params = {res_mixed.n_params}, BIC = {res_mixed.bic:.2f}")
```

```text:出力
loglik = -12002.16, params = 91, BIC = 24641.17
```

この組み合わせは、すべて LLM にしたモデル（BIC = 24594.7）より BIC が大きくなりました。図を眺めて選んだ 2 項目を DINA にしたのは、良い選択ではなかったということです。実際にはこのように視覚的な判断による選択は恣意性が問題になるため、項目ごとのモデルは、検定や情報量規準によって選んだ方が良いでしょう。

## 単調性制約

G-DINA では、パラメタに何の制約もないので、「アトリビュートを習得すると正答確率が下がる」という推定値も許されます。[第 1 章](./01-from-irt-to-dcm)の R040Q03A がそうでした。

```python
ip = fits["GDINA"].item_probabilities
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

**単調性制約**（monotonicity constraint）は、要求するアトリビュートを追加で習得したとき、正答確率が下がらないことを課す制約です。縮約アトリビュートベクトルが $\boldsymbol{\alpha}^*_l\preceq\boldsymbol{\alpha}^*_{l'}$（$l'$ が $l$ の習得をすべて含む）なら $P_{jl}\le P_{jl'}$ とします。flexpydcm では `monotone=True` で指定します。

```python
res_mono = fx.fit(fx.Model.uniform(fx.GDINA(monotone=True), q_matrix=q), y,
                  method=fx.EM(max_iter=5000), se=None)
print(f"loglik = {res_mono.loglik:.2f} (unconstrained {fits['GDINA'].loglik:.2f})")
ip_mono = res_mono.item_probabilities
ip_mono[ip_mono["item"] == "R040Q03A"]
```

```text:出力
loglik = -11949.83 (unconstrained -11945.35)
        item pattern  probability
4   R040Q03A     000        0.081
5   R040Q03A     001        0.081
6   R040Q03A     010        0.577
7   R040Q03A     011        0.623
8   R040Q03A     100        0.274
9   R040Q03A     101        0.600
10  R040Q03A     110        0.623
11  R040Q03A     111        0.911
```

制約を入れたことで対数尤度は少し下がりますが、正答確率は習得が増えるほど下がらない形になりました。[第 1 章](./01-from-irt-to-dcm)で気になった A4 の習得確率と合計点の関係を、制約の有無で比べます。

```python
total = y.sum(axis=1)
jitter = np.random.default_rng(0).uniform(-0.2, 0.2, len(total))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, (title, r) in zip(axes, [("G-DINA", fits["GDINA"]), ("G-DINA, monotone", res_mono)]):
    ax.scatter(total + jitter, r.score(y)["A4"], s=4, alpha=0.3)
    ax.set_title(f"A4: {title}")
    ax.set_xlabel("total score")
axes[0].set_ylabel("P(mastery of A4)")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/06-reduced-models-2.png)

単調性制約を入れると中ほどの合計点の確率はなだらかになりましたが、0 と 1 に分かれる形はほとんど変わりません。A4 を習得していると判定された受検者（習得確率 0.5 以上）とそうでない受検者で、A4 を要求する 4 項目の正答率を比べると、理由が見えてきます。

```python
a4_items = q.index[q["A4"] == 1]
a4 = res_mono.score(y)["A4"] >= 0.5
pd.DataFrame({"A4 mastered": y[a4][a4_items].mean(),
              "A4 not mastered": y[~a4][a4_items].mean()}).T
```

```text:出力
                 R040Q03A  R040Q03B  R040Q04  R216Q06
A4 mastered         0.812       1.0    0.940    0.798
A4 not mastered     0.376       0.0    0.652    0.567
```

R040Q03B の正答率が、習得と判定された群で 1、未習得の群で 0 と、完全に分かれています。A4 の判定は、事実上この 1 項目に正答したかどうかで決まっているのです。R040Q03B は正答率 0.32 の難しい項目で、A4 と A5 を要求します。ほかの 3 項目にも差はありますが（R040Q03A なら 0.81 と 0.38）、完全に分かれているのは R040Q03B だけです。

[第 1 章](./01-from-irt-to-dcm)で見たとおり、これら 4 項目は通過率も修正 I-T 相関も良好であり、個別の項目の出来が悪いわけではありません。4 項目どうしの相関を見てみます。

```python
y[a4_items].corr().round(3)
```

```text:出力
          R040Q03A  R040Q03B  R040Q04  R216Q06
R040Q03A     1.000     0.407    0.341    0.213
R040Q03B     0.407     1.000    0.308    0.224
R040Q04      0.341     0.308    1.000    0.282
R216Q06      0.213     0.224    0.282    1.000
```

4 項目中 3 項目は同じ大問（R040）の設問で、その 3 項目どうしの相関は 0.31〜0.41 です。別の大問の R216Q06 との相関は 0.21〜0.28 と低めです。A4 を単独で測る項目もないため、モデルが「推論する」という横断的な力ではなく R040Q03B の正誤そのものに張りついてしまっています。

R040Q03A のような明らかにおかしな推定値は単調性制約で消えましたが、A4 の意味がデータからうまく決まっていないという根本の問題は、項目モデルの制約だけでは解決しません。4 項目でしか測られていないアトリビュートの限界であり、Q 行列そのものを点検する必要があります（[第 13 章](./13-q-matrix-validation)）。

:::message
単調性制約は、理論上ありえない推定値を防ぐための安全装置として、ほとんどの場面で入れておいてよい制約です（Ma & Jiang, 2021）。ACDM・LLM・RRUM でも `fx.ACDM(monotone=True)` のように指定できます。ただし、制約で推定値の形を整えても、データがその解釈を支持しているとは限りません。
:::

## パラメタの固定と等値制約

理論的な観点あるいは先行研究やフィールドテスト（プレテスト）から値が分かっているパラメタは、固定して推定することができます。IRT の文脈では、共通項目（アンカー項目）のパラメタを固定して新しいテストを較正する手続きは固定項目パラメタ推定（fixed item parameter calibration）と呼ばれ、テストの等化（equating）や項目バンクの構築でスコアの比較可能性を保つために欠かせません。DCM でも同様にパラメタを固定した推定が可能ですが、その目的はスコアの比較可能性というよりも、「習得基準を共通化する手続き（リンキング）」として捉えられます。

IRT と DCM の違いは、潜在変数の性質にあります。IRT の能力値 $\theta$ は連続量なので、2 つのテストを別々に推定したあとでも、共通項目を手がかりに線形変換して尺度を揃えられます。一方、DCM の潜在変数は離散的な二値（習得／非習得）であり、事後的に線形変換する連続尺度を持ちません。テストごとに独立して推定すると、項目の難しさや受検者集団の違いによって「どの程度で習得とみなすか」の基準がずれてしまいます。そこで DCM では、共通項目のパラメタを基準テストの値に固定したり、複数フォームをまとめて推定する際に共通項目のパラメタを等しく置いたりして、テスト間で習得の意味を繋ぎ止めます。また、1 次元の IRT と違い、DCM ではすべてのアトリビュートの基準を揃える必要があるため、共通項目の Q 行列が各アトリビュートを十分にカバーしていることも重要になります。

まず、パラメタ固定の例です。たとえば 4 択の多肢選択の項目なら、何も分からずに当てずっぽうで答えたときの正答確率は 1/4 です。PISA の R110Q05 が 4 択だとして、DINA の当て推量（切片）を 0.25 に固定してみます（ここでは例として選択肢の数を仮定しています）。

```python
spec_dina = fx.Model.uniform(fx.DINA(), q_matrix=q)
res_fix = fx.fit(spec_dina.fix(item="R110Q05", intercept=0.25), y, se=None)
res_fix.parameters.query("item == 'R110Q05'")
```

```text:出力
       item      param  estimate  se
24  R110Q05  intercept     0.250 NaN
25  R110Q05         A1     0.563 NaN
```

固定したパラメタは推定されず、指定した値のまま残ります。そのため標準誤差（`se`）は出力されません。

複数の項目でパラメタが等しいという制約（等値制約）もかけられます。`equal_across_items(items=None, params=["intercept"])` は、すべての項目の当て推量を共通の 1 つのパラメタにします。

```python
res_free = fx.fit(spec_dina, y, se=None)
res_eq = fx.fit(spec_dina.equal_across_items(items=None, params=["intercept"]), y, se=None)
print(f"free guessing : loglik = {res_free.loglik:.2f}, params = {res_free.n_params}")
print(f"equal guessing: loglik = {res_eq.loglik:.2f}, params = {res_eq.n_params}")
res_eq.parameters.query("param == 'intercept'").head(3)
```

```text:出力
free guessing : loglik = -12222.40, params = 71
equal guessing: loglik = -12732.19, params = 52
       item      param  estimate  se
0   R040Q02  intercept     0.274 NaN
2  R040Q03A  intercept     0.274 NaN
4  R040Q03B  intercept     0.274 NaN
```

パラメタ数が 19 減り、対数尤度は大きく下がりました。[第 4 章](./04-dina-dino)で見たとおり、PISA の当て推量は項目によって 0.06 から 0.64 まで大きく違うので、共通にする制約はデータに合いません。2 つのモデルの比較は尤度比検定（[第 11 章](./11-model-comparison)）で正式に行えます。

パラメタの固定と等値制約は、このように別のテストと習得の基準を揃える（等化）、あるいは同じ型の項目にパラメタを共有させて推定を安定させる、といった場面で使います。なお、共通項目を含む複数フォームをまとめて推定（同時尺度調整）する場合は、[第 17 章](./17-beyond)の多母集団モデルと組み合わせ、共通項目のパラメタを等しく保ちながらフォームごとにクラスの割合を推定します。

## まとめ

- ACDM・LLM・RRUM は、G-DINA から交互作用を落とした、リンク関数だけが違う補償的な下位モデル。
- `Model.from_items` で項目ごとに違うモデルを使える。
- `monotone=True` の単調性制約で、習得すると正答確率が下がる推定値を防げる。ただし、アトリビュートの測り方そのものの問題は直らない。
- `fix` でパラメタを固定し、`equal_across_items` で項目間のパラメタを等しくできる。

:::message
関連するチュートリアル: 「チュートリアル 1: 項目モデルの選択」。
:::

## 参考文献

- de la Torre, J. (2011). The generalized DINA model framework. *Psychometrika*, 76(2), 179–199.
- Hartz, S. M. (2002). *A Bayesian framework for the unified model for assessing cognitive abilities: Blending theory with practicality* (Doctoral dissertation). University of Illinois at Urbana-Champaign.
- Ma, W., & Jiang, Z. (2021). Estimating cognitive diagnosis models in small samples: Bayes modal estimation and monotonic constraints. *Applied Psychological Measurement*, 45(2), 95–111. https://doi.org/10.1177/0146621620977681
- Maris, E. (1999). Estimating multiple classification latent class models. *Psychometrika*, 64(2), 187–212.
