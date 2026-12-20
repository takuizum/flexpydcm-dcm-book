---
title: "適合度"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1nYEReP2EWmbJ6Q9kVp5lbBDMyf3gszpD)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

[第 11 章](./11-model-comparison)のモデル比較は「どちらがよいか」を決める相対的な評価でした。選んだモデルがデータに適合しているかは、別の観点から確かめた方が良さそうです。この章では、テスト全体の適合度（$M_2$・RMSEA2・SRMSR）、項目と項目ペアの適合度、受検者ごとの適合度（個人適合度）を見ます。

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


```python
models = {"DINA": fx.DINA(), "ACDM": fx.ACDM(), "LLM": fx.LLM(), "RRUM": fx.RRUM(), "GDINA": fx.GDINA()}
fits = {
    name: fx.fit(fx.Model.uniform(m, q_matrix=q), y, method=fx.EM(max_iter=5000))
    for name, m in models.items()
}
```

```text:出力
IdentificationWarning: The standard errors of 9 of 71 free parameters cannot be computed: the information matrix is not positive definite there (log(00000/11111), log(00001/11111), log(00010/11111), log(00100/11111), log(00101/11111) and 4 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 7 of 93 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03B: A5, R088Q07: intercept, R088Q07: A5, log(00000/11111), log(00111/11111) and 2 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 9 of 93 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: intercept, R040Q03B: A5, R216Q06: A4, log(00000/11111), log(00010/11111) and 4 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 14 of 123 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: A4, R040Q03A: A1:A4, R040Q03A: A3:A4, R040Q03A: A1:A3:A4, R040Q03B: A5 and 9 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
```

警告は[第 8 章](./08-standard-errors)で見た、標準誤差が計算できないパラメタについてのものです。この章の適合度は推定値から計算するので、ここでは先に進みます。

## テスト全体の適合度

テスト全体の適合度では、推定したモデルがデータの構造を十分に再現できているか（絶対的な適合）を確かめます。まずは考え方の出発点から整理します。

### 適合度の自然な考え方: 全回答パタンの比較（完全情報）

モデルがデータに適合しているかを調べる最も自然な考え方は、モデルが予測する回答の分布と、実際に観測された回答の分布を比べることです。

$J$ 個の 2 値項目からなるテストでは、回答パタン $\boldsymbol{x} \in \{0, 1\}^J$ は全部で $2^J$ 通りあります。推定した DCM では、[第 3 章](./03-general-form)の周辺尤度の式から、各回答パタン $\boldsymbol{x}$ が出る確率を次のように予測できます。

$$
\hat{P}(\boldsymbol{x}) = \sum_{c=1}^{C} \hat{\pi}_c \prod_{j=1}^{J} \hat{P}_{jc}^{x_j}(1 - \hat{P}_{jc})^{1 - x_j}
$$

受検者数が $N$ 人なら、回答パタン $\boldsymbol{x}$ の期待度数は $E_{\boldsymbol{x}} = N\hat{P}(\boldsymbol{x})$ です。実際にそのパタンを示した観測度数 $O_{\boldsymbol{x}}$ と期待度数 $E_{\boldsymbol{x}}$ のずれを全 $2^J$ パタンについて足し合わせれば、適合度検定の定番である Pearson の $\chi^2$ 統計量や尤度比 $G^2$ 統計量が作れます。

$$
\chi^2 = \sum_{\boldsymbol{x}\in\{0,1\}^J}\frac{(O_{\boldsymbol{x}} - E_{\boldsymbol{x}})^2}{E_{\boldsymbol{x}}},\qquad G^2 = 2\sum_{\boldsymbol{x}\in\{0,1\}^J} O_{\boldsymbol{x}}\log\frac{O_{\boldsymbol{x}}}{E_{\boldsymbol{x}}}
$$

これらは $2^J$ 通りの回答パタン全体の情報を使うため、**完全情報（full-information）**の適合度統計量と呼ばれます。項目数がごく少ない（たとえば 3〜5 項目程度で、どのパタンにも十分な人数がいる）テストなら、この方法で問題なく検定できます。

### なぜ DCM ではそのままうまくいかないのか

ところが、実際のテストに DCM を当てはめると、項目数 $J$ が増えるにつれて、回答パタンの数 $2^J$ が指数関数的に膨らむため、この方法はすぐに破綻します。

DCM は複数のアトリビュートを診断するモデルなので、識別性を保ちながら分類精度を確保するために、十数〜数十項目以上のテストで使うのが普通です。今回の PISA 読解の $J=20$ 項目でも、回答パタンは $2^{20} = 1{,}048{,}576$（約 100 万）通りになります。一方、受検者は $N=1095$ 人しかいません。100 万以上の枠に 1095 人を割り振れば、ほとんどのパタンは観測度数が 0 になり、期待度数もごく小さい**疎な分割表**になります。

$\chi^2$ 統計量や $G^2$ 統計量が $\chi^2$ 分布で近似できるのは、各セルの期待度数が十分大きいときに限られます。このように疎な表では漸近近似が崩れ、$\chi^2$ 分布から $p$ 値を計算しても正しく検定できません。項目数が 30 や 40 に増えれば、そもそも $2^J$ 通りのセルをすべて数え上げること自体が現実的には不可能です。

### 限定情報（limited-information）による解決

そこで発想を切り替えます。$2^J$ 通りの回答パタン全体（完全情報）を一度に比べるのをやめ、十分な人数が集まる **低次の周辺（marginal）** だけを取り出して比べます。これが **限定情報（limited-information）** の適合度です（Maydeu-Olivares & Joe, 2005, 2006）。

具体的には、次の 2 種類の周辺比率だけを使います。

- **1 次の周辺**（$J$ 個）: 各項目の正答率。モデルによる予測値は $P(X_j=1)=\sum_{c=1}^{C}\pi_c P_{jc}$
- **2 次の周辺**（$\frac{J(J-1)}{2}$ 個）: 項目ペアの同時正答率。局所独立の仮定より、モデルによる予測値は $P(X_j=1, X_k=1)=\sum_{c=1}^{C}\pi_c P_{jc} P_{kc}$（$j < k$）

$J=20$ 項目なら、比べる対象は約 100 万セルから $20 + 190 = 210$ 個（一般に $\frac{J(J+1)}{2}$ 個）へと一気に減ります。どの周辺にも 1095 人全員の回答が集約されるため、表が疎になる問題は解消し、残差の分布を漸近正規分布で精度よく近似できます。

1 次・2 次の周辺について、観測された比率とモデルが予測する比率の差を並べた $\frac{J(J+1)}{2}$ 次元の残差ベクトルを $\boldsymbol{e}_2$ とすると、限定情報の適合度統計量 **$M_2$** は次のように定義されます。

$$
M_2 = N\,\boldsymbol{e}_2^\top\,\mathbf{C}_2\,\boldsymbol{e}_2,\qquad df = \frac{J(J+1)}{2} - \mathrm{rank}\,\boldsymbol{\Delta}_2
$$

ここで $\mathbf{C}_2$ は、パラメタをデータから推定した影響を除いた残差の共分散の逆行列にあたる重み行列、$\boldsymbol{\Delta}_2$ は 1 次・2 次の周辺をパラメタで微分したヤコビ行列です。モデルが正しければ、$M_2$ は漸近的に自由度 $df$ の $\chi^2$ 分布に従います。DCM への応用は Hansen et al. (2016) と Liu, Tian & Xin (2016) が示しました。

ただし、$M_2$ のような仮説検定には、受検者数 $N$ が大きいと実務上は無視できる小さなずれでも有意（棄却）になりやすい性質があります。そこで、モデルの**近似の良さ**を表す次の 2 つの指標もあわせて見ます。

**RMSEA2** は、$M_2$ から求められる近似誤差の指標です。

$$
\mathrm{RMSEA}_2 = \sqrt{\max\Bigl(0,\ \frac{M_2 - df}{N\,df}\Bigr)}
$$

**SRMSR** は、項目ペアごとの相関係数について、観測値とモデル予測値の差の二乗平均平方根をとった指標です。

なお、1 次・2 次の周辺だけに情報を限る代償として、3 項目以上にまたがる高次のずれは見落とす可能性があります。それでも、表の疎性を避けつつテスト全体の当てはまりを実用的に評価できるため、DCM では $M_2$・RMSEA2・SRMSR の組み合わせが標準的に使われます。

### PISA 読解データで計算する

`res.m2(y)` で計算します。

```python
pd.concat({name: r.m2(y) for name, r in fits.items()}).droplevel(1)
```

```text:出力
            m2   df          p  rmsea  rmsea_5  rmsea_95  srmsr
DINA   514.343  155  4.249e-40  0.046    0.042     0.050  0.060
ACDM   275.086  138  3.764e-11  0.030    0.025     0.035  0.045
LLM    259.004  131  1.923e-10  0.030    0.024     0.035  0.040
RRUM   236.078  128  1.994e-08  0.028    0.022     0.033  0.045
GDINA  195.723   99  2.485e-08  0.030    0.024     0.036  0.040
```

5 つのモデルとも $M_2$ の検定は棄却されます。1095 人いれば小さなずれでも有意になりやすいため、RMSEA2 と SRMSR で近似の良さを確認します。Liu, Tian & Xin (2016) は、RMSEA2 が 0.030 未満ならとてもよい、0.045 未満ならよい当てはまりという目安を示しています。SRMSR は 0.05 未満を目安にすることが多いです（Maydeu-Olivares, 2013）。

DINA は RMSEA2 が 0.046、SRMSR が 0.060 で、どちらの目安も満たしません。他の 4 つは RMSEA2 が 0.028〜0.030、SRMSR が 0.040〜0.045 で、おおむね目安を満たします。[第 11 章](./11-model-comparison)の BIC の結論（DINA は大きく劣り、LLM が最もよい）と合っています。

### 自由度が思ったより大きい

DINA の自由度は、素朴に $J(J+1)/2-p=210-71=139$ と計算すると合いません。

```python
for name, r in fits.items():
    df = r.m2(y)["df"].iloc[0]
    print(f"{name}: n_params {r.n_params}, df {df}, rank of Delta_2 {210 - df}")
```

```text:出力
DINA: n_params 71, df 155, rank of Delta_2 55
ACDM: n_params 93, df 138, rank of Delta_2 72
LLM: n_params 93, df 131, rank of Delta_2 79
RRUM: n_params 93, df 128, rank of Delta_2 82
GDINA: n_params 123, df 99, rank of Delta_2 111
```

5 つのモデルすべてで、$\boldsymbol{\Delta}_2$ の階数はパラメタ数より小さくなっています。階数がパラメタ数より小さいのは、1 次と 2 次の周辺だけではすべてのパラメタが決まらないためです。DINA では、[第 4 章](./04-dina-dino)で見た「区別できないクラスの組」の割合が、周辺からは決まりません。flexpydcm は階数を数えて自由度を求めます。R の GDINA パッケージは $J(J+1)/2-p$ のままなので、自由度と $p$ 値が違ってきます。

### 正しいモデルなら棄却されないか

生成データで確かめます。[第 4 章](./04-dina-dino)と同じ 15 項目の DINA から 1000 人のデータを作り、DINA（正しいモデル）と DINO（誤ったモデル）を当てはめます。

```python
qs = pd.DataFrame(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
     [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
     [1, 1, 1], [1, 1, 1], [1, 0, 0]],
    columns=["A1", "A2", "A3"],
    index=[f"item{j + 1:02d}" for j in range(15)],
)
sim = fx.simulate(fx.Model.uniform(fx.DINA(), q_matrix=qs), n_persons=1000, guessing=0.2, slip=0.1, seed=3)
pd.concat({
    name: fx.fit(fx.Model.uniform(m, q_matrix=qs), sim.responses).m2(sim.responses)
    for name, m in {"DINA (true)": fx.DINA(), "DINO": fx.DINO()}.items()
}).droplevel(1)
```

```text:出力
                  m2  df      p  rmsea  rmsea_5  rmsea_95  srmsr
DINA (true)   81.134  83  0.537  0.000    0.000     0.017  0.025
DINO         106.108  83  0.045  0.017    0.003     0.025  0.109
```

正しいモデルは棄却されず、RMSEA2 も 0 になります。誤った DINO は 5% 水準でかろうじて棄却されるだけで、RMSEA2 も 0.017 と目安の範囲に入ってしまいます。一方、SRMSR は 0.109 と大きく外れます。$M_2$ と RMSEA2 だけでは誤ったモデルを見逃すことがあるので、複数の指標を合わせて見ます。

## 項目の適合度

`res.item_fit(y)` は、項目ごとに、正答率の残差と、その項目と他の項目のペアのうち最も合っていないペアの残差を返します（Chen, de la Torre & Zhang, 2013）。ペアの残差は、相関をフィッシャーの $z$ 変換したものと、対数オッズ比の 2 種類で、どちらも標準誤差で割った $z$ 値です。

```python
item_fit = fits["LLM"].item_fit(y)
item_fit[["item", "z_proportion", "max_z_correlation", "adj_p_max_z_correlation",
          "max_z_log_odds_ratio", "adj_p_max_z_log_odds_ratio"]]
```

```text:出力
        item  z_proportion  max_z_correlation  adj_p_max_z_correlation  max_z_log_odds_ratio  \
0    R040Q02     1.060e-11              2.787                1.009e-01                 2.917   
1   R040Q03A    -2.205e-14              2.143                6.096e-01                 2.136   
2   R040Q03B     2.717e-04              2.669                1.445e-01                 3.107   
3    R040Q04    -2.764e-11              2.740                1.166e-01                 2.756   
4    R040Q06     9.093e-12              2.740                1.166e-01                 2.756   
5    R077Q02     1.806e-11              3.878                2.000e-03                 3.693   
6    R077Q04    -7.375e-15              1.717                1.000e+00                 1.710   
7    R077Q06    -2.079e-13              1.856                1.000e+00                 2.000   
8    R088Q01     6.663e-12              3.878                2.000e-03                 3.693   
9    R088Q07    -1.478e-14              3.169                2.909e-02                 3.157   
10   R110Q01     9.789e-12              3.782                2.957e-03                 3.136   
11   R110Q04     5.068e-12              3.782                2.957e-03                 3.365   
12   R110Q05     2.729e-12              2.974                5.576e-02                 2.840   
13   R110Q06     8.586e-12              3.720                3.783e-03                 3.365   
14   R216Q01     4.544e-12              4.096                7.977e-04                 3.657   
15   R216Q02     9.742e-12              3.745                3.433e-03                 3.711   
16  R216Q03T    -2.482e-12              3.745                3.433e-03                 3.711   
17   R216Q04    -1.157e-14              2.031                8.024e-01                 2.588   
18   R216Q06     1.432e-11              4.096                7.977e-04                 3.657   
19   R236Q01    -1.846e-14              2.574                1.913e-01                 2.680   

    adj_p_max_z_log_odds_ratio  
0                        0.067  
1                        0.622  
2                        0.036  
3                        0.111  
4                        0.111  
5                        0.004  
6                        1.000  
7                        0.865  
8                        0.004  
9                        0.030  
10                       0.033  
11                       0.015  
12                       0.086  
13                       0.015  
14                       0.005  
15                       0.004  
16                       0.004  
17                       0.183  
18                       0.005  
19                       0.140  
```

正答率の残差 `z_proportion` はほぼ 0 です。最尤推定では、項目ごとに切片にあたるパラメタがあるので、モデルの予測する正答率が観測された正答率にちょうど一致するためです。正答率の残差は、制約の強いモデル（項目パラメタを共通にしたモデルなど）でないと情報を持ちません。

一方、ペアの相関の残差は、半数の 10 項目で 5% 水準で有意です（`adj_p_...` は項目ごとに $J-1$ ペアで Holm 法の調整をした $p$ 値）。

## 項目ペアの適合度

どのペアが合っていないのかを `item_pair_fit` で見ます。

```python
pairs = fits["LLM"].item_pair_fit(y)
cols = ["item_1", "item_2", "correlation", "expected_correlation", "z_correlation", "adj_p_correlation"]
pairs.sort_values("p_correlation")[cols].head(8)
```

```text:出力
      item_1    item_2  correlation  expected_correlation  z_correlation  adj_p_correlation
178  R216Q01   R216Q06        0.480                 0.379          4.096              0.008
87   R077Q02   R088Q01        0.336                 0.228          3.878              0.020
145  R110Q01   R110Q04        0.312                 0.205          3.782              0.029
180  R216Q02  R216Q03T        0.435                 0.339          3.745              0.034
155  R110Q04   R110Q06        0.247                 0.139          3.720              0.037
126  R088Q01   R110Q04        0.293                 0.201          3.244              0.218
88   R077Q02   R088Q07        0.348                 0.261          3.169              0.282
175  R216Q01   R216Q02        0.368                 0.284          3.119              0.332
```

全 190 ペアで Holm 法の調整をしたうえで有意になるペアを数え、DINA と比べます。

```python
for name in ["DINA", "LLM"]:
    pf = fits[name].item_pair_fit(y)
    print(f"{name}: correlation {(pf['adj_p_correlation'] < 0.05).sum()} pairs, "
          f"log odds ratio {(pf['adj_p_log_odds_ratio'] < 0.05).sum()} pairs (of {len(pf)})")
```

```text:出力
DINA: correlation 18 pairs, log odds ratio 20 pairs (of 190)
LLM: correlation 5 pairs, log odds ratio 3 pairs (of 190)
```

LLM で合っていないペアには、明確な傾向がありそうです。上位のペアの多くは、R216Q01 と R216Q06、R110Q01 と R110Q04 のように、項目 ID の先頭（ユニット）が同じです。PISA の読解は、1 つの文章（ユニット）に複数の設問がつく形式です。同じ文章の設問どうしは、文章そのものへの親和性や興味を通じて、アトリビュートでは説明しきれない相関を持ちます（局所依存）。観測された相関がモデルの予測より大きい（`z_correlation` が正）のはそのためです。

```python
unit = lambda item: item[:4]
pairs["same unit"] = [unit(a) == unit(b) for a, b in zip(pairs["item_1"], pairs["item_2"])]
pairs.groupby("same unit")["z_correlation"].agg(["count", "mean"])
```

```text:出力
           count   mean
same unit              
False        160  0.540
True          30  1.708
```

同じユニットのペアでは、残差の $z$ 値が平均して正に偏っています。これは DCM の局所独立の仮定（アトリビュートが決まれば項目は独立）が、テストレット構造で崩れていることを示します。対処には、ユニットの効果を表すアトリビュートを Q 行列に足す、ユニットを 1 つの多値項目として扱う、などがあります。

190 ペアの $z$ 値を、項目 × 項目の図にします。黒い枠は、同じユニットの項目どうしのブロックです。

```python
items = list(q.index)
Z = pd.DataFrame(np.nan, index=items, columns=items)
for a, b, z in zip(pairs["item_1"], pairs["item_2"], pairs["z_correlation"]):
    Z.loc[a, b] = Z.loc[b, a] = z
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(Z.to_numpy(dtype=float), cmap="RdBu_r", vmin=-4, vmax=4)
ax.set_xticks(range(len(items)), items, rotation=90, fontsize=7)
ax.set_yticks(range(len(items)), items, fontsize=7)
units = [unit(i) for i in items]
starts = [k for k in range(len(items)) if k == 0 or units[k] != units[k - 1]] + [len(items)]
for s, e in zip(starts[:-1], starts[1:]):
    ax.add_patch(plt.Rectangle((s - 0.5, s - 0.5), e - s, e - s, fill=False, ec="black", lw=1.2))
fig.colorbar(im, ax=ax, label="z (residual correlation)")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/12-model-fit-1.png)

黒い枠の中に赤いマスが集まっています。とくに R110 と R216 のユニットの中には、濃い赤のペアがいくつもあります。枠の外にも R077Q02 と R088Q01 のように赤いペアはありますが、まとまってはいません。同じユニットの項目どうしが、アトリビュートだけでは説明できないほど似た答え方をされていることが、図からも分かります。

## 個人適合度

受検者ごとにも、モデルに合わない回答をしていないかを調べられます。`person_fit` は 2 つの指標を返します。

- **$l_z$**（Drasgow, Levine & Williams, 1985; Cui & Li, 2015）: 分類されたクラスの正答確率のもとでの対数尤度を標準化したもの。大きな負の値が、合っていないことを示します。
- **appropriateness**（Liu, Douglas & Henson, 2009）: 正答確率を、ある割合 $\rho$ で 1 に近づけた（カンニングや事前の漏洩を想定した）モデル（`high`）と、0 に近づけた（不注意を想定した）モデル（`low`）について、$\rho=0$ を尤度比検定します。

```python
person = fits["LLM"].person_fit(y)
person[["lz", "p_lz", "rho_high", "p_high", "rho_low", "p_low"]].head()
```

```text:出力
      lz       p_lz  rho_high     p_high  rho_low  p_low
0 -3.187  7.192e-04     0.636  4.320e-03    0.162  0.019
1 -1.142  1.267e-01     0.433  9.774e-02    0.197  0.090
2  0.964  8.324e-01     0.883  1.339e-02    0.000  0.500
3  1.612  9.465e-01     1.000  7.634e-04    0.000  0.500
4  1.135  8.719e-01     0.469  1.940e-01    0.000  0.500
```

$l_z$ の $p$ 値が 0.01 未満の人を数え、最も合っていない人の回答を見ます。

```python
print("lz p < 0.01:", (person["p_lz"] < 0.01).sum(), "of", len(person))
worst = person["lz"].idxmin()
print("person", worst, "classified as", "".join(map(str, fits["LLM"].score(y, method="MAP").loc[worst])))
pd.DataFrame({
    "response": y.loc[worst],
    "P(correct | class)": fits["LLM"].item_class_probs[:, fits["LLM"].posterior[worst].argmax()],
}).round(2).T
```

```text:出力
lz p < 0.01: 19 of 1095
person 1080 classified as 11111
                    R040Q02  R040Q03A  R040Q03B  R040Q04  R040Q06  R077Q02  R077Q04  R077Q06  \
response               1.00      1.00       1.0     1.00     1.00     0.00     1.00     0.00   
P(correct | class)     0.83      0.95       1.0     0.99     0.84     0.94     0.67     0.62   

                    R088Q01  R088Q07  R110Q01  R110Q04  R110Q05  R110Q06  R216Q01  R216Q02  \
response               0.00     1.00     1.00     0.00     1.00     0.00     1.00     1.00   
P(correct | class)     0.88     0.91     0.95     0.95     0.82     0.87     0.95     0.82   

                    R216Q03T  R216Q04  R216Q06  R236Q01  
response                0.00     1.00     1.00      0.0  
P(correct | class)      0.77     0.65     0.91      0.7  
```

この人は最上位のパタン `11111` に分類されていますが、正答確率が 0.87〜0.95 の項目を 4 つ（R077Q02, R088Q01, R110Q04, R110Q06）落としています。個人適合度は、こうした受検者の分類結果を個別に確かめる手がかりになります。ただし 1095 人に 1% 水準で検定すれば、モデルが正しくても 10 人ほどは有意になります。合っていない人を除外する根拠ではなく、見直す候補を探す手法として使います。

## まとめ

- 全 $2^J$ 通りの回答パタンを比べる完全情報の検定（$\chi^2$・$G^2$）は表が疎になって成り立たないため、1 次・2 次の周辺だけを比べる限定情報の $M_2$・RMSEA2・SRMSR を使う。RMSEA2 は 0.030 未満でとてもよい、0.045 未満でよい、SRMSR は 0.05 未満が目安。
- 周辺からすべてのパラメタが決まらないとき、flexpydcm は階数から自由度を求める（R の GDINA パッケージとは違う値になる）。
- 正答率の残差は最尤推定ではほぼ 0 になるので、項目ペアの残差を見る。
- PISA 読解では、同じユニット（文章）の項目ペアに残差が集まり、局所独立の仮定が崩れている。
- 個人適合度は、分類結果を見直すべき受検者を探す手法。

## 参考文献

- Chen, J., de la Torre, J., & Zhang, Z. (2013). Relative and absolute fit evaluation in cognitive diagnosis modeling. *Journal of Educational Measurement*, 50(2), 123–140.
- Cui, Y., & Li, J. (2015). Evaluating person fit for cognitive diagnostic assessment. *Applied Psychological Measurement*, 39(3), 223–238.
- Drasgow, F., Levine, M. V., & Williams, E. A. (1985). Appropriateness measurement with polychotomous item response models and standardized indices. *British Journal of Mathematical and Statistical Psychology*, 38(1), 67–86.
- Hansen, M., Cai, L., Monroe, S., & Li, Z. (2016). Limited-information goodness-of-fit testing of diagnostic classification item response models. *British Journal of Mathematical and Statistical Psychology*, 69(3), 225–252.
- Liu, Y., Douglas, J. A., & Henson, R. A. (2009). Testing person fit in cognitive diagnosis. *Applied Psychological Measurement*, 33(8), 579–598.
- Liu, Y., Tian, W., & Xin, T. (2016). An application of $M_2$ statistic to evaluate the fit of cognitive diagnostic models. *Journal of Educational and Behavioral Statistics*, 41(1), 3–26.
- Maydeu-Olivares, A. (2013). Goodness-of-fit assessment of item response theory models. *Measurement: Interdisciplinary Research and Perspectives*, 11(3), 71–101.
- Maydeu-Olivares, A., & Joe, H. (2005). Limited- and full-information estimation and goodness-of-fit testing in $2^n$ contingency tables: A unified framework. *Journal of the American Statistical Association*, 100(471), 1009–1020.
- Maydeu-Olivares, A., & Joe, H. (2006). Limited information goodness-of-fit testing in multidimensional contingency tables. *Psychometrika*, 71(4), 713–732.
