---
title: "DINA と DINO"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1L-PR5bnWcnInOqSOGHCpHLcU0MuJLAv5)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

項目モデルの最初は、最も単純でよく使われる DINA モデルと、その鏡写しの DINO モデルです。どちらも項目ごとにパラメタが 2 つしかなく、「当て推量」と「スリップ」という分かりやすい解釈を持ちます。

以降では、flexpydcm の `fit` 関数で生成データから真のパラメタが精度良く復元できることを確かめてから、PISA 読解に当てはめます。

## 準備

[第 1 章](./01-from-irt-to-dcm)と同じ PISA 2000 読解のデータを、正誤を `y_pisa`、Q 行列を `q_pisa` として読み込みます。読み込みのコードは毎章同じなので、折りたたんでおきます。

:::details パッケージとデータを読み込むコード

```python
%pip install -q flexpydcm rdata
```

```python
import jax
jax.config.update("jax_enable_x64", True)

import io
import itertools
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rdata
from scipy.special import logsumexp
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


y_pisa, q_pisa = load_pisa_reading()
```

:::

## DINA モデル

DINA は deterministic inputs, noisy "and" gate の略です（Junker & Sijtsma, 2001; de la Torre, 2009）。[第 2 章](./02-attributes-and-q-matrix)の理想反応

$$
\eta_{jc}=\prod_{k=1}^{K}\alpha_{ck}^{q_{jk}}
$$

が「決定的な入力」にあたり、項目の要求するアトリビュートを**すべて**習得しているとき（"and"）だけ 1 になります。正答確率は

$$
P(X_{ij}=1\mid\boldsymbol{\alpha}_c)=g_j^{\,1-\eta_{jc}}(1-s_j)^{\eta_{jc}}
$$

で、「雑音」を表す 2 つのパラメタを持ちます。

- **当て推量（guessing）パラメタ** $g_j$: 要求を満たしていないのに正答する確率。
- **スリップ（slip）パラメタ** $s_j$: 要求を満たしているのに誤答する確率。

DINA は、要求するアトリビュートのうち 1 つでも欠けていれば、いくつ欠けていても正答確率が同じ $g_j$ になるという強い仮定を置きます。あるアトリビュートの不足を他のアトリビュートで補えないので、**conjunctive**（非補償的）なモデルと呼ばれます。日本語の論文では「非補償的（あるいは conjunctive な）」と書かれることが多く（山口, 2024）、本書もこれに従います。

項目ごとのパラメタは $g_j$ と $s_j$ の 2 つだけなので、$J$ 項目なら $2J$ 個です。パラメタが少なく解釈しやすいことが DINA の長所で、仮定が強いことが短所です。

### flexpydcm での記述方法

flexpydcm は DINA を、[第 5 章](./05-gdina-link)で扱う G-DINA の特殊な場合として、次の形で表します。

$$
P_{jc}=\delta_{j0}+\delta_{j,12\cdots}\,\eta_{jc}
$$

切片 $\delta_{j0}$（`intercept`）が $g_j$ で、要求するアトリビュートすべての交互作用の係数 $\delta_{j,12\cdots}$ が $1-s_j-g_j$ です。したがって

$$
g_j=\delta_{j0},\qquad s_j=1-\delta_{j0}-\delta_{j,12\cdots}
$$

で当て推量とスリップに戻せます。推定結果からこの 2 つを取り出す関数を作っておきます。

```python
def guess_slip(res):
    """DINA の推定結果から項目ごとの当て推量 g とスリップ s を取り出す。"""
    p = res.parameters
    g = p[p["param"] == "intercept"].set_index("item")["estimate"]
    d = p[p["param"] != "intercept"].set_index("item")["estimate"]
    return pd.DataFrame({"g": g, "s": 1 - g - d})
```

## 生成データでパラメタリカバリを確認する

3 アトリビュート、15 項目のテストを作り、項目ごとに当て推量とスリップを 0.05〜0.30 の範囲でばらつかせます。

```python
q = pd.DataFrame(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
     [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
     [1, 1, 1], [1, 1, 1], [1, 0, 0]],
    columns=["A1", "A2", "A3"],
    index=[f"item{j + 1:02d}" for j in range(15)],
)
rng = np.random.default_rng(2026)
g_true = rng.uniform(0.05, 0.30, size=len(q))
s_true = rng.uniform(0.05, 0.30, size=len(q))
spec = fx.Model.uniform(fx.DINA(), q_matrix=q)
print(fx.check_identifiability(q, model="dina"))
```

```text:出力
QMatrixIdentifiability(strict=True, generic=True, conditions={'completeness': True, 'distinctness': True, 'repetition': True})
```

この Q 行列は、各アトリビュートを単独で要求する項目があり（完全性）、DINA で厳密に識別できます。受検者数を 200、1000、4000 と変えて、推定値と真の値のずれ（RMSE）を比べます。

```python
rows = []
fits = {}
for n in [200, 1000, 4000]:
    sim = fx.simulate(spec, n_persons=n, guessing=g_true, slip=s_true, seed=n)
    res = fx.fit(spec, sim.responses, se=None)
    gs = guess_slip(res)
    fits[n] = gs
    rows.append({
        "N": n,
        "RMSE(g)": np.sqrt(np.mean((gs["g"].to_numpy() - g_true) ** 2)),
        "RMSE(s)": np.sqrt(np.mean((gs["s"].to_numpy() - s_true) ** 2)),
    })
pd.DataFrame(rows)
```

```text:出力
      N  RMSE(g)  RMSE(s)
0   200    0.042    0.044
1  1000    0.021    0.023
2  4000    0.007    0.015
```

受検者数が増えるほどずれが小さくなります。最尤推定量の標準誤差は $1/\sqrt{N}$ に比例するので、受検者数が 4 倍ならずれはおよそ半分が目安です。乱数による揺れがあるので、ちょうど半分にはなりません。N = 1000 の推定値を真の値と並べて図にします。

```python
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, name, true in zip(axes, ["g", "s"], [g_true, s_true]):
    ax.scatter(true, fits[1000][name], s=20)
    ax.plot([0, 0.35], [0, 0.35], color="gray", lw=1)
    ax.set_xlabel(f"true {name}")
    ax.set_ylabel(f"estimated {name}")
    ax.set_title(f"N = 1000: {name}")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/04-dina-dino-1.png)

## DINO モデル

**DINO**（deterministic input, noisy "or" gate; Templin & Henson, 2006）は、項目の要求するアトリビュートの**どれか 1 つ**を習得していれば要求を満たすとみなすモデルです。

$$
\omega_{jc}=1-\prod_{k=1}^{K}(1-\alpha_{ck})^{q_{jk}},\qquad
P(X_{ij}=1\mid\boldsymbol{\alpha}_c)=g_j^{\,1-\omega_{jc}}(1-s_j)^{\omega_{jc}}
$$

あるアトリビュートの不足を別のアトリビュートで補えるので、**disjunctive**（補償的）なモデルです。もともとは心理臨床の診断（ある障害の診断基準のうち、いくつかの症状のどれかがあればよい）のために提案されました。学力テストでは、同じ問題に複数の解き方があり、どれか 1 つができれば解ける、という場面に合います。

flexpydcm では `fx.DINO()` で使えます。パラメタの名前は `A1|A3` のように「または」の記号で表示されます。

```python
spec_dino = fx.Model.uniform(fx.DINO(), q_matrix=q)
sim = fx.simulate(spec_dino, n_persons=2000, guessing=g_true, slip=s_true, seed=7)
res_dino = fx.fit(spec_dino, sim.responses, se=None)
res_dino.parameters.head(4)
```

```text:出力
     item      param  estimate  se
0  item01  intercept     0.111 NaN
1  item01         A1     0.627 NaN
2  item02  intercept     0.195 NaN
3  item02         A2     0.632 NaN
```

DINA で生成したデータに DINO を当てはめる（あるいはその逆の）と、何が起きるかを確かめます。

```python
sim_dina = fx.simulate(spec, n_persons=2000, guessing=g_true, slip=s_true, seed=7)
for name, model in [("DINA", fx.DINA()), ("DINO", fx.DINO())]:
    r = fx.fit(fx.Model.uniform(model, q_matrix=q), sim_dina.responses, se=None)
    print(f"{name}: loglik = {r.loglik:.1f}, BIC = {r.bic:.1f}")
```

```text:出力
DINA: loglik = -17180.1, BIC = 34641.4
DINO: loglik = -18395.6, BIC = 37072.5
```

正しい DINA のほうが対数尤度が大きく、BIC が小さくなります。パラメタ数は同じなので、どちらが「当てはまる形」かは、対数尤度の差だけで判断できます。モデル比較の詳しい方法は[第 11 章](./11-model-comparison)で扱います。

## PISA 読解に DINA を当てはめる

```python
spec_pisa = fx.Model.uniform(fx.DINA(), q_matrix=q_pisa)
res_pisa = fx.fit(spec_pisa, y_pisa)
print(res_pisa.summary())
```

```text:出力
Diagnostic classification model, EM (DINA)
  persons: 1095  items: 20  attributes: 5
  latent distribution: Saturated  permitted patterns: 32 of 32
  iterations: 423  converged: True
  log-likelihood: -12222.3998  parameters: 71
  AIC: 24586.80  BIC: 24941.69
  attribute prevalence: A1=0.622, A2=0.665, A3=0.723, A4=0.773, A5=0.654
IdentificationWarning: The standard errors of 9 of 71 free parameters cannot be computed: the information matrix is not positive definite there (log(00000/11111), log(00001/11111), log(00010/11111), log(00100/11111), log(00101/11111) and 4 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
```

`IdentificationWarning` は、9 個のクラスの割合の標準誤差が計算できないことを知らせています。DINA ではデータから区別できないクラスがあるためで、このあと確かめます。

項目ごとの当て推量とスリップを見ます。

```python
gs_pisa = guess_slip(res_pisa)
gs_pisa.assign(q=q_pisa.astype(str).agg("".join, axis=1)).sort_values("g", ascending=False)
```

```text:出力
              g      s      q
item                         
R110Q01   0.642  0.060  11001
R110Q04   0.600  0.054  10100
R110Q06   0.549  0.151  01100
R040Q04   0.529  0.061  01110
R077Q04   0.430  0.353  11100
R077Q02   0.428  0.059  11000
R040Q02   0.413  0.232  10100
R110Q05   0.400  0.189  10000
R088Q01   0.357  0.169  01100
R040Q06   0.289  0.228  10100
R216Q01   0.284  0.075  01000
R040Q03A  0.250  0.245  10110
R077Q06   0.238  0.408  01001
R088Q07   0.232  0.166  01001
R216Q06   0.224  0.129  01010
R216Q02   0.214  0.227  10001
R236Q01   0.199  0.346  10100
R216Q04   0.093  0.436  01100
R040Q03B  0.075  0.467  00011
R216Q03T  0.059  0.346  01100
```

当て推量が 0.4 以上の項目が 8 つあります。要求を満たしていない受検者でも半分近くが正答するということで、DINA の「要求を満たすか満たさないか」の 2 段階では、この項目の難しさの構造をとらえきれていない可能性があります。G-DINA（[第 5 章](./05-gdina-link)）との比較で確かめます。

### 区別できないパタンはどう扱われるか

[第 2 章](./02-attributes-and-q-matrix)で、PISA の Q 行列では `00000`・`00001`・`00010`・`00100`・`00101`・`00110` の 6 パタンが同じ理想反応を持つことを見ました。DINA ではこれらはデータから区別できません。推定されたパタンの割合を見ると、6 つにまったく同じ値が入っています。

```python
cls = res_pisa.classes.set_index("pattern")["proportion"]
same = ["00000", "00001", "00010", "00100", "00101", "00110"]
cls[same]
```

```text:出力
pattern
00000    0.049
00001    0.049
00010    0.049
00100    0.049
00101    0.049
00110    0.049
Name: proportion, dtype: float64
```

これは EM が 6 パタンに同じ初期値を与え、データが 6 つを区別する情報を持たないので、同じ値のまま収束したためです。6 つの割合の**合計**はデータで決まりますが、内訳はいくらでも変えられます。実際に、内訳を偏らせても対数尤度が変わらないことを、[第 3 章](./03-general-form)と同じ手計算で確かめます。

```python
def loglik(P, pi, X):
    log_joint = X @ np.log(P) + (1 - X) @ np.log(1 - P) + np.log(pi)
    return logsumexp(log_joint, axis=1).sum()


labels = res_pisa.classes["pattern"].tolist()
idx = [labels.index(p) for p in same]
pi_alt = res_pisa.class_probs.copy()
total = pi_alt[idx].sum()
pi_alt[idx] = total * np.array([0.9, 0.02, 0.02, 0.02, 0.02, 0.02])

X = y_pisa.to_numpy()
P = res_pisa.item_class_probs
print(loglik(P, res_pisa.class_probs, X), loglik(P, pi_alt, X))
```

```text:出力
-12222.399821008526 -12222.399821008526
```

対数尤度は完全に同じです。DINA で PISA を分析して「A3・A4・A5 のうちどれを習得しているか」を、A1 と A2 を習得していない受検者について報告しても、その内訳はデータではなく推定の都合で決まっています。報告する前に Q 行列の識別性（[第 2 章](./02-attributes-and-q-matrix)）を確かめる必要があるのは、このためです。

## まとめ

- DINA は要求するアトリビュートを**すべて**習得しているかで正答確率が $g_j$ と $1-s_j$ に分かれる conjunctive（非補償的）なモデル。
- DINO は**どれか 1 つ**を習得していればよい disjunctive（補償的）なモデル。
- flexpydcm の DINA は切片 $=g_j$、交互作用の係数 $=1-s_j-g_j$ で表される。
- 識別できない Q 行列では、区別できないパタンの間の割合の内訳は、データからは決まらない。

:::message
関連するチュートリアル: 「チュートリアル 1: 項目モデルの選択」。
:::

## 参考文献

- de la Torre, J. (2009). DINA model and parameter estimation: A didactic. *Journal of Educational and Behavioral Statistics*, 34(1), 115–130.
- Junker, B. W., & Sijtsma, K. (2001). Cognitive assessment models with few assumptions, and connections with nonparametric item response theory. *Applied Psychological Measurement*, 25(3), 258–272.
- Templin, J. L., & Henson, R. A. (2006). Measurement of psychological disorders using cognitive diagnosis models. *Psychological Methods*, 11(3), 287–305.
