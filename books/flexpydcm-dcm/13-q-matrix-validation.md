---
title: "Q 行列の検証と推定"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1oodUy78msSLEWpKCOp7FU_COFA06gE8K)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

Q 行列は専門家が作るものですが、専門家の判断がいつも正しいとは限りません。Q 行列が間違っていると、項目パラメタも分類も歪みます。この章では、データを使って Q 行列を点検する方法（Q 行列の検証; Q-matrix validation）と、データから Q 行列そのものを推定する方法を扱います。次の[第 14 章](./14-llm-q-matrix)では、大規模言語モデル（LLM）に Q 行列を作らせる、2025 年前後からよく見られているアプローチを見ていきます。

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


## PVAF による検証

de la Torre & Chiu (2016) の方法を説明します。G-DINA を当てはめると、各項目について「クラスごとの正答確率」が得られます。項目 $j$ の q ベクトルの候補 $\boldsymbol{q}$ を 1 つ決めると、クラスは「$\boldsymbol{q}$ が求めるアトリビュートの習得パタン」でグループに分かれます。グループごとの正答確率 $\hat P_{jg}$ のばらつき

$$
\varsigma^2_{j\boldsymbol{q}}=\sum_g w_g\bigl(\hat P_{jg}-\bar P_j\bigr)^2
$$

は、その候補が正答確率の違いをどれだけ説明するかを表します（$w_g$ はグループの割合）。すべてのアトリビュートを求める $\boldsymbol{q}=\boldsymbol{1}$ のときに最大になるので、その比

$$
\mathrm{PVAF}_{j\boldsymbol{q}}=\varsigma^2_{j\boldsymbol{q}}\big/\varsigma^2_{j\boldsymbol{1}}
$$

を「説明される分散の割合」（proportion of variance accounted for）と呼びます。PVAF が閾値 $\epsilon$（既定 0.95）を超える候補のうち、アトリビュートの数が最も少ないものを提案します。

### 実行例

[第 4 章](./04-dina-dino)の 15 項目の Q 行列から DINA のデータを作り、わざと 3 項目の q ベクトルを間違えて G-DINA を推定します。

```python
qs = pd.DataFrame(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
     [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
     [1, 1, 1], [1, 1, 1], [1, 0, 0]],
    columns=["A1", "A2", "A3"],
    index=[f"item{j + 1:02d}" for j in range(15)],
)
sim = fx.simulate(fx.Model.uniform(fx.DINA(), q_matrix=qs), n_persons=1000, guessing=0.2, slip=0.1, seed=5)

q_wrong = qs.copy()
q_wrong.loc["item04"] = [1, 1, 0]   # 正しくは 100（A2 を余計に足した）
q_wrong.loc["item08"] = [1, 0, 0]   # 正しくは 101（A3 を落とした）
q_wrong.loc["item11"] = [0, 1, 1]   # 正しくは 101（A1 と A2 を取り違えた）

res_wrong = fx.fit(fx.Model.uniform(fx.GDINA(), q_matrix=q_wrong), sim.responses)
val = res_wrong.validate_q_matrix(sim.responses)        # 既定は method="pvaf"
val.changed
```

```text:出力
     item attribute  original  suggested
0  item04        A2         1          0
1  item08        A3         0          1
2  item11        A1         0          1
3  item11        A2         1          0
```

3 項目の間違いがすべて見つかり、提案された Q 行列は正しい Q 行列と一致します。

```python
print("suggested == true:", (val.q_matrix == qs).all().all())
pv = val.pvaf
pv[pv["item"] == "item08"].sort_values("pvaf", ascending=False)
```

```text:出力
suggested == true: True
      item pattern   variance   pvaf
55  item08     111  5.606e-02  1.000
53  item08     101  5.429e-02  0.969
52  item08     110  2.330e-02  0.416
49  item08     100  2.313e-02  0.413
54  item08     011  1.554e-02  0.277
51  item08     001  1.472e-02  0.263
50  item08     010  2.722e-04  0.005
```

item08 では、正しい `101` の PVAF がすでに 0.95 を超え、それより少ないアトリビュートの候補は大きく下回ります。

3 項目について、候補の q ベクトルを PVAF の小さい順に並べて描きます。GDINA パッケージで mesa plot と呼ばれている図です。

```python
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for ax, item in zip(axes, ["item04", "item08", "item11"]):
    d = pv[pv["item"] == item].sort_values("pvaf")
    ax.plot(d["pattern"], d["pvaf"], marker="o")
    ax.axhline(0.95, color="gray", ls="--", lw=1)
    wrong = "".join(map(str, q_wrong.loc[item]))
    true = "".join(map(str, qs.loc[item]))
    ax.set_title(f"{item}: specified {wrong}, true {true}")
    ax.set_xlabel("q-vector")
axes[0].set_ylabel("PVAF")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/13-q-matrix-validation-1.png)

どの項目でも、PVAF は正しい q ベクトルのところで点線（0.95）を超え、そこから右は平坦な形状（mesa）になります。アトリビュートを足すほど PVAF は大きくなるので、フラットな直線上の候補のうちアトリビュートの最も少ないもの、つまり線分の左端が提案されます。item04 では、指定した `110` もフラットな直線上にありますが、`100` が左端なので、A2 は不要と判断されます。

### flexpydcm で実行可能な方法

flexpydcm には 3 つの検証方法があります。

- `method="pvaf"`: 上の方法（de la Torre & Chiu, 2016）。閾値 $\epsilon$ に結果が依存します。
- `method="stepwise_wald"`: PVAF の最も大きいアトリビュートから始め、Wald 検定で有意なアトリビュートを 1 つずつ足し、有意でなくなったものを外します（Ma & de la Torre, 2020）。
- `method="hull"`: アトリビュートの数ごとに最もよい候補の当てはまり（PVAF か McFadden の擬似 $R^2$）を並べ、凸包の「ひじ」にあたる候補を選びます（Nájera et al., 2021）。閾値を設定しなくても分析できます。

```python
for method in ["pvaf", "stepwise_wald", "hull"]:
    v = res_wrong.validate_q_matrix(sim.responses, method=method)
    wrong = (v.q_matrix != qs).to_numpy().sum()
    print(f"{method:14s} changes {len(v.changed)}, entries still wrong {wrong}")
```

```text:出力
pvaf           changes 4, entries still wrong 0
stepwise_wald  changes 4, entries still wrong 0
hull           changes 6, entries still wrong 2
```

PVAF と段階的 Wald 検定は正しい Q 行列に戻します。Hull 法は間違いを直したうえで、3 つのアトリビュートを求める item13 と item14 から A2 を外してしまいました。DINA のデータでは、3 つすべてを求める項目の正答確率は「全部習得」とそれ以外の 2 段階しかなく、どのアトリビュートを外しても分散はあまり減りません。どの方法にも、得意な場面と苦手な場面があります。

## PISA 読解で検証する

PISA 読解の Q 行列（Chen & Chen, 2016）に 3 つの方法を当てはめます。

```python
res_g = fx.fit(fx.Model.uniform(fx.GDINA(), q_matrix=q), y, method=fx.EM(max_iter=5000), se="opg")
suggested = {m: res_g.validate_q_matrix(y, method=m) for m in ["pvaf", "stepwise_wald", "hull"]}
pd.concat({m: v.changed for m, v in suggested.items()}).droplevel(1)
```

```text:出力
IdentificationWarning: The standard errors of 1 of 123 free parameters cannot be computed: the information matrix is not positive definite there (log(11100/11111)). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
                   item attribute  original  suggested
pvaf            R077Q02        A2         1          0
pvaf            R077Q02        A3         0          1
pvaf            R110Q05        A3         0          1
pvaf            R110Q06        A1         0          1
pvaf           R216Q03T        A3         1          0
pvaf           R216Q03T        A5         0          1
pvaf            R216Q06        A4         1          0
stepwise_wald   R077Q02        A2         1          0
stepwise_wald   R077Q02        A3         0          1
stepwise_wald   R077Q04        A2         1          0
stepwise_wald   R110Q01        A2         1          0
stepwise_wald   R110Q06        A1         0          1
stepwise_wald   R110Q06        A2         1          0
stepwise_wald  R216Q03T        A3         1          0
stepwise_wald  R216Q03T        A5         0          1
stepwise_wald   R216Q06        A4         1          0
hull            R040Q02        A4         0          1
hull            R077Q02        A2         1          0
hull            R077Q04        A4         0          1
hull            R088Q01        A1         0          1
hull            R088Q01        A4         0          1
hull            R110Q04        A2         0          1
hull           R216Q03T        A1         0          1
hull           R216Q03T        A4         0          1
hull            R216Q04        A4         0          1
hull            R216Q06        A4         1          0
```

3 つの方法が一致して提案するのは、R077Q02 から A2 を外すことと、R216Q06 から A4 を外すことの 2 つだけです。それ以外の提案は方法によって違い、R216Q03T のように、PVAF と Wald では「A3 を A5 に替える」、Hull 法では「A1 と A4 を足す」と、まったく違う提案をする項目もあります。

A4（[第 1 章](./01-from-irt-to-dcm)で推定がおかしな形になり、[第 6 章](./06-reduced-models)で、ほぼ R040Q03B 1 項目で分類が決まっていると分かったアトリビュート）に注目すると、PVAF と Wald は R216Q06 から A4 を外して、A4 を測る項目を 4 から 3 に減らします。Hull 法は逆に、5 つの項目に A4 を足します。

```python
pd.DataFrame({m: v.q_matrix.sum() for m, v in suggested.items()}).assign(original=q.sum())
```

```text:出力
    pvaf  stepwise_wald  hull  original
A1    11             11    12        10
A2    11              8    12        12
A3    12             11    11        11
A4     3              3     8         4
A5     6              6     5         5
```

提案された Q 行列で LLM を推定し直し、元の Q 行列と比べます。

```python
rows = {}
for name, qm in {"original": q, **{m: v.q_matrix for m, v in suggested.items()}}.items():
    r = fx.fit(fx.Model.uniform(fx.LLM(), q_matrix=qm), y)
    fit = r.m2(y)
    rows[name] = {"loglik": r.loglik, "n_params": r.n_params, "BIC": r.bic,
                  "RMSEA2": fit["rmsea"].iloc[0], "SRMSR": fit["srmsr"].iloc[0]}
pd.DataFrame(rows).T
```

```text:出力
                  loglik  n_params        BIC  RMSEA2  SRMSR
original      -11971.942      93.0  24594.745   0.030  0.040
pvaf          -11925.942      94.0  24509.745   0.028  0.034
stepwise_wald -11938.885      90.0  24507.637   0.028  0.036
hull          -11938.985      99.0  24570.822   0.031  0.039
```

どの提案も BIC を下げます。PVAF と Wald の提案では BIC が 85 ほど下がり、RMSEA2 と SRMSR も少し下がります。Hull 法の提案は BIC の下がり方が小さく、RMSEA2 はむしろ少し上がります。

ここで大事なのは、データから提案された変更をそのまま採用しないことです。検証の結果は「この項目の q ベクトルを見直す価値がある」という手がかりで、採用するかどうかは項目の内容に照らして専門家が判断します。R216Q06 から A4 を外す提案は、3 つの方法が一致しているので、内容を見直す第一候補です。一方で、A4 を 3 項目だけで測ることになるので、A4 の分類はますます不安定になります。データに合わせて Q 行列を変えるほど、同じデータで評価した当てはまりは楽観的になることにも注意します。

## データから Q 行列を推定する

Q 行列の候補がまったくないとき、データだけから推定する方法もあります。`fx.estimate_q_matrix` は 3 つの方法を持ちます。

- `StochasticVB(seed=...)`: DINA を仮定し、Q 行列の要素も確率変数として変分ベイズで推定します（Oka & Okada, 2023）。
- `PenalizedEM(seed=...)`: 各項目に全アトリビュートの飽和ロジットモデルを置き、罰則つき尤度で不要な係数を 0 にします（Chen et al., 2015）。DINA を仮定しません。
- `FactorLoading()`: 探索的因子分析の負荷量を 0/1 に切ります（Wang et al., 2018）。

推定された Q 行列のアトリビュートの順番は任意なので、比べるときは `fx.align_q_matrix` で正しい Q 行列に列をそろえます。

```python
methods = {"StochasticVB": fx.StochasticVB(seed=0), "PenalizedEM": fx.PenalizedEM(seed=0), "FactorLoading": fx.FactorLoading()}
for name, method in methods.items():
    est = fx.estimate_q_matrix(sim.responses, n_attributes=3, method=method)
    aligned, order = fx.align_q_matrix(est.q_matrix, qs)
    print(f"{name:14s} entries different from the true Q: {(aligned != qs).to_numpy().sum()} of {qs.size}")
```

```text:出力
StochasticVB   entries different from the true Q: 0 of 45
PenalizedEM    entries different from the true Q: 0 of 45
FactorLoading  entries different from the true Q: 2 of 45
```

生成データでは、StochasticVB と PenalizedEM が Q 行列を完全に復元し、FactorLoading は 2 か所間違えます。

PISA 読解ではどうでしょうか。アトリビュートの数を 5 として推定し、専門家の Q 行列と比べます（2 分ほどかかります）。

```python
for name, method in methods.items():
    est = fx.estimate_q_matrix(y, n_attributes=5, method=method)
    aligned, _ = fx.align_q_matrix(est.q_matrix, q)
    agree = (aligned == q).to_numpy().mean()
    print(f"{name:14s} agreement with the expert Q: {agree:.2f}")
```

```text:出力
StochasticVB   agreement with the expert Q: 0.64
PenalizedEM    agreement with the expert Q: 0.60
FactorLoading  agreement with the expert Q: 0.66
```

一致率は 6 割ほどにとどまります。実データでは、データから推定した Q 行列が専門家の Q 行列を再現することはまずありません。推定された「アトリビュート」は、データの相関構造をよく説明する次元であって、専門家が意図した読解の技能とは限らないからです。[第 12 章](./12-model-fit)で見たユニット（文章）ごとの相関が、アトリビュートとして拾われることもあります。データからの推定は、専門家の Q 行列を作る代わりではなく、それを点検する材料として使うのが現実的です。

## まとめ

- Q 行列の検証は、G-DINA の推定結果から、各項目の q ベクトルの候補がクラス間の正答確率の違いをどれだけ説明するか（PVAF）で判断する。
- `validate_q_matrix` の 3 つの方法（PVAF・段階的 Wald・Hull 法）は、生成データでは間違いをよく見つけるが、実データでは提案が食い違うことが多い。
- 提案は見直しの手がかりで、採用は項目の内容に照らして判断する。PISA 読解では、3 つの方法が一致して R077Q02 の A2 と R216Q06 の A4 を外すことを提案した。
- `estimate_q_matrix` はデータだけから Q 行列を推定する。生成データではよく復元できるが、PISA 読解では専門家の Q 行列との一致は 6 割ほど。

## 参考文献

- Chen, H., & Chen, J. (2016). Exploring reading comprehension skill relationships through the G-DINA model. *Educational Psychology*, 36(6), 1049–1064.
- Chen, Y., Liu, J., Xu, G., & Ying, Z. (2015). Statistical analysis of Q-matrix based diagnostic classification models. *Journal of the American Statistical Association*, 110(510), 850–866.
- de la Torre, J., & Chiu, C.-Y. (2016). A general method of empirical Q-matrix validation. *Psychometrika*, 81(2), 253–273.
- Ma, W., & de la Torre, J. (2020). An empirical Q-matrix validation method for the sequential generalized DINA model. *British Journal of Mathematical and Statistical Psychology*, 73(1), 142–163. https://doi.org/10.1111/bmsp.12156
- Nájera, P., Sorrel, M. A., de la Torre, J., & Abad, F. J. (2021). Balancing fit and parsimony to improve Q-matrix validation. *British Journal of Mathematical and Statistical Psychology*, 74(S1), 110–130. https://doi.org/10.1111/bmsp.12228
- Oka, M., & Okada, K. (2023). Scalable Bayesian approach for the DINA Q-matrix estimation combining stochastic optimization and variational inference. *Psychometrika*, 88(1), 302–331. https://doi.org/10.1007/s11336-022-09884-4
- Wang, W., Song, L., & Ding, S. (2018). An exploratory discrete factor loading method for Q-matrix specification in cognitive diagnostic models. In *Quantitative Psychology* (pp. 351–362). Springer. https://doi.org/10.1007/978-3-319-77249-3_29
