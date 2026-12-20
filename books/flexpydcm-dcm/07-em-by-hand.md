---
title: "EM を自分で書く"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1IN2kX9SbRf9isKNQT-1Hx7d8gsE5qJpG)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

DCM の周辺尤度は、潜在クラスについての和の対数を含むので、直接最大化するのは面倒です。そこで使われるのが EM アルゴリズムです。この章では DINA の EM を NumPy で書き、flexpydcm と同じ答えになることを確かめます。実際にテストデータを分析するときに、自分で作成したプログラムをそのまま使うこともあるかもしれませんが、初期値、収束基準、例外処理など、様々な配慮をする必要があり、本書で書いた単純なアルゴリズムではうまく動作しないことがほとんどです。ここではあくまでアルゴリズムを理解する補助として用いるために、簡易化した関数を用意しました。そのうえで、収束の判定、確率の境界、局所解と多重スタートという、実際の推定でつまずきやすい点を PISA 読解で見ていきます。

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


y, q = load_pisa_reading()
```

:::

## EM アルゴリズムの考え方

もし受検者一人ひとりのアトリビュート習得パタンが分かっていれば、推定は簡単です。DINA なら、要求を満たしていない受検者の正答率が $g_j$、満たしている受検者の誤答率が $s_j$、各パタンの人数の割合が $\pi_c$ の最尤推定値になります。

実際にはパタンは分からないので、EM アルゴリズムは次の 2 つを交互に繰り返します（Dempster et al., 1977; de la Torre, 2009）。

**E ステップ**: 今のパラメタで、受検者 $i$ がパタン $c$ である事後確率 $w_{ic}=P(\boldsymbol{\alpha}_c\mid\boldsymbol{x}_i)$ を計算する（[第 3 章](./03-general-form)）。そこから、パタン $c$ の「期待度数」と、そのうち項目 $j$ に正答した「期待度数」を作る。

$$
I_c=\sum_{i=1}^{N}w_{ic},\qquad R_{jc}=\sum_{i=1}^{N}w_{ic}\,x_{ij}
$$

**M ステップ**: 期待度数を本当の人数のように扱って、パラメタを最尤推定する。DINA では、理想反応 $\eta_{jc}$ が 0 のクラスと 1 のクラスにまとめて

$$
\hat g_j=\frac{\sum_{c:\eta_{jc}=0}R_{jc}}{\sum_{c:\eta_{jc}=0}I_c},\qquad
1-\hat s_j=\frac{\sum_{c:\eta_{jc}=1}R_{jc}}{\sum_{c:\eta_{jc}=1}I_c},\qquad
\hat\pi_c=\frac{I_c}{N}
$$

です。G-DINA でも同じで、縮約パタンごとに $R_{jc}/I_c$ をまとめたものが正答確率の推定値になります。M ステップが閉じた式で書けることが、DCM の EM が速い理由です。

EM は 1 回の反復ごとに対数尤度を必ず増やす（減らさない）ことが知られています。

## NumPy による EM アルゴリズム（`dina_em`）

```python
def dina_em(X, Q, tol=1e-5, max_iter=2000, bound=1e-4):
    """DINA モデルの周辺最尤推定（EM アルゴリズム）。"""
    N, J = X.shape
    K = Q.shape[1]
    patterns = np.array(list(itertools.product([0, 1], repeat=K)))     # (C, K)
    eta = (patterns @ Q.T == Q.sum(axis=1)).astype(float)               # (C, J)

    # starting values
    g = np.full(J, 0.2)
    s = np.full(J, 0.2)
    pi = np.full(len(patterns), 1 / len(patterns))
    history, changes = [], []

    for it in range(1, max_iter + 1):
        P = (g + (1 - s - g) * eta).T                                   # (J, C)
        # E-step
        log_joint = X @ np.log(P) + (1 - X) @ np.log(1 - P) + np.log(pi)
        log_marg = logsumexp(log_joint, axis=1, keepdims=True)
        history.append(log_marg.sum())
        w = np.exp(log_joint - log_marg)                                # (N, C)
        I = w.sum(axis=0)                                               # (C,)
        R = X.T @ w                                                     # (J, C)
        # M-step
        E = eta.T                                                       # (J, C)
        g_new = (R * (1 - E)).sum(axis=1) / ((1 - E) @ I)
        p1 = (R * E).sum(axis=1) / (E @ I)
        g_new = np.clip(g_new, bound, 1 - bound)
        s_new = np.clip(1 - p1, bound, 1 - bound)
        pi_new = I / N
        change = max(np.abs(g_new - g).max(), np.abs(s_new - s).max(), np.abs(pi_new - pi).max())
        changes.append(change)
        g, s, pi = g_new, s_new, pi_new
        if change < tol:
            break
    return {"g": g, "s": s, "pi": pi, "loglik": history[-1], "n_iter": it, "history": history, "changes": changes}
```

`(R * (1 - E)).sum(axis=1)` が $\sum_{c:\eta_{jc}=0}R_{jc}$、`(1 - E) @ I` が $\sum_{c:\eta_{jc}=0}I_c$ です。M ステップの式をそのまま書き写しています。

PISA 読解で動かして、flexpydcm と比べます。

```python
X = y.to_numpy().astype(float)
Q = q.to_numpy()

mine = dina_em(X, Q)
res = fx.fit(fx.Model.uniform(fx.DINA(), q_matrix=q), y, se=None)

print(f"by hand   : loglik = {mine['loglik']:.4f}, iterations = {mine['n_iter']}")
print(f"flexpydcm : loglik = {res.loglik:.4f}, iterations = {res.n_iter}")
```

```text:出力
by hand   : loglik = -12222.3999, iterations = 423
flexpydcm : loglik = -12222.3998, iterations = 423
```

対数尤度が一致しました。項目パラメタも比べます。

```python
p = res.parameters
g_fx = p[p["param"] == "intercept"]["estimate"].to_numpy()
d_fx = p[p["param"] != "intercept"]["estimate"].to_numpy()
compare = pd.DataFrame({"g (hand)": mine["g"], "g (fx)": g_fx,
                        "s (hand)": mine["s"], "s (fx)": 1 - g_fx - d_fx}, index=q.index)
print(np.abs(compare["g (hand)"] - compare["g (fx)"]).max(),
      np.abs(compare["s (hand)"] - compare["s (fx)"]).max())
compare.head()
```

```text:出力
1.326425080883098e-12 2.7400304247748863e-13
          g (hand)  g (fx)  s (hand)  s (fx)
R040Q02      0.413   0.413     0.232   0.232
R040Q03A     0.250   0.250     0.245   0.245
R040Q03B     0.075   0.075     0.467   0.467
R040Q04      0.529   0.529     0.061   0.061
R040Q06      0.289   0.289     0.228   0.228
```

差は $10^{-12}$ 程度で、反復回数（423 回）まで同じです。flexpydcm の DINA も、同じ初期値から同じ更新を繰り返していると考えられます。

対数尤度の動きを図にすると、EM が単調に対数尤度を増やし、最初の数十回で大きく増えてから、ゆっくり頭打ちになる様子が分かります。

```python
h = np.array(mine["history"])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
axes[0].plot(h)
axes[0].set_xlabel("iteration")
axes[0].set_ylabel("log-likelihood")
axes[1].semilogy(h[-1] - h[:-1] + 1e-12)
axes[1].set_xlabel("iteration")
axes[1].set_ylabel("distance to final log-likelihood")
plt.tight_layout()
plt.show()
print("monotone:", np.all(np.diff(h) >= -1e-8))
```

```text:出力
monotone: True
```

![出力図](/images/flexpydcm-dcm/07-em-by-hand-1.png)

右の図の縦軸は対数尺度で、最終値までの距離が直線的に減っています。EM の収束は、終盤で一定の比率ずつしか近づかない「一次収束」です。この比率が 1 に近いと、収束に多くの反復が必要になります。

## 収束の判定

flexpydcm の `EM(tol=1e-5)` は、反復の前後で、項目の正答確率とクラスの割合の変化の最大値が `tol` を下回ったら収束とみなします。上の `dina_em` も同じ判定です。対数尤度の変化で判定するソフトウェアもあり、同じ `tol` でも止まる位置が違うことに注意してください。

`dina_em` で、反復ごとの「パラメタの変化の最大値」と「対数尤度の増え方」を描くと、収束の判定がどこで効いたかが見えます。

```python
ch = np.array(mine["changes"])
dl = np.diff(mine["history"])
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.semilogy(np.arange(1, len(ch) + 1), ch, label="max change of parameters")
ax.semilogy(np.arange(2, len(dl) + 2), dl, label="increase of log-likelihood")
ax.axhline(1e-5, color="gray", ls="--", lw=1, label="tol = 1e-5")
ax.set_xlabel("iteration")
ax.legend()
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/07-em-by-hand-2.png)

パラメタの変化の最大値（青）が点線の `tol` を下回った 423 回目で止まっています。対数尤度の増え方（オレンジ）は、その時点でもまだ $10^{-4}$ 程度あります。対数尤度の変化を `tol=1e-5` と比べるソフトウェアなら、もう少し反復を続けることになります。どちらの線も、終盤は片対数の図でほぼ直線に下がっていて、これが一次収束の形です。

[第 1 章](./01-from-irt-to-dcm)で、PISA 読解の G-DINA は既定の 2000 回では収束しませんでした。反復の上限を変えて、どこで止まったかによって対数尤度とパラメタがどう違うかを見ます。

```python
spec = fx.Model.uniform(fx.GDINA(), q_matrix=q)
rows = []
for max_iter in [100, 500, 2000, 5000]:
    r = fx.fit(spec, y, method=fx.EM(max_iter=max_iter), se=None)
    rows.append({"max_iter": max_iter, "n_iter": r.n_iter, "converged": r.converged,
                 "loglik": r.loglik, "A4 prevalence": r.attributes["prevalence"].iloc[3]})
pd.DataFrame(rows)
```

```text:出力
ConvergenceWarning: EM did not converge in 100 iterations (tol=1e-05).
ConvergenceWarning: EM did not converge in 500 iterations (tol=1e-05).
ConvergenceWarning: EM did not converge in 2000 iterations (tol=1e-05).
   max_iter  n_iter  converged     loglik  A4 prevalence
0       100     100      False -11946.394          0.469
1       500     500      False -11945.428          0.411
2      2000    2000      False -11945.357          0.379
3      5000    2396       True -11945.355          0.377
```

100 回で止めた時点で、対数尤度は最終値までおよそ 1 のところに来ています。その後の 2000 回以上で対数尤度はほとんど変わりませんが、A4 の習得率は 0.47 から 0.38 まで動いています。尤度の山の頂上付近が平らで、パラメタをある方向に動かしても尤度がほとんど変わらない、という状況です。このようなとき、パラメタの推定値は不安定で、標準誤差も大きくなります（[第 8 章](./08-standard-errors)）。

## 確率の境界

EM の M ステップでは、ある縮約パタンの受検者の期待正答数が 0 に近いと、正答確率の推定値が 0 に張りつきます。確率が 0 や 1 になると対数がとれず、推定が破綻するので、flexpydcm は正答確率を $[\epsilon,1-\epsilon]$ の範囲に収めます（`probability_bound`、既定は $\epsilon=10^{-4}$。R の GDINA パッケージの `lower.p`・`upper.p` にあたります）。

このように、最尤推定値がパラメタのとりうる範囲の端（境界）に収束してしまうことを、**境界問題**（boundary problem）と呼びます（Maris, 1999; Philipp et al., 2018; Oka & Okada, 2021）。受検者が少ないときや、パラメタの多いモデルで起こりやすく、[第 9 章](./09-variational-bayes)の変分ベイズは、この問題への対処の 1 つです。

[第 1 章](./01-from-irt-to-dcm)の R040Q03A で、A4 だけを習得した縮約パタンの確率が 0.0001 だったのは、この境界に張りついた推定値です。境界にある推定値は、データから決まった値ではなく、境界の設定で決まった値です。境界の値を変えてみると分かります。

```python
for bound in [1e-4, 1e-3]:
    r = fx.fit(spec, y, method=fx.EM(max_iter=5000, probability_bound=bound), se=None)
    ip = r.item_probabilities
    v = ip[(ip["item"] == "R040Q03A") & (ip["pattern"] == "001")]["probability"].iloc[0]
    print(f"probability_bound = {bound:g}: P(R040Q03A | 001) = {v:.4g}, loglik = {r.loglik:.3f}")
```

```text:出力
probability_bound = 0.0001: P(R040Q03A | 001) = 0.0001, loglik = -11945.355
probability_bound = 0.001: P(R040Q03A | 001) = 0.001, loglik = -11945.430
```

推定値が境界と一緒に動きます。

### 潜在クラスモデルでの対処

DCM は、クラスの数を $2^K$ に決め、正答確率に Q 行列の制約を置いた潜在クラスモデルです。境界問題は潜在クラスモデルでも以前から知られていて、次のような対処がとられてきました。

- **境界で止める**: 確率を $[\epsilon,1-\epsilon]$ に収めます。flexpydcm の `probability_bound` や GDINA パッケージの `lower.p`・`upper.p` がこれです。推定は破綻しませんが、上で見たとおり、推定値は $\epsilon$ で決まります。
- **パラメタを減らす**: 単調性制約（[第 6 章](./06-reduced-models)）や下位モデルで、データが決められないパラメタをなくします。
- **事前分布を置く**: 正答確率とクラスの割合に事前分布を置き、尤度の代わりに事後分布を最大にする値を求めます（事後モード推定; posterior mode estimation。MAP 推定と同じものです）。事前分布の密度が端で 0 になるので、推定値は境界に届きません。Galindo Garre & Vermunt (2006) は、潜在クラスモデルで、この推定値が最尤推定値より正確なことをシミュレーションで示しています。DCM では、Ma & Jiang (2021) が G-DINA に使っています（Bayes modal estimation と呼んでいます）。
- **ベイズ推定をする**: [第 9 章](./09-variational-bayes)の変分ベイズのように、事後分布そのものを求めます。

#### Latent GOLD のベイズ定数

潜在クラス分析のソフトウェア Latent GOLD（Vermunt & Magidson, 2005）は、3 つ目の事後モード推定を既定にしています。設定は**ベイズ定数**（Bayes constant）と呼ばれる 1 つの数 $L$ で、既定は 1 です。$L$ は、推定のためだけにデータに足す架空の観測の人数を表します（報告される人数には含めません）。

事前分布はディリクレ分布です。クラスの割合には、架空の $L$ 人をすべてのクラスに均等に配置する $\mathrm{Dirichlet}(1+L/C,\dots,1+L/C)$ を置きます。項目の反応確率には、架空の $L$ 人を各クラスに均等に配り、さらに各カテゴリに、観測された選択率（周辺分布）に比例して配る事前分布を置きます（Galindo Garre & Vermunt, 2006）。この事前分布は、反応がクラスによらない独立モデルと矛盾しないので、データの少ないところの推定値は、項目全体の選択率に引き寄せられます。

この考え方を、縮約パタンごとの正答確率に当てはめてみます。Latent GOLD はクラスごとに架空の観測を配りますが、ここでは縮約パタンごとに配ります。項目 $j$ の正答率を $\bar p_j$、縮約パタンの数を $H_j=2^{K_j^*}$ とすると、事前分布は $\mathrm{Beta}(1+\bar p_jL/H_j,\ 1+(1-\bar p_j)L/H_j)$ で、M ステップは

$$
\hat P_{jl}=\frac{R_{jl}+\bar p_jL/H_j}{I_{jl}+L/H_j},\qquad
\hat\pi_c=\frac{I_c+L/C}{N+L}
$$

になります。期待正答数 $R_{jl}$ が 0 でも、分子に $\bar p_jL/H_j$ が足されるので、推定値は 0 になりません。$L=0$ なら最尤推定の $R_{jl}/I_{jl}$ に戻ります。

flexpydcm 0.1.1 の `EM` には事前分布を置く設定がないので、NumPy で飽和 G-DINA の EM を書きます。後の「局所解と多重スタート」の節でも使うので、初期値を渡す引数 `init` と、アトリビュートの習得率を固定する引数 `fix` も付けておきます。

```python
def gdina_em(X, Q, bayes_const=0.0, tol=1e-5, max_iter=5000, bound=1e-4, init=None, fix=None):
    """飽和 G-DINA の EM。bayes_const > 0 なら事後モード推定になる。

    init=(P, pi) で初期値を渡せる。fix=(k, p) なら、アトリビュート k の習得率を p に固定する。
    """
    N, J = X.shape
    K = Q.shape[1]
    patterns = np.array(list(itertools.product([0, 1], repeat=K)))    # (C, K)
    C = len(patterns)
    # 項目ごとに、各クラスがどの縮約パタンに入るか（0, ..., H_j - 1）
    groups = [patterns[:, Q[j] == 1] @ 2 ** np.arange(Q[j].sum())[::-1] for j in range(J)]
    H = 2 ** Q.sum(axis=1)
    pbar = X.mean(axis=0)                                              # 項目の正答率

    if init is None:
        P = np.array([0.2 + 0.6 * groups[j] / (H[j] - 1) for j in range(J)])  # (J, C)
        pi = np.full(C, 1 / C)
    else:
        P, pi = init[0].copy(), init[1].copy()
    history, prevalence = [], []
    for it in range(1, max_iter + 1):
        # E-step
        with np.errstate(divide="ignore"):
            log_joint = X @ np.log(P) + (1 - X) @ np.log(1 - P) + np.log(pi)
        log_marg = logsumexp(log_joint, axis=1, keepdims=True)
        history.append(log_marg.sum())
        prevalence.append(pi @ patterns)                               # 各アトリビュートの習得率
        w = np.exp(log_joint - log_marg)
        I = w.sum(axis=0)                                              # (C,)
        R = X.T @ w                                                    # (J, C)
        # M-step: 縮約パタンごとに期待度数を集め、架空の観測を足して割る
        P_new = np.empty_like(P)
        for j in range(J):
            I_jl = np.bincount(groups[j], weights=I, minlength=H[j])
            R_jl = np.bincount(groups[j], weights=R[j], minlength=H[j])
            a = bayes_const / H[j]
            p_jl = (R_jl + a * pbar[j]) / (I_jl + a)
            P_new[j] = np.clip(p_jl, bound, 1 - bound)[groups[j]]
        pi_new = (I + bayes_const / C) / (N + bayes_const)
        if fix is not None:                                            # 習得率を p に固定して割合を配り直す
            k, p = fix
            m = patterns[:, k] == 1
            pi_new = np.where(m, pi_new / pi_new[m].sum() * p, pi_new / pi_new[~m].sum() * (1 - p))
        change = max(np.abs(P_new - P).max(), np.abs(pi_new - pi).max())
        P, pi = P_new, pi_new
        if change < tol:
            break
    return {"P": P, "pi": pi, "groups": groups, "loglik": log_marg.sum(), "n_iter": it,
            "history": np.array(history), "prevalence": np.array(prevalence)}
```

$L=0$（最尤推定）と、Latent GOLD の既定の $L=1$ で、R040Q03A の正答確率を比べます。

```python
fits = {L: gdina_em(X, Q, bayes_const=L) for L in [0, 1]}
j = list(q.index).index("R040Q03A")
H = 2 ** Q[j].sum()
pd.DataFrame(
    {f"bayes_const = {L}": [f["P"][j][f["groups"][j] == l][0] for l in range(H)] for L, f in fits.items()},
    index=pd.Index([format(l, "03b") for l in range(H)], name="R040Q03A"),
).round(4)
```

```text:出力
          bayes_const = 0  bayes_const = 1
R040Q03A                                  
000             8.260e-02            0.085
001             1.000e-04            0.020
010             5.695e-01            0.584
011             6.424e-01            0.683
100             2.429e-01            0.271
101             5.356e-01            0.551
110             6.325e-01            0.526
111             9.096e-01            0.912
```

$L=0$ は、上で flexpydcm が返した解と同じです。$L=1$ では、境界にあった `001`（A4 だけを習得）の確率が 0.0001 から 0.020 になり、境界から離れました。`110` などほかのパタンも動いているのは、事前分布がそのパタンを直接引き寄せたからではなく、クラスの割合も含めた解全体が動いたためです。この尤度は頂上付近が平らなので（「収束の判定」の節）、1095 人に 1 人分の情報を足しただけでも、解が動きます。

すべての項目とクラスで見ます。

```python
pd.DataFrame({
    "loglik": {L: f["loglik"] for L, f in fits.items()},
    "items at bound": {L: int(((f["P"] <= 1e-4) | (f["P"] >= 1 - 1e-4)).any(axis=1).sum()) for L, f in fits.items()},
    "classes below 1e-6": {L: int((f["pi"] < 1e-6).sum()) for L, f in fits.items()},
}).rename_axis("bayes_const").round(3)
```

```text:出力
                loglik  items at bound  classes below 1e-6
bayes_const                                               
0           -11945.355               4                  13
1           -11946.837               0                   0
```

$L=1$ では、境界に張りついた正答確率を持つ項目も、割合がほぼ 0 のクラスもなくなります。対数尤度が少し下がるのは、事後モードが尤度の最大値ではないからで、おかしなことではありません。

事前分布が置かれた推定値は、境界の値と同じく、事前分布の設定に左右されます。事前分布の影響は、データの多いところでは小さくなるのに対し、データの少ないところでは推定値を「項目全体の正答率」に引き寄せます。

## 局所解と多重スタート

EM は対数尤度を増やし続けますが、たどり着くのは初期値に近い山の頂上（局所解）で、いちばん高い山（大域解）とは限りません。とくにパラメタの多い G-DINA や、識別性の弱い Q 行列では、複数の山（多峰性）があることがよくあります。

flexpydcm の `EM(n_starts=...)` は、既定の初期値に加えて、ランダムな初期値からの推定を複数行います。すべての初期値で `screen_iter` 回（既定 100 回）だけ反復し、対数尤度の高い `n_refine` 個（既定 3 個）だけを収束まで続け、最も高いものを採用します。この方法はヒューリスティックな方法であり、必ずしも最初の 100 回で対数尤度が高いからと言って、その後大域的な最適解に収束する保証はないことに注意してください。

```python
res_ms = fx.fit(spec, y, method=fx.EM(max_iter=10000, n_starts=10, seed=1), se=None)
res_ms.starts
```

```text:出力
   start  screen_loglik     loglik  converged  n_iter  selected
0      0     -11946.394 -11945.355       True    2396     False
1      1     -11946.811        NaN      False     100     False
2      2     -11947.101        NaN      False     100     False
3      3     -11946.758        NaN      False     100     False
4      4     -11947.198        NaN      False     100     False
5      5     -11949.493        NaN      False     100     False
6      6     -11943.203 -11942.671       True    3413      True
7      7     -11947.332        NaN      False     100     False
8      8     -11946.545        NaN      False     100     False
9      9     -11946.258 -11945.411       True    2072     False
```

既定の初期値（start 0）からは対数尤度 −11945.35 にたどり着きましたが、start 6 からは −11942.67 という、より高い山が見つかりました。2 つの解でアトリビュートの習得率を比べます。

```python
res_default = fx.fit(spec, y, method=fx.EM(max_iter=5000), se=None)
pd.DataFrame({"default start": res_default.attributes.set_index("attribute")["prevalence"],
              "best of 10 starts": res_ms.attributes.set_index("attribute")["prevalence"]})
```

```text:出力
           default start  best of 10 starts
attribute                                  
A1                 0.634              0.638
A2                 0.597              0.577
A3                 0.572              0.576
A4                 0.377              0.439
A5                 0.572              0.511
```

対数尤度の差は 2.7 しかありませんが、アトリビュートの習得率は大きく異なっています。（異なる初期値から到達可能な）どちらの解を報告するかで、結論が変わりうるということです。

### 1 本の EM の様子を見る

まず、既定の初期値からの EM を反復ごとに描きます。上で書いた `gdina_em` の $L=0$ の結果（`fits[0]`）は、既定の初期値の解と同じところにたどり着いています。

```python
f0 = fits[0]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
axes[0].semilogy(f0["history"][-1] - f0["history"][:-1] + 1e-12)
axes[0].set_xlabel("iteration")
axes[0].set_ylabel("distance to final log-likelihood")
axes[1].plot(f0["prevalence"][:, 3])
axes[1].set_xlabel("iteration")
axes[1].set_ylabel("A4 prevalence")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/07-em-by-hand-3.png)

左の図では、対数尤度は最初の 100 回ほどで最終値まで 1 を切り、その後はゆっくり近づきます。右の図の A4 の習得率は、最初の 100 回ほどで 0.50 から 0.43 まで下がったあとも、2000 回以上かけて 0.38 まで動き続けます。対数尤度がほとんど変わらないまま、パラメタだけがゆっくり動いているということです。「収束の判定」の節で、反復の上限によって A4 の習得率が変わったのはこのためです。収束を確かめるときは、対数尤度だけでなく、関心のあるパラメタの動きも描いてみるのが安全です。

### プロファイル尤度

1 つのパラメタを決まった値に固定し、残りのパラメタで対数尤度を最大にした値を、固定した値の関数として描いたものを**プロファイル尤度**と呼びます。ここでは A4 の習得率を固定します。`gdina_em` の `fix=(3, p)` は、M ステップで A4 を習得しているクラスの割合の合計が $p$ になるように割合を配り直します（A4 は 0 から数えて 3 番目）。2 つの解のそれぞれから出発して、$p$ を動かします。flexpydcm の `item_class_probs` と `class_probs` は、クラスを `itertools.product` と同じ順に並べているので、そのまま初期値に使えます。

```python
best = (np.asarray(res_ms.item_class_probs), np.asarray(res_ms.class_probs))
grid = np.round(np.arange(0.30, 0.531, 0.02), 2)
prof = {"from default start": [], "from best of 10 starts": []}
for p in grid:
    prof["from default start"].append(gdina_em(X, Q, init=(f0["P"], f0["pi"]), fix=(3, p))["loglik"])
    prof["from best of 10 starts"].append(gdina_em(X, Q, init=best, fix=(3, p))["loglik"])
fig, ax = plt.subplots(figsize=(6.5, 3.5))
for name, ll in prof.items():
    ax.plot(grid, ll, marker="o", label=name)
ax.set_xlabel("A4 prevalence (fixed)")
ax.set_ylabel("profile log-likelihood")
ax.legend()
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/07-em-by-hand-4.png)

既定の初期値から辿った線（青）は A4 の習得率 0.38 付近に、10 初期値の最良解から辿った線（オレンジ）は 0.44 付近に頂上があります。この範囲ではどの値でもオレンジのほうが高いので、（正しい意味での）プロファイル尤度はオレンジの線です。青の線は、局所解の山の形をなぞったものということです。1 つの初期値から出発するだけでは、局所解の山しか見えないことがあります。

また、オレンジの線は 0.42〜0.52 でほとんど平らで、頂上との差は 0.15 ほどしかありません。このデータは、A4 の習得率をあまり絞り込めていないということです。

### 対数尤度の等高線

最後に、パラメタ空間の断面で対数尤度の等高線を描きます。パラメタは全部で 123 個あるので、そのままでは描けません。そこで、既定の初期値の解（default）、10 初期値の最良解（best）、A4 の習得率を 0.30 に固定した解（A4 = 0.30）の 3 点を通る平面を考えます。平面上の点は、3 つの解の正答確率とクラスの割合を $a$、$b$ で混ぜたものです。

```python
def loglik_at(P, pi):
    P = np.clip(P, 1e-6, 1 - 1e-6)
    pi = np.clip(pi, 1e-12, None)
    pi = pi / pi.sum()
    log_joint = X @ np.log(P) + (1 - X) @ np.log(1 - P) + np.log(pi)
    return logsumexp(log_joint, axis=1).sum()


P0, pi0 = f0["P"], f0["pi"]
P1, pi1 = best
f2 = gdina_em(X, Q, init=(P0, pi0), fix=(3, 0.30))
P2, pi2 = f2["P"], f2["pi"]
a_grid = np.linspace(-0.3, 1.3, 41)
b_grid = np.linspace(-0.6, 1.3, 41)
Z = np.array([[loglik_at(P0 + a * (P1 - P0) + b * (P2 - P0), pi0 + a * (pi1 - pi0) + b * (pi2 - pi0))
               for a in a_grid] for b in b_grid])
fig, ax = plt.subplots(figsize=(6.5, 4.5))
levels = np.sort(Z.max() - np.array([30, 20, 12, 8, 5, 3, 2, 1, 0.5]))
cs = ax.contour(a_grid, b_grid, Z, levels=levels, cmap="viridis")
ax.clabel(cs, fmt=lambda v: f"{v - Z.max():.1f}")
for (a, b), name in zip([(0, 0), (1, 0), (0, 1)], ["default", "best", "A4 = 0.30"]):
    ax.plot(a, b, "o", color="black")
    ax.annotate(name, (a, b), textcoords="offset points", xytext=(6, 6))
ax.set_xlabel("a (toward best)")
ax.set_ylabel("b (toward A4 = 0.30)")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/07-em-by-hand-5.png)

等高線の数字は、この平面上の最大値（best）からの差です。default と best はそれぞれ山の頂上で、その間には best より 10 ほど低い谷があります。default の山は、A4 = 0.30 の点の方向に細長く延びています。A4 の習得率を変えても対数尤度があまり変わらない方向があるということで、上の図で A4 の習得率がゆっくり動き続けたことと合っています。ただし、これはパラメタを直線で混ぜた平面の上の断面です。実際には、2 つの山の間に、この断面の谷より高い道があるかもしれません。

:::message alert
パラメタの多いモデルを推定するときは、`n_starts` を 10〜20 程度にして、複数の初期値で同じ解にたどり着くかを確かめてください。違う解が見つかる場合は、モデルが今のデータに対して複雑すぎるか、Q 行列の識別性が弱いことを疑います。
:::

## まとめ

- EM は、事後確率から期待度数を作る E ステップと、期待度数で最尤推定する M ステップを繰り返す。DCM の M ステップは閉じた式で書ける。
- NumPy で書いた DINA の EM は、flexpydcm と同じ対数尤度にたどり着く。
- 頂上付近が平らな尤度では、収束に多くの反復が必要で、パラメタの推定は不安定になる。
- 推定値が境界に張りつく境界問題（boundary problem）が起きると、その推定値は、データではなく境界の設定で決まる。
- 潜在クラスモデルでは、事前分布を置いた事後モード推定で境界問題を避けることが多い。Latent GOLD はベイズ定数（既定 1）として、架空の観測を足す事前分布を既定にしている。
- パラメタの多いモデルは `n_starts` で複数の初期値から推定し、局所解を確かめる。

## 参考文献

- de la Torre, J. (2009). DINA model and parameter estimation: A didactic. *Journal of Educational and Behavioral Statistics*, 34(1), 115–130.
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B*, 39(1), 1–22.
- Galindo Garre, F., & Vermunt, J. K. (2006). Avoiding boundary estimates in latent class analysis by Bayesian posterior mode estimation. *Behaviormetrika*, 33(1), 43–59.
- Ma, W., & Jiang, Z. (2021). Estimating cognitive diagnosis models in small samples: Bayes modal estimation and monotonic constraints. *Applied Psychological Measurement*, 45(2), 95–111.
- Maris, E. (1999). Estimating multiple classification latent class models. *Psychometrika*, 64(2), 187–212.
- Oka, M., & Okada, K. (2021). Assessing the performance of diagnostic classification models in small sample contexts with different estimation methods. arXiv:2104.10975.
- Philipp, M., Strobl, C., de la Torre, J., & Zeileis, A. (2018). On the estimation of standard errors in cognitive diagnosis models. *Journal of Educational and Behavioral Statistics*, 43(1), 88–115.
- Vermunt, J. K., & Magidson, J. (2005). *Latent GOLD 4.0 user's guide*. Statistical Innovations.
