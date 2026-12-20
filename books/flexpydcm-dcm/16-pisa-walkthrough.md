---
title: "実データ分析事例: PISA の読解データを最初から最後まで"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1DP-r6QQTibkH0NGM3f-mfkxppxC2Pd_6)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

ここまでの章では、個別の手法を 1 つずつ見てきました。この章では、PISA 2000 の読解データを使って、実際に想定される分析の順番でこれまで見てきた手法を組み合わせていきます。各段階で何を見て、何を決めるのかに注目してください。章の最後に、別のデータ（ECPE）で同じ流れをたどる演習があります。

分析の順番は次の通りです。

1. Q 行列を点検する（識別性、Q 行列の検証）
2. 測定モデルを選ぶ
3. 構造モデルを選ぶ
4. 適合度を確かめる
5. 分類の結果と、その精度をまとめる

![分析の 5 段階](/images/flexpydcm-dcm/16-pisa-walkthrough-steps.png)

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


## 1. Q 行列を点検する

### 形の点検

各アトリビュートを測る項目数と、識別性の条件を確かめます。

```python
print(q.sum().to_dict())
fx.check_identifiability(q, model="general").conditions
```

```text:出力
{'A1': 10, 'A2': 12, 'A3': 11, 'A4': 4, 'A5': 5}
{'completeness': False,
 'distinctness': False,
 'repetition': True,
 'generic_completeness': True,
 'double_generic_completeness': True}
```

[第 2 章](./02-attributes-and-q-matrix)で見た通り、A4 は 4 項目、A5 は 5 項目でしか測られていません。厳密な識別性の条件（completeness）は満たしませんが、ほぼすべての値で識別できる条件（double generic completeness）は満たしています。

### データによる検証

G-DINA を当てはめ、[第 13 章](./13-q-matrix-validation)の 3 つの方法で Q 行列を検証します。

```python
res_g = fx.fit(fx.Model.uniform(fx.GDINA(), q_matrix=q), y, method=fx.EM(max_iter=5000))
suggested = {m: res_g.validate_q_matrix(y, method=m) for m in ["pvaf", "stepwise_wald", "hull"]}
changes = pd.concat({m: v.changed.set_index(["item", "attribute"])["suggested"]
                     for m, v in suggested.items()}, axis=1)
changes[changes.notna().all(axis=1)]
```

```text:出力
IdentificationWarning: The standard errors of 14 of 123 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: A4, R040Q03A: A1:A4, R040Q03A: A3:A4, R040Q03A: A1:A3:A4, R040Q03B: A5 and 9 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
                   pvaf  stepwise_wald  hull
item    attribute                           
R077Q02 A2          0.0            0.0   0.0
R216Q06 A4          0.0            0.0   0.0
```

3 つの方法すべてが提案した変更は、R077Q02 から A2 を、R216Q06 から A4 を外す 2 か所だけです（[第 13 章](./13-q-matrix-validation)と同じです）。本来であればこの結果を添えて、専門家による修正が行われます。この章では元の Q 行列のまま分析を続け、この 2 か所は「見直しの候補」として記録しておくだけにとどめます。つまり、データの結果だけ確認して、Q 行列自体は書き換えない、という[第 14 章](./14-llm-q-matrix)の方針と同じです。

## 2. 測定モデルを選ぶ

構造モデルは飽和モデルのまま、項目のモデルを比べます。

```python
kernels = {"DINA": fx.DINA(), "ACDM": fx.ACDM(), "LLM": fx.LLM(), "RRUM": fx.RRUM()}
res_m = {name: fx.fit(fx.Model.uniform(k, q_matrix=q), y, method=fx.EM(max_iter=5000))
         for name, k in kernels.items()}
res_m["GDINA"] = res_g
pd.DataFrame({name: {"loglik": r.loglik, "n_params": r.n_params, "AIC": r.aic, "BIC": r.bic}
              for name, r in res_m.items()}).T
```

```text:出力
IdentificationWarning: The standard errors of 9 of 71 free parameters cannot be computed: the information matrix is not positive definite there (log(00000/11111), log(00001/11111), log(00010/11111), log(00100/11111), log(00101/11111) and 4 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 7 of 93 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03B: A5, R088Q07: intercept, R088Q07: A5, log(00000/11111), log(00111/11111) and 2 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
IdentificationWarning: The standard errors of 9 of 93 free parameters cannot be computed: the information matrix is not positive definite there (R040Q03A: intercept, R040Q03B: A5, R216Q06: A4, log(00000/11111), log(00010/11111) and 4 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
          loglik  n_params        AIC        BIC
DINA  -12222.400      71.0  24586.800  24941.694
ACDM  -12000.237      93.0  24186.475  24651.336
LLM   -11971.942      93.0  24129.884  24594.745
RRUM  -12001.472      93.0  24188.944  24653.805
GDINA -11945.355     123.0  24136.709  24751.526
```

[第 11 章](./11-model-comparison)と同じく、BIC でも AIC でも LLM が最も小さくなります。尤度比検定（[第 11 章](./11-model-comparison)）でも、LLM は G-DINA に対して 5% 水準では棄却されたものの、差は他の下位モデルよりずっと小さいものでした。解釈のしやすさも考え、測定モデルは LLM にします。

## 3. 構造モデルを選ぶ

測定モデルを LLM に固定し、構造モデルを比べます（[第 15 章](./15-structural-models)）。アトリビュートは 5 個なので、飽和モデルのパラメタは 31 個で、[第 15 章](./15-structural-models)の分数の引き算（255 個）ほど多くはありません。

```python
base = fx.Model.uniform(fx.LLM(), q_matrix=q)
latents = {
    "Saturated": fx.Saturated(),
    "LogLinear(2)": fx.LogLinear(max_order=2),
    "Independent": fx.Independent(),
    "HO free": fx.HigherOrder(slopes="free"),
    "HO equal": fx.HigherOrder(slopes="equal"),
}
res_s = {name: fx.fit(base.with_latent(d), y, method=fx.EM(max_iter=5000))
         for name, d in latents.items()}
pd.DataFrame({name: {"loglik": r.loglik, "n_params": r.n_params, "BIC": r.bic}
              for name, r in res_s.items()}).T
```

```text:出力
IdentificationWarning: 2 structural parameters are beyond ±20 (A5, A3:A5): they diverge, and the model may not be identified by these data. Simplify the structural model.
IdentificationWarning: 3 structural parameters are beyond ±20 (intercept[A1], slope[A1], slope[A5]): they diverge, and the model may not be identified by these data. Simplify the structural model.
                 loglik  n_params        BIC
Saturated    -11971.942      93.0  24594.745
LogLinear(2) -11974.595      77.0  24488.075
Independent  -12400.377      67.0  25269.653
HO free      -12022.821      72.0  24549.536
HO equal     -12057.426      68.0  24590.750
```

BIC が最も小さいのは 2 次の対数線形モデルです。傾きが自由な高次モデルが続きますが、推定値を見ると[第 15 章](./15-structural-models)と同じ問題が出ています。

```python
res_s["HO free"].latent
```

```text:出力
           param  estimate        se
0  intercept[A1]    34.762  3292.883
1  intercept[A2]     0.636     0.163
2  intercept[A3]    -2.919     2.381
3  intercept[A4]     0.495     0.242
4  intercept[A5]    -3.165     6.288
5      slope[A1]    56.377  5488.136
6      slope[A2]     2.120     0.258
7      slope[A3]    19.948    18.667
8      slope[A4]     0.899     0.241
9      slope[A5]    69.945  6863.162
```

2 つ目の警告のとおり、A1 と A5 の傾きが 50 を超え、標準誤差が数千になっています。このモデルは採りません。対数線形モデルのパラメタも見ておきます。

```python
fit = res_s["LogLinear(2)"]
fit.latent
```

```text:出力
    param  estimate        se
0      A1    -2.431     0.470
1      A2    -3.681     0.746
2      A3    -2.138     0.954
3      A4    -2.407     1.083
4      A5   -52.585  9231.716
5   A1:A2     5.397     0.745
6   A1:A3   -16.580  5322.373
7   A1:A4     1.337     1.111
8   A1:A5    17.384  5322.373
9   A2:A3   -14.341  5333.831
10  A2:A4     1.139     0.791
11  A2:A5    14.570  5333.831
12  A3:A4   -16.036  5333.563
13  A3:A5    54.407  9231.716
14  A4:A5    15.925  5333.563
```

こちらも A5 の主効果と A3:A5 の交互作用が ±50 前後まで走っています。推定のときに出た 1 つ目の警告は、このことを知らせていました。これは「A5 を習得していて A3 を習得していない人がほとんどいない」ことを表しています。クラスの割合で確かめます。

```python
cl = fit.classes.assign(A3=lambda d: d["pattern"].str[2], A5=lambda d: d["pattern"].str[4])
cl.groupby(["A3", "A5"])["proportion"].sum()
```

```text:出力
A3  A5
0   0     4.220e-01
    1     8.870e-04
1   0     2.207e-02
    1     5.551e-01
Name: proportion, dtype: float64
```

A3 なしで A5 を習得している人の割合は 0.1% 未満で、ほぼ 0 です（逆の、A3 だけを習得している人も 2% 程度です）。「A3（解釈し説明する）→ A5（評価し意見を述べる）」という階層構造が隠れている、と読むこともできます。個々のパラメタは境界に張りついていますが、クラスの割合や習得率は安定しているので、この章では 2 次の対数線形モデルを採用します。

## 4. 適合度を確かめる

```python
m2 = fit.m2(y)
m2[["m2", "df", "p", "rmsea", "srmsr"]]
```

```text:出力
        m2   df          p  rmsea  srmsr
0  284.101  133  5.393e-13  0.032   0.04
```

M2 の p 値は小さく、モデルは完全には当てはまっていません。RMSEA2 は[第 12 章](./12-model-fit)で紹介した目安で「良い」の範囲（0.030〜0.045）、SRMSR も 0.05 を下回っています。項目の組ごとの当てはまりも見ます。

```python
pf = fit.item_pair_fit(y)
pf.sort_values("p_log_odds_ratio")[["item_1", "item_2", "z_log_odds_ratio", "adj_p_log_odds_ratio"]].head(5)
```

```text:出力
      item_1    item_2  z_log_odds_ratio  adj_p_log_odds_ratio
178  R216Q01   R216Q06             3.766                 0.031
180  R216Q02  R216Q03T             3.651                 0.049
87   R077Q02   R088Q01             3.607                 0.058
155  R110Q04   R110Q06             3.409                 0.122
126  R088Q01   R110Q04             3.172                 0.281
```

当てはまりの悪い上位 5 組のうち 3 組は、同じ大問の項目の組です（R216 が 2 組、R110 が 1 組）。Holm 法で調整した後に 5% を下回るのは、R216 の 2 組だけです。[第 12 章](./12-model-fit)で見た大問の中の局所依存が、構造モデルを変えても残っています。これはモデルの限界として報告に書きます。

## 5. 分類の結果をまとめる

### 習得率と分類精度

```python
acc = fit.classification_accuracy(y)
summary = (fit.attributes.set_index("attribute")
           .join(acc.attributes.set_index("attribute")))
print(acc.patterns)
summary
```

```text:出力
   accuracy  consistency
0     0.728        0.626
           prevalence  accuracy  consistency
attribute                                   
A1              0.615     0.938        0.896
A2              0.569     0.941        0.898
A3              0.577     0.875        0.798
A4              0.323     0.868        0.826
A5              0.556     0.865        0.798
```

パタン全体の分類精度は 7 割強ですが、アトリビュートごとの精度は 0.86〜0.94 あります。個人に返すときは、パタンそのものより、アトリビュートごとの習得の判定と、その確からしさを返すほうが適しています。

### よく見られるパタン

```python
map_pattern = fit.score(y, method="MAP").astype(str).agg("".join, axis=1)
map_pattern.value_counts().head(8)
```

```text:出力
00000    223
11111    222
11101    202
00101    184
11000    115
11010     85
10000     20
10101     19
Name: count, dtype: int64
```

全部できていない（00000）と全部できている（11111）が最も多く、次が 11101（A4 だけ未習得）と 00101 です。上位のパタンでは A3 と A5 がいつも一緒に動いていて、上で見たクラスの割合と一致します。

### 個人スコアと習得判定

個人には、アトリビュートごとの事後確率（EAP）を返します。0.5 前後の人には「判定を保留する」と返す、といった使い方もできます。EAP と、0.5 で区切った判定が MAP と食い違う人がいることは、[第 10 章](./10-scoring)で見ました。

```python
eap = fit.score(y, method="EAP")
eap.iloc[[0, 1, 2]].round(2)
```

```text:出力
     A1    A2    A3    A4    A5
0  0.97  0.59  0.91  0.52  0.92
1  0.85  0.40  0.88  0.73  0.89
2  1.00  1.00  1.00  0.88  1.00
```

3 人目はすべてのアトリビュートを習得している可能性が高い一方、1 人目の A4（0.52）や 2 人目の A2（0.40）は、判定を保留する候補です。

個人票の見本として、3 人の EAP を横棒にします。0.35〜0.65 を「判定を保留する」帯として色を分けました。帯の幅は、報告の目的に合わせて決めます。

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 2.8), sharey=True)
for ax, i in zip(axes, [0, 1, 2]):
    v = eap.iloc[i]
    colors = ["tab:orange" if 0.35 <= p <= 0.65 else "tab:green" if p > 0.65 else "tab:gray" for p in v]
    ax.barh(v.index[::-1], v.to_numpy()[::-1], color=colors[::-1])
    ax.axvspan(0.35, 0.65, color="tab:orange", alpha=0.12)
    ax.set_xlim(0, 1)
    ax.set_title(f"person {i}")
    ax.set_xlabel("P(mastery)")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/16-pisa-walkthrough-1.png)

1 人目は A2（0.59）と A4（0.52）、2 人目は A2（0.40）が保留の帯に入っています（オレンジ）。3 人目はすべて帯の外です。

## 分析報告書に書くべき内容

- データ（人数・項目数・出典）と Q 行列（出典、検証の結果と見直しの候補）
- 測定モデルと構造モデル、それを選んだ根拠（BIC、尤度比検定、推定値の安定性）
- 適合度（M2、RMSEA2、SRMSR、当てはまりの悪い項目の組とその理由の見当）
- 習得率と分類精度（アトリビュートごと、パタン全体）
- 限界（A4 を測る項目が少ないこと、大問の中の局所依存、境界に張りついたパラメタ）

## 演習: ECPE

ECPE（Examination for the Certificate of Proficiency in English）の文法セクションのデータ（Templin & Hoffman, 2013）が flexpydcm に同梱されています。2922 人 × 28 項目で、アトリビュートは形態統語（morphosyntactic）、結束（cohesive）、語彙（lexical）の 3 つです。

```python
ecpe = fx.datasets.load_ecpe()
ye, qe = ecpe.responses, ecpe.q_matrix
print(ye.shape)
print(qe.sum().to_dict())
```

```text:出力
(2922, 28)
{'morphosyntactic': 13, 'cohesive': 6, 'lexical': 18}
```

次の問いに、この章の流れで答えてください。

1. Q 行列は識別性の条件を満たしていますか。
2. DINA、DINO、ACDM、LLM、RRUM、G-DINA を当てはめ、BIC と RMSEA2 で比べてください。どのモデルを選びますか。
3. 2 で選んだモデルのクラスの割合を見て、アトリビュートの階層構造の仮説を立て、`with_hierarchy()` で確かめてください。
4. 最終的なモデルで、アトリビュートごとの習得率と分類精度を求めてください。

:::details 解答例 1
```python
fx.check_identifiability(qe, model="general").conditions
```

```text:出力
{'completeness': True,
 'distinctness': True,
 'repetition': True,
 'generic_completeness': True,
 'double_generic_completeness': True}
```

厳密な条件も含めて、すべての条件を満たしています。PISA の Q 行列より条件の良いデータです。
:::

:::details 解答例 2
```python
res_e = {}
for name, k in {"DINA": fx.DINA(), "DINO": fx.DINO(), "ACDM": fx.ACDM(), "LLM": fx.LLM(),
                "RRUM": fx.RRUM(), "GDINA": fx.GDINA()}.items():
    r = fx.fit(fx.Model.uniform(k, q_matrix=qe), ye, method=fx.EM(max_iter=5000))
    m = r.m2(ye)
    res_e[name] = r
    print(f"{name:6s} BIC {r.bic:9.1f}  RMSEA2 {m.rmsea.iloc[0]:.4f}  SRMSR {m.srmsr.iloc[0]:.4f}")
fx.lr_test(res_e["LLM"], res_e["GDINA"])
```

```text:出力
DINA   BIC   86185.7  RMSEA2 0.0147  SRMSR 0.0334
DINO   BIC   86343.5  RMSEA2 0.0147  SRMSR 0.0338
ACDM   BIC   86065.5  RMSEA2 0.0146  SRMSR 0.0318
LLM    BIC   86064.1  RMSEA2 0.0145  SRMSR 0.0318
RRUM   BIC   86065.8  RMSEA2 0.0144  SRMSR 0.0318
GDINA  BIC   86123.5  RMSEA2 0.0139  SRMSR 0.0316
               loglik  n_params        aic        bic      x2   df      p
restricted -42744.758        72  85633.516  86064.078     NaN  NaN    NaN
full       -42738.561        81  85639.121  86123.503  12.395  9.0  0.192
```

BIC では LLM、ACDM、RRUM がほぼ並んで最も良く、LLM が僅差で 1 位です。DINA と DINO は明らかに悪くなります。G-DINA に対する尤度比検定でも LLM は棄却されません。どのモデルでも RMSEA2 は .015 前後で、よく当てはまっています。ここでは LLM を選びます。
:::

:::details 解答例 3
```python
res_e["LLM"].classes
```

```text:出力
  pattern  proportion
0     000       0.298
1     001       0.134
2     010       0.017
3     011       0.177
4     100       0.013
5     101       0.010
6     110       0.003
7     111       0.348
```

010（結束だけ習得）、100（形態統語だけ）、101、110 の割合が非常に小さいことから、「語彙 → 結束 → 形態統語」という線形の階層構造が考えられます。比べるために逆向きの仮説も当てはめます。

```python
base_e = fx.Model.uniform(fx.LLM(), q_matrix=qe)
hyp = {
    "lexical -> cohesive -> morphosyntactic": [("lexical", "cohesive"), ("cohesive", "morphosyntactic")],
    "morphosyntactic -> cohesive -> lexical": [("morphosyntactic", "cohesive"), ("cohesive", "lexical")],
}
res_h = {name: fx.fit(base_e.with_hierarchy(h), ye, method=fx.EM(max_iter=5000)) for name, h in hyp.items()}
pd.DataFrame({name: {"BIC": r.bic, **fx.lr_test(r, res_e["LLM"]).loc["full", ["x2", "df", "p"]]}
              for name, r in res_h.items()}).T
```

```text:出力
                                              BIC       x2   df          p
lexical -> cohesive -> morphosyntactic  86045.271   13.114  4.0  1.073e-02
morphosyntactic -> cohesive -> lexical  86446.362  414.205  4.0  2.371e-88
```

「語彙 → 結束 → 形態統語」は BIC を改善し、逆向きの仮説は大きく悪化させます。尤度比検定の p 値は 5 % を下回りますが、[第 15 章](./15-structural-models)で見た通り、境界での検定なので目安です。Templin & Bradshaw (2014) も、このデータで同じ向きの階層構造を報告しています。
:::

:::details 解答例 4
```python
final = res_h["lexical -> cohesive -> morphosyntactic"]
final.attributes.set_index("attribute").join(
    final.classification_accuracy(ye).attributes.set_index("attribute"))
```

```text:出力
                 prevalence  accuracy  consistency
attribute                                         
morphosyntactic       0.351     0.907        0.840
cohesive              0.536     0.871        0.808
lexical               0.680     0.919        0.857
```

:::

## まとめ

- 分析は、Q 行列の点検 → 測定モデル → 構造モデル → 適合度 → 分類結果、の順に進める。
- 各段階で「何を根拠に決めたか」を残しておくと、そのまま報告になる。
- PISA の読解データでは、元の Q 行列、LLM、2 次の対数線形モデルを採り、A3 → A5 の関係が見えた。
- 推定値が境界に張りつく、局所依存が残る、といった問題は隠さずに限界として書く。

最後の[第 17 章](./17-beyond)では、本書で扱わなかった発展的な話題を紹介します。

## 参考文献

- Chen, H., & Chen, J. (2016). Exploring reading comprehension skill relationships through the G-DINA model. *Educational Psychology*, 36(6), 1049–1064.
- Templin, J., & Bradshaw, L. (2014). Hierarchical diagnostic classification models: A family of models for estimating and testing attribute hierarchies. *Psychometrika*, 79(2), 317–339. https://doi.org/10.1007/s11336-013-9362-0
- Templin, J., & Hoffman, L. (2013). Obtaining diagnostic classification model estimates using Mplus. *Educational Measurement: Issues and Practice*, 32(2), 37–50. https://doi.org/10.1111/emip.12010
