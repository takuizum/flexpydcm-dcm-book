---
title: "アトリビュート習得パタンの推定"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1Niw1_8LiIdmD6fpsNZ4XKkdhawEAQcg1)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

DCM を使う目的の多くは、受検者一人ひとりがどのアトリビュートを習得しているかを推定することです。この章では、事後確率から習得パタンを推定する 3 つの方法（EAP・MAP・MLE）を手計算と照らし合わせ、欠測のある回答の扱い、そして分類の正確さと一貫性を示す classification accuracy / consistency を見ます。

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


[第 6 章](./06-reduced-models)で AIC・BIC が最も小さかった LLM（線形ロジスティックモデル）を使います。

```python
res = fx.fit(fx.Model.uniform(fx.LLM(), q_matrix=q), y)
print(res.converged, res.n_iter)
```

```text:出力
True 385
```

## 事後確率の計算

受検者 $i$ の回答 $\boldsymbol{x}_i$ を所与としたときの、クラス $c$（習得パタン $\boldsymbol{\alpha}_c$）にいる事後確率は、ベイズの定理で

$$
P(\boldsymbol{\alpha}_c\mid\boldsymbol{x}_i)=\frac{\pi_c\prod_{j}P_{jc}^{x_{ij}}(1-P_{jc})^{1-x_{ij}}}{\sum_{c'}\pi_{c'}\prod_{j}P_{jc'}^{x_{ij}}(1-P_{jc'})^{1-x_{ij}}}
$$

です（[第 3 章](./03-general-form)）。$P_{jc}$ は `res.item_class_probs`、$\pi_c$ は `res.class_probs` です。1 人目で確かめます。

```python
P = res.item_class_probs                      # 項目 × クラス
x = y.iloc[0].to_numpy()
likelihood = np.prod(np.where(x[:, None] == 1, P, 1 - P), axis=0)
posterior = res.class_probs * likelihood
posterior /= posterior.sum()
print("max difference from res.posterior:", np.abs(posterior - res.posterior[0]).max())
top = np.argsort(posterior)[::-1][:4]
pd.DataFrame({"pattern": res.classes["pattern"].iloc[top].to_numpy(), "posterior": posterior[top]})
```

```text:出力
max difference from res.posterior: 1.609823385706477e-15
  pattern  posterior
0   11111      0.293
1   11101      0.239
2   10111      0.203
3   10101      0.179
```

`res.posterior` は、推定に使ったデータの全員分の事後確率（受検者 × クラス）です。

## EAP・MAP・MLE

事後確率から習得パタンを 1 つに決める方法は 3 つあります。

- **EAP**（expected a posteriori）: アトリビュートごとに、習得している確率 $P(\alpha_{ik}=1\mid\boldsymbol{x}_i)=\sum_{c:\alpha_{ck}=1}P(\boldsymbol{\alpha}_c\mid\boldsymbol{x}_i)$ を求めます。結果は 0〜1 の確率で、0.5 などの閾値で 0/1 に分けて使います。
- **MAP**（maximum a posteriori）: 事後確率が最大のクラスを選びます。
- **MLE**（最尤推定）: 尤度が最大のクラスを選びます。クラスの割合 $\pi_c$ を使わない（一様とみなす）点が MAP と違います。

MAP と MLE は「全 $2^K$ 通りのクラスから 1 つを選ぶ」ため直感的ですが、EAP はパタン全体ではなく**アトリビュートごとに分けて**、「そのアトリビュートが 1 になっているパタンの事後確率をすべて足し合わせる」計算をします。$\alpha_{ik}$ は 0 か 1 しかとらないため、事後期待値はそのまま習得確率に一致します。

$$
E[\alpha_{ik}\mid\boldsymbol{x}_i]=1\cdot P(\alpha_{ik}=1\mid\boldsymbol{x}_i)+0\cdot P(\alpha_{ik}=0\mid\boldsymbol{x}_i)=\sum_{c:\alpha_{ck}=1}P(\boldsymbol{\alpha}_c\mid\boldsymbol{x}_i)
$$

2 つのアトリビュート $(A_1, A_2)$ の事後確率が次のようになった例で、MAP と EAP を比べてみます。

| 習得パタン $(A_1, A_2)$ | 事後確率 |
| :--- | :---: |
| $(0, 0)$ | **0.40** |
| $(1, 0)$ | 0.35 |
| $(0, 1)$ | 0.05 |
| $(1, 1)$ | 0.20 |

- **MAP**: 事後確率が最大のパタンをそのまま選ぶので、$(0, 0)$ になります。
- **EAP**: アトリビュートごとに「1 を含むパタン」の事後確率を合算します。$A_1$ は $P(1,0)+P(1,1)=0.35+0.20=0.55$、$A_2$ は $P(0,1)+P(1,1)=0.05+0.20=0.25$ です。閾値 0.5 で 0/1 に分けると $(1, 0)$ になります。

$(0, 0)$ 単体では最も確率が高いものの、$A_1$ を習得しているパタンを合わせると 0.55 になるため、EAP では $A_1$ を習得と判定します。このように、MAP は**パタン全体の完全一致率**を最大化するのに対し、EAP（閾値 0.5）は**アトリビュートごとの正解率**（誤分類するアトリビュート数の期待値を最小化）を最大化します。

実際に `res.score(y, method=...)` で計算します。既定は EAP です。

```python
eap = res.score(y)
map_ = res.score(y, method="MAP")
mle = res.score(y, method="MLE")
pd.concat({"EAP": eap.head(3), "MAP": map_.head(3), "MLE": mle.head(3)}, axis=1)
```

```text:出力
     EAP                             MAP             MLE            
      A1     A2     A3     A4     A5  A1 A2 A3 A4 A5  A1 A2 A3 A4 A5
0  0.975  0.593  0.938  0.559  0.949   1  1  1  1  1   1  0  1  1  1
1  0.890  0.337  0.933  0.787  0.941   1  0  1  1  1   1  0  1  1  1
2  1.000  1.000  0.997  0.877  0.998   1  1  1  1  1   1  1  1  1  1
```

EAP の 1 人目の A1 を、手計算した事後確率から確かめます。

```python
patterns = res.classes["pattern"].str
a1_mastered = (patterns[0] == "1").to_numpy()
print(posterior[a1_mastered].sum(), eap.loc[0, "A1"])
```

```text:出力
0.975142595094248 0.9751425950942484
```

3 つの方法で、パタンが食い違う人数を数えます。

```python
eap_cut = (eap > 0.5).astype(int)
print("MAP vs EAP>0.5:", (eap_cut.to_numpy() != map_.to_numpy()).any(axis=1).sum(), "persons")
print("MAP vs MLE:   ", (mle.to_numpy() != map_.to_numpy()).any(axis=1).sum(), "persons")
```

```text:出力
MAP vs EAP>0.5: 92 persons
MAP vs MLE:    458 persons
```

EAP を閾値で切ったパタンと MAP は、多くの人で一致します。食い違うのは、アトリビュートごとに切ったパタンが、事後確率の最も大きいクラスとは限らないためです。MAP と MLE は 4 割ほどの人で食い違います。PISA 読解ではクラスの割合がかなり偏っていて、ほとんど誰もいないクラスがいくつもあります。MLE はそうしたクラスも他と同じ重みで扱うので、回答のわずかな違いで珍しいパタンに分類します。

```python
res.classes.sort_values("proportion").head(6)
```

```text:出力
   pattern  proportion
11   01011  3.207e-118
19   10011  5.757e-113
17   10001   5.306e-93
9    01001   5.725e-76
3    00011   1.824e-54
20   10100   2.188e-39
```

1 人の事後確率を描くと、EAP を 0.5 で切ったパタンと MAP が食い違う理由が見えます。食い違う人のうち最初の 1 人を選び、32 パタンの事後確率と、アトリビュートごとの EAP を並べます。

```python
i = np.flatnonzero((eap_cut.to_numpy() != map_.to_numpy()).any(axis=1))[0]
post_i = np.asarray(res.posterior)[i]
labels = res.classes["pattern"].to_numpy()
map_label = "".join(map(str, map_.iloc[i]))
cut_label = "".join(map(str, eap_cut.iloc[i]))
colors = ["tab:red" if l == map_label else "tab:orange" if l == cut_label else "lightgray" for l in labels]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"width_ratios": [3, 1]})
axes[0].bar(labels, post_i, color=colors)
axes[0].tick_params(axis="x", rotation=90, labelsize=7)
axes[0].set_ylabel("posterior probability")
axes[0].set_title(f"person {i}: MAP = {map_label} (red), EAP > 0.5 = {cut_label} (orange)")
axes[1].bar(eap.columns, eap.iloc[i])
axes[1].axhline(0.5, color="gray", ls="--", lw=1)
axes[1].set_ylim(0, 1)
axes[1].set_title("EAP")
plt.tight_layout()
plt.show()
```

![出力図](/images/flexpydcm-dcm/10-scoring-1.png)

選ばれたのは 12 番目の受検者（0 から数えて）です。事後確率が高くなっているクラスが、`11010`（0.36）、`10101`（0.30）、`00101`（0.20）の 3 つのパタンに分かれています。MAP は最大の `11010` です。一方、A3 と A5 は `10101` と `00101` の両方が習得しているので、2 つを足すと EAP が 0.5 を超え、EAP を 0.5 で切ったパタンは `10101` になります。事後確率が 1 つのパタンに集まっていない人ほど、EAP と MAP は食い違いやすくなります。

どの手法が良いかは目的によります。アトリビュートごとの確率を返したい（「A2 を習得している確率は 0.6」）なら EAP、受検者を 1 つのパタンに分けたいなら MAP が普通です。MLE は、受検者の集団と結果を切り離したい場合（別の集団の割合を持ち込みたくない場合など）に使います。

## 欠測のある回答

`score` は欠測（`NaN`）を含む回答も受け付けます。欠測の項目は尤度の積から外れるだけで、事後確率の式はそのまま使えます。全員が前半 10 項目だけに答えたとして推定し直します。

```python
y_half = y.astype(float)
y_half.iloc[:, 10:] = np.nan
pd.concat({"all items": eap.head(3), "first 10 items": res.score(y_half).head(3)}, axis=1)
```

```text:出力
  all items                             first 10 items                            
         A1     A2     A3     A4     A5             A1     A2     A3     A4     A5
0     0.975  0.593  0.938  0.559  0.949          0.937  0.921  0.750  0.677  0.778
1     0.890  0.337  0.933  0.787  0.941          0.838  0.685  0.863  0.798  0.873
2     1.000  1.000  0.997  0.877  0.998          0.994  0.985  0.969  0.874  0.973
```

答える項目が減ると、事後確率はクラスの割合（事前分布）に頼る部分が大きくなります。1 人目の A2 のように、0.59 から 0.92 へ大きく変わる人もいます。後半の項目にあった、A2 を習得していないことを示す情報が使えなくなったためです。

## 分類の正確さと一貫性（classification accuracy / consistency）

推定したパタンがどれくらい当たっているかは、本当のパタンが分からない実データでは直接は測れません。そこで、モデルが正しいと仮定して、事後確率から当たる確率を推定します（Cui, Gierl & Chang, 2012; Wang et al., 2015）。受検者 $i$ を MAP でクラス $\hat c_i$ に分類したとき、それが正しい確率は事後確率 $P(\boldsymbol{\alpha}_{\hat c_i}\mid\boldsymbol{x}_i)$ そのものです。全員で平均したもの

$$
\hat\tau=\frac{1}{N}\sum_{i=1}^{N}P(\boldsymbol{\alpha}_{\hat c_i}\mid\boldsymbol{x}_i)
$$

を classification accuracy と呼びます。アトリビュートごとにも同じように求められます。もう 1 つの classification consistency は、同じ人が同じテストを 2 回独立に受けたときに、同じパタンに分類される確率の推定です。

```python
ca = res.classification_accuracy(y)
print(ca.patterns)
ca.attributes
```

```text:出力
   accuracy  consistency
0     0.731        0.623
  attribute  accuracy  consistency
0        A1     0.939        0.895
1        A2     0.938        0.892
2        A3     0.882        0.809
3        A4     0.850        0.808
4        A5     0.876        0.809
```

5 つのアトリビュートをすべて正しく当てる確率は 0.73 ほどです。アトリビュートごとに見ると、A1 と A2 は 0.94 ほどと高く、A3〜A5 は 0.85〜0.88 にとどまります。A4 と A5 を測る項目はそれぞれ 4 項目と 5 項目しかないので、分類が難しくなります。consistency はどの行でも accuracy より低く出ています（パタン全体で 0.62 ほど）。独立に 2 回テストを受けて同じ結果になる確率は「2 回とも正解する確率 + 2 回とも同じ誤分類になる確率」なので、1 回で当たる確率より小さくなるためです。

`ca.classes` はクラスごとの当たりやすさ、`ca.confusion` は「本当のクラス × 分類されたクラス」の推定表です。欠測があっても計算できるので、前半 10 項目だけの場合と比べます。

```python
ca_half = res.classification_accuracy(y_half)
pd.DataFrame({
    "all items": ca.attributes.set_index("attribute")["accuracy"],
    "first 10 items": ca_half.attributes.set_index("attribute")["accuracy"],
})
```

```text:出力
           all items  first 10 items
attribute                           
A1             0.939           0.855
A2             0.938           0.839
A3             0.882           0.856
A4             0.850           0.835
A5             0.876           0.852
```

前半 10 項目だけでは、どのアトリビュートも accuracy が下がり、特に A1 と A2 は 0.94 ほどから 0.84〜0.86 に下がります。

R の CDM パッケージの `cdm.est.class.accuracy()` や GDINA パッケージの `CA()` も同じ量を計算します。

### 機械学習の評価指標との対応

教師あり学習では正解ラベルと予測を直接比較しますが、DCM では本当の習得パタンが観測できません。そのため、ここで見た指標はすべて「モデルが正しいと仮定したとき、事後確率から計算される期待値」という位置づけになります。機械学習でよく使われる指標と対応づけると、次のようになります。

| DCM の指標 | 機械学習で対応する概念 |
| :--- | :--- |
| パタンの classification accuracy | マルチラベル分類の Exact Match Ratio（$2^K$ クラス分類の Accuracy）の期待値版 |
| アトリビュートの classification accuracy | ラベル別 Accuracy（全体平均は 1 − Hamming Loss）の期待値版 |
| `ca.confusion` | 混同行列（Confusion Matrix）の期待値版 |
| classification consistency | 予測の安定性・評価者間一致率（単純一致率や Cohen の $\kappa$）。テスト理論の再テスト信頼性の分類版 |

特にパタンの classification accuracy $\hat\tau=\frac{1}{N}\sum_{i=1}^{N}P(\boldsymbol{\alpha}_{\hat c_i}\mid\boldsymbol{x}_i)$ は、機械学習でいう **Average Confidence（最大予測確率の平均）** と同じ式です。モデルの予測確率が正しく較正（calibration）されていれば Average Confidence は実際の Accuracy に一致しますが、モデルが過信（overconfident）していると実際の正解率より高く出てしまいます。次の節では、まさにそのずれが起きる例を見ます。

## 推定した accuracy は当たっているか

classification accuracy は「モデルが正しい」という仮定のもとでの推定です。生成データで、推定した accuracy と、本当のパタンに対する実際の正解率を比べます。[第 4 章](./04-dina-dino)と同じ 15 項目の DINA から、先頭の 3, 6, 9, 12, 15 項目だけを使ったテストを作り、それぞれ 2000 人のデータで推定します。

```python
qs = pd.DataFrame(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
     [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
     [1, 1, 1], [1, 1, 1], [1, 0, 0]],
    columns=["A1", "A2", "A3"],
    index=[f"item{j + 1:02d}" for j in range(15)],
)
weights = 2 ** np.arange(qs.shape[1] - 1, -1, -1)      # パタンを数え上げ順の番号に

rows = []
for n_items in [3, 6, 9, 12, 15]:
    spec_s = fx.Model.uniform(fx.DINA(), q_matrix=qs.iloc[:n_items])
    sim = fx.simulate(spec_s, n_persons=2000, guessing=0.2, slip=0.1, seed=1)
    r = fx.fit(spec_s, sim.responses)
    est = r.classification_accuracy(sim.responses)
    classified = r.score(sim.responses, method="MAP").to_numpy()
    truth = sim.attributes.to_numpy()
    rows.append({
        "items": n_items,
        "estimated (pattern)": est.patterns["accuracy"].iloc[0],
        "actual (pattern)": (classified @ weights == truth @ weights).mean(),
        "estimated (A1)": est.attributes["accuracy"].iloc[0],
        "actual (A1)": (classified[:, 0] == truth[:, 0]).mean(),
    })
pd.DataFrame(rows)
```

```text:出力
ConvergenceWarning: EM did not converge in 2000 iterations (tol=1e-05).
   items  estimated (pattern)  actual (pattern)  estimated (A1)  actual (A1)
0      3                0.522             0.596           0.802        0.845
1      6                0.901             0.600           0.928        0.826
2      9                0.772             0.780           0.909        0.911
3     12                0.838             0.836           0.936        0.937
4     15                0.861             0.860           0.956        0.960
```

9 項目以上では、推定した accuracy と実際の正解率がよく一致しています。項目が増えるほど、どちらも上がります。

問題は 3 項目と 6 項目です。特に 6 項目では、推定は 0.90 なのに実際は 0.60 しか当たっていません。EM も 2000 回では収束しませんでした（出力の警告は 6 項目のときのものです）。

```python
for n_items in [6, 9]:
    ident = fx.check_identifiability(qs.iloc[:n_items], model="dina")
    print(n_items, "items: strict =", ident.strict, ident.conditions)
```

```text:出力
6 items: strict = False {'completeness': True, 'distinctness': True, 'repetition': False}
9 items: strict = True {'completeness': True, 'distinctness': True, 'repetition': True}
```

先頭 6 項目の Q 行列は、各アトリビュートを 2 項目ずつでしか測っておらず、[第 2 章](./02-attributes-and-q-matrix)の識別性の条件（どのアトリビュートも 3 項目以上で測る）を満たしません。識別できないモデルでは、推定値はデータに適合しても本当の値とは限らず、その推定値を前提にした accuracy も当てになりません。classification accuracy が高くても、Q 行列の識別性とモデルの当てはまり（[第 12 章](./12-model-fit)）を確かめてから信用します。

## まとめ

- 事後確率は、クラスの割合と尤度の積を正規化したもので、`res.posterior` と手計算が一致する。
- EAP はアトリビュートごとの習得確率、MAP は事後確率最大のクラス、MLE は尤度最大のクラス。クラスの割合が偏っていると MAP と MLE は大きく食い違う。
- 欠測のある回答もそのまま推定できる。答えた項目が少ないほど、結果はクラスの割合に左右され、accuracy も下がる。
- classification accuracy は分類が当たる確率、classification consistency は同じテストを 2 回受けたときに同じ分類になる確率を、モデルが正しいという仮定のもとで推定する。識別できない Q 行列では、推定した accuracy が実際より大幅に高く出ることがある。

## 参考文献

- Cui, Y., Gierl, M. J., & Chang, H.-H. (2012). Estimating classification consistency and accuracy for cognitive diagnostic assessment. *Journal of Educational Measurement*, 49(1), 19–38.
- Wang, W., Song, L., Chen, P., Meng, Y., & Ding, S. (2015). Attribute-level and pattern-level classification consistency and accuracy indices for cognitive diagnostic assessment. *Journal of Educational Measurement*, 52(4), 457–476.
