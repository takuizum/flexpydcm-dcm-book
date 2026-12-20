---
title: "その先へ: 多母集団・多値反応・縦断データ・ノンパラメトリック分類"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1OQdm0XAT6opIApzUKuLQunroHbslMRWq)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

最後の章では、本書の本筋では扱わなかった発展的な話題を、短い例で紹介します。どれも flexpydcm で動かせます。詳しくは各節の参考文献と、flexpydcm の関数の説明（`help(fx.Model.sequential)` など）を見てください。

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


## 1. 多母集団モデルと DIF

### 集団ごとの習得率

PISA のデータには性別（`female`）が入っています。集団ごとに構造モデル（クラスの割合）を別々に推定するのが多母集団モデルです。項目パラメタは集団で共通にします。

```python
def load_pisa_group():
    """PISA 2000 読解の性別（第 1 章と同じ受験者の順）。"""
    url = "https://raw.githubusercontent.com/cran/CDM/master/data/data.pisa00R.ct.rda"
    with urllib.request.urlopen(url) as f:
        d = rdata.read_rda(io.BytesIO(f.read()))["data.pisa00R.ct"]["data"]
    return d["female"].map({0: "male", 1: "female"}).reset_index(drop=True).rename("group")


group = load_pisa_group()
group.value_counts()
```

```text:出力
group
female    570
male      525
Name: count, dtype: int64
```

```python
spec = fx.Model.uniform(fx.LLM(), q_matrix=q)
single = fx.fit(spec, y, method=fx.EM(max_iter=5000))
grouped = fx.fit(spec.with_groups(male=fx.Saturated(), female=fx.Saturated()), y, group=group,
                 method=fx.EM(max_iter=5000))
print(fx.lr_test(single, grouped).loc["full", ["x2", "df", "p"]])
grouped.attributes.pivot(index="attribute", columns="group", values="prevalence")
```

```text:出力
x2    1.138e+02
df    3.100e+01
p     2.147e-11
Name: full, dtype: float64
group      female   male
attribute               
A1          0.709  0.471
A2          0.688  0.413
A3          0.564  0.640
A4          0.476  0.460
A5          0.561  0.643
```

クラスの割合は性別ではっきり違います（尤度比検定）。A1（情報を見つける）と A2（主旨をつかむ）は女子の習得率が高く、A3 と A5 は男子のほうが少し高くなっています。

### DIF

この比較は「項目パラメタが集団で同じ」という前提に立っています。ある項目が、同じ習得パタンでも集団によって正答しやすさが違うとき、その項目には特異項目機能（DIF; differential item functioning）があると言います。`dif()` は、項目を 1 つずつ集団で別々に推定し直して検定します。既定は Wald 検定（Hou, de la Torre & Nandakumar, 2014）で、ここでは `test="lr"` を指定して尤度比検定を使います。

```python
dif = grouped.dif(y, group=group, test="lr")
dif.sort_values("p")[["item", "x2", "df", "p", "adj_p"]].head(5)
```

```text:出力
        item      x2  df          p  adj_p
1   R040Q03A  23.893   4  8.391e-05  0.002
18   R216Q06  13.586   3  3.527e-03  0.067
0    R040Q02  10.751   3  1.315e-02  0.237
19   R236Q01  10.400   3  1.546e-02  0.263
11   R110Q04  10.246   3  1.659e-02  0.265
```

Holm 法で調整した後も有意なのは R040Q03A だけです。DIF のある項目が見つかったら、その項目のパラメタを集団で別々にしたモデル（`free_across_groups()`）で習得率を推定し直し、結論が変わるかを確かめます。

```python
freed = fx.fit(spec.with_groups(male=fx.Saturated(), female=fx.Saturated())
               .free_across_groups(items=["R040Q03A"]), y, group=group, method=fx.EM(max_iter=5000))
freed.attributes.pivot(index="attribute", columns="group", values="prevalence")
```

```text:出力
IdentificationWarning: The standard errors of 5 of 128 free parameters cannot be computed: the information matrix is not positive definite there (log(00011/11101) (female), log(01011/11101) (female), log(01100/11101) (female), log(01111/11101) (female), log(10001/11101) (female)). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
group      female   male
attribute               
A1          0.707  0.476
A2          0.678  0.411
A3          0.568  0.640
A4          0.500  0.328
A5          0.538  0.652
```

R040Q03A を集団で別々にすると、A4（推論する）の習得率の男女差が 0.02 から 0.17 に広がります。R040Q03A は A4 を測る 4 項目の 1 つです。A4 を測る項目が少ないので、1 項目の扱いで A4 についての結論が変わってしまいます。[第 1 章](./01-from-irt-to-dcm)から何度も出てきた A4 の不安定さが、ここにも表れています。

## 2. 多値の反応: 系列モデル

部分点のある項目（0, 1, 2 点など）は、系列 G-DINA モデル（sequential G-DINA; Ma & de la Torre, 2016）で扱えます。「1 点に達する段階」「1 点から 2 点に進む段階」というように、段階ごとに q ベクトルを持たせます。Q 行列は（項目, 段階）の 2 段のインデックスで書きます。

```python
q_seq = pd.DataFrame(
    [[1, 0], [0, 1],   # p1: 1 段階目は A1、2 段階目は A2
     [1, 0], [1, 1],   # p2: 1 段階目は A1、2 段階目は A1 と A2
     [1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]],
    index=pd.MultiIndex.from_tuples([("p1", 1), ("p1", 2), ("p2", 1), ("p2", 2),
                                     ("b1", 1), ("b2", 1), ("b3", 1), ("b4", 1), ("b5", 1), ("b6", 1)]),
    columns=["A1", "A2"],
)
seq = fx.Model.sequential(fx.GDINA(), q_matrix=q_seq)
sim_seq = fx.simulate(seq, 800, guessing=0.15, slip=0.1, seed=4)
res_seq = fx.fit(seq, sim_seq.responses)
print(sim_seq.responses.max().to_dict())
res_seq.item_probabilities.head(8)
```

```text:出力
{'p1': 2.0, 'p2': 2.0, 'b1': 1.0, 'b2': 1.0, 'b3': 1.0, 'b4': 1.0, 'b5': 1.0, 'b6': 1.0}
  item  step pattern  probability
0   p1     1       0        0.162
1   p1     1       1        0.893
2   p1     2       0        0.141
3   p1     2       1        0.869
4   p2     1       0        0.127
5   p2     1       1        0.886
6   p2     2      00        0.263
7   p2     2      01        0.579
```

`probability` は、その段階に進めた人が次の点に達する確率です。p2 の 2 段階目は A1 と A2 の両方を求めるので、4 つのパタンそれぞれに確率があります。

```python
map_seq = res_seq.score(sim_seq.responses, method="MAP")
float((map_seq.to_numpy() == sim_seq.attributes.to_numpy()).all(axis=1).mean())
```

```text:出力
0.90875
```

生成した習得パタンと MAP 推定がすべてのアトリビュートで一致した人は 9 割でした。

PISA 2000 の読解にも、R077Q03、R088Q03、R088Q04T の 3 つの部分点の項目があります。本書の Q 行列（Chen & Chen, 2016）はこれらを含まないので使いませんでした。使うには、段階ごとの q ベクトルを内容から決める必要があります。

## 3. 縦断データ: 習得の変化

同じ人に 2 回以上テストをすると、アトリビュートの習得がどう変わったかを調べられます。flexpydcm の `Model.longitudinal()` は、習得パタンが時点から時点へマルコフ連鎖で移る隠れマルコフモデル（Li, Cohen, Bottge & Templin, 2016）です。2 時点なら Madison & Bradshaw (2018) の transition DCM と同じです。

```python
q_lon = pd.DataFrame([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1]],
                     index=[f"i{j + 1}" for j in range(8)], columns=["A1", "A2"])
lon = fx.Model.uniform(fx.DINA(), q_matrix=q_lon).longitudinal(times=2)
sim_lon = fx.simulate(lon, 500, guessing=0.15, slip=0.1, seed=3)
print(sim_lon.responses.columns[:10].tolist())
res_lon = fx.fit(lon, sim_lon.responses)
res_lon.attribute_transitions
```

```text:出力
['i1_t1', 'i2_t1', 'i3_t1', 'i4_t1', 'i5_t1', 'i6_t1', 'i7_t1', 'i8_t1', 'i1_t2', 'i2_t2']
  from_time to_time attribute  from  to  probability
0        t1      t2        A1     0   0        0.670
1        t1      t2        A1     0   1        0.330
2        t1      t2        A1     1   0        0.127
3        t1      t2        A1     1   1        0.873
4        t1      t2        A2     0   0        0.719
5        t1      t2        A2     0   1        0.281
6        t1      t2        A2     1   0        0.069
7        t1      t2        A2     1   1        0.931
```

データの列は「項目名_時点」です。`simulate()` は既定で、未習得のアトリビュートを確率 0.3 で習得し、習得済みのものを確率 0.1 で失うように生成します。推定値はこの値に近くなっています。項目パラメタは既定で時点を通じて同じ（測定不変）です。

```python
res_lon.attributes
```

```text:出力
  time attribute  prevalence
0   t1        A1       0.498
1   t1        A2       0.461
2   t2        A1       0.600
3   t2        A2       0.581
```

## 4. 選択肢の情報を使う: MC-DINA

多肢選択式の項目では、誤答の選択肢にも情報があります。「通分を忘れるとこの選択肢を選ぶ」というように、選択肢ごとに q ベクトルを決めておけば、どの誤答を選んだかから習得パタンを推定できます。これが MC-DINA モデル（de la Torre, 2009）で、flexpydcm では `Model.mc_dina()` で指定します。Q 行列は（項目, 選択肢）の 2 段のインデックスで、選択肢ごとに 1 行です。本書のデータは正誤に採点済みなので、例は省きます。

## 5. 多値のアトリビュート

アトリビュートを「習得・未習得」の 2 値ではなく、「0, 1, 2」のような段階で表すこともできます。`Model.uniform(..., attribute_levels=3)` で段階の数を指定し、Q 行列には項目が求める段階を書きます。一般診断モデル（GDM; von Davier, 2008）は、段階が等間隔だとして主効果をロジット尺度で足し合わせるモデルで、2 値のアトリビュートでは LLM と同じです。

## 6. ノンパラメトリック分類

パラメトリックなモデルを当てはめるには、ある程度の人数が必要です。ノンパラメトリック分類（NPC; Chiu & Douglas, 2013）は、各人の反応パタンを、各習得パタンの理想反応と比べ、ハミング距離が最も小さいパタンに分類します。推定するパラメタがないので、人数が少なくても使えます。

```python
npc = fx.classify(y, q_matrix=q, method=fx.NPC(gate="and"))
dina = fx.fit(fx.Model.uniform(fx.DINA(), q_matrix=q), y)
map_dina = dina.score(y, method="MAP")
agree = npc.patterns.to_numpy() == map_dina.to_numpy()
print("pattern agreement:", agree.all(axis=1).mean().round(3))
print("attribute agreement:", dict(zip(q.columns, agree.mean(axis=0).round(3).tolist())))
print("persons with ties:", (npc.n_tied > 1).mean().round(3))
```

```text:出力
pattern agreement: 0.513
attribute agreement: {'A1': 0.861, 'A2': 0.911, 'A3': 0.852, 'A4': 0.797, 'A5': 0.825}
persons with ties: 0.407
IdentificationWarning: The standard errors of 9 of 71 free parameters cannot be computed: the information matrix is not positive definite there (log(00000/11111), log(00001/11111), log(00010/11111), log(00100/11111), log(00101/11111) and 4 more). They may not be identified, or an estimate is at the boundary (a probability at the bound, a class proportion near 0); see FitResult.parameters, latent and classes.
```

DINA の MAP とパタンが完全に一致するのは半分ほどで、アトリビュートごとには 8〜9 割が一致します。4 割の人は、距離が最も小さいパタンが複数あって決まりません（同点）。PISA の Q 行列では区別できないパタンがあるためで、[第 4 章](./04-dina-dino)の話と同じです。NPC は手軽ですが、同点の扱いと、どの程度確かな分類かを示せない点に注意が必要です。flexpydcm には、理想反応を推定で重み付けする一般化 NPC（`fx.GNPC()`）もあります。

## 7. さらに学ぶために

- **日本語の文献**: 山口 (2024) は DCM の推定法の近年の展開を整理しています。佐宗・岡元・宇佐美 (2024) は、小さな標本での推定の精度を、モデルの誤設定と推定法の違いに着目して調べています。本書の用語もこの 2 本に合わせました（[付録 A](./90-glossary)の用語集を見てください）。
- **LLM の評価への応用**: [第 14 章](./14-llm-q-matrix)で触れた Liu, Xu & Gu (2026) のように、LLM 自身が何をできるかを DCM で診断する研究も出てきています。
- **本書で扱わなかった話題**: 適応型テスト（CD-CAT）、MCMC によるベイズ推定、連続的な潜在特性とアトリビュートを両方持つモデルなどがあります。

## まとめ

- `with_groups()` で集団ごとの習得率を推定し、`dif()` で DIF を検定できる。
- 部分点のある項目は系列モデル（`Model.sequential()`）、多肢選択の誤答は MC-DINA（`Model.mc_dina()`）で扱える。
- 縦断データは `longitudinal()` で、習得の変化（遷移確率）を推定できる。
- ノンパラメトリック分類（`fx.classify()`）は少人数でも使えるが、同点と精度の示し方に注意が要る。

ここまで読んでくださって、ありがとうございました。付録には、用語集、データの出典と利用条件、記号と R パッケージとの対応、参考文献をまとめています。

## 参考文献

- Chen, H., & Chen, J. (2016). Exploring reading comprehension skill relationships through the G-DINA model. *Educational Psychology*, 36(6), 1049–1064.
- Chiu, C.-Y., & Douglas, J. (2013). A nonparametric approach to cognitive diagnosis by proximity to ideal response patterns. *Journal of Classification*, 30(2), 225–250. https://doi.org/10.1007/s00357-013-9132-9
- de la Torre, J. (2009). A cognitive diagnosis model for cognitively based multiple-choice options. *Applied Psychological Measurement*, 33(3), 163–183. https://doi.org/10.1177/0146621608320523
- Hou, L., de la Torre, J., & Nandakumar, R. (2014). Differential item functioning assessment in cognitive diagnostic modeling: Application of the Wald test to investigate DIF in the DINA model. *Journal of Educational Measurement*, 51(1), 98–125. https://doi.org/10.1111/jedm.12036
- Li, F., Cohen, A., Bottge, B., & Templin, J. (2016). A latent transition analysis model for assessing change in cognitive skills. *Educational and Psychological Measurement*, 76(2), 181–204. https://doi.org/10.1177/0013164415588946
- Liu, J., Xu, Z., & Gu, Y. (2026). Scalable text-embedding-informed cognitive diagnosis of large language models. arXiv:2603.14676. https://doi.org/10.48550/arXiv.2603.14676
- Ma, W., & de la Torre, J. (2016). A sequential cognitive diagnosis model for polytomous responses. *British Journal of Mathematical and Statistical Psychology*, 69(3), 253–275. https://doi.org/10.1111/bmsp.12070
- Madison, M. J., & Bradshaw, L. P. (2018). Assessing growth in a diagnostic classification model framework. *Psychometrika*, 83(4), 963–990. https://doi.org/10.1007/s11336-018-9638-5
- von Davier, M. (2008). A general diagnostic model applied to language testing data. *British Journal of Mathematical and Statistical Psychology*, 61(2), 287–307. https://doi.org/10.1348/000711007X193957
- 佐宗駿・岡元紀・宇佐美慧 (2024). 小サンプルサイズ下での認知診断モデルの推定精度の検討——モデルの誤設定の影響と推定法の違いに着目して——. 統計数理, 72(1), 121–146.
- 山口一大 (2024). 近年の診断分類モデルの推定法の展開. 統計数理, 72(1), 93–119.
