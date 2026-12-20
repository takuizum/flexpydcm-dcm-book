---
title: "アトリビュートと Q 行列"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1EciyBuZ5ZAWFjJ_3P_pDrnlC_sLPfDgk)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

DCM の出力が意味を持つかどうかは、ほとんど Q 行列で決まります。この章では、アトリビュートとアトリビュート習得パタンを数え上げ、Q 行列の読み方と、Q 行列から決まる理想反応、そして Q 行列が満たすべき識別性の条件について説明します。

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

## アトリビュートとは

アトリビュートは、テストで「できる・できない」を判定したい知識や技能の単位です。何をアトリビュートにするかはデータからは決まらず、テストを作った人や教科の専門家が、学習の理論や課題の分析から決めます。良いアトリビュートには、次の性質があります。

- **指導につながる**: 「未習得」と分かったときに、何を教えればよいかが分かる粒度である。
- **項目から観察できる**: そのアトリビュートの有無で正答確率が変わる項目が、テストに複数ある。
- **互いに区別できる**: 2 つのアトリビュートが、いつも同じ項目のセットでしか測られていない、ということがない。

PISA の読解では、Chen & Chen (2016) が読解の過程についての先行研究と項目の分析から、5 つのアトリビュートを定めました（[第 0 章](./00-introduction)の表）。

## アトリビュート習得パタン

$K$ 個のアトリビュートそれぞれが 0 か 1 をとるので、アトリビュート習得パタンは $2^K$ 通りあります。$K=5$ の 32 通りを並べてみます。

```python
K = q.shape[1]
patterns = np.array(list(itertools.product([0, 1], repeat=K)))
print(patterns.shape)
pd.DataFrame(patterns, columns=q.columns).head(6)
```

```text:出力
(32, 5)
   A1  A2  A3  A4  A5
0   0   0   0   0   0
1   0   0   0   0   1
2   0   0   0   1   0
3   0   0   0   1   1
4   0   0   1   0   0
5   0   0   1   0   1
```

flexpydcm はパタンを `"01101"` のような文字列で表します。並び順は上と同じ（左から A1, …, A5、`00000` から `11111` へ 2 進数の順）です。

$K$ が増えるとパタンの数は急に増えます。$K=8$ で 256、$K=13$ で 8192 です。クラスの数が受検者数に近づくと、各クラスに割りあてられる人数が減少し、クラス割合のパラメタを安定して推定できなくなります。そのため、むやみにアトリビュートを増やす訳にはいきません。アトリビュートの数は、指導の細かさと推定の安定性のトレードオフとなっています。この兼ね合いを考える方法（構造モデル）は[第 15 章](./15-structural-models)で扱います。

## Q 行列

**Q 行列**は、項目 $j$ を解くのにアトリビュート $k$ が必要なら $q_{jk}=1$、そうでなければ $q_{jk}=0$ とした $J\times K$ の行列です（Tatsuoka, 1983）。PISA の Q 行列の全体を見ます。

```python
q
```

```text:出力
          A1  A2  A3  A4  A5
R040Q02    1   0   1   0   0
R040Q03A   1   0   1   1   0
R040Q03B   0   0   0   1   1
R040Q04    0   1   1   1   0
R040Q06    1   0   1   0   0
R077Q02    1   1   0   0   0
R077Q04    1   1   1   0   0
R077Q06    0   1   0   0   1
R088Q01    0   1   1   0   0
R088Q07    0   1   0   0   1
R110Q01    1   1   0   0   1
R110Q04    1   0   1   0   0
R110Q05    1   0   0   0   0
R110Q06    0   1   1   0   0
R216Q01    0   1   0   0   0
R216Q02    1   0   0   0   1
R216Q03T   0   1   1   0   0
R216Q04    0   1   1   0   0
R216Q06    0   1   0   1   0
R236Q01    1   0   1   0   0
```

1 のマスをアトリビュートごとの色で塗ると、どの項目がどのアトリビュートを要求するかが見やすくなります（本書の表紙も、この Q 行列を項目とアトリビュートの二部グラフとして描いたものです）。

![PISA 2000 読解の Q 行列](/images/flexpydcm-dcm/02-attributes-and-q-matrix-q.png)

列の合計は「そのアトリビュートを測る項目の数」、行の合計は「その項目が要求するアトリビュートの数」です。

```python
print(q.sum(axis=0))
print(q.sum(axis=1).value_counts().sort_index())
```

```text:出力
A1    10
A2    12
A3    11
A4     4
A5     5
dtype: int64
1     2
2    14
3     4
Name: count, dtype: int64
```

A4（推論する）は 4 項目、A5（評価し意見を述べる）は 5 項目でしか測られていません。[第 1 章](./01-from-irt-to-dcm)で A4 の推定がおかしな形になったのは、このことと関係しています。また、1 つのアトリビュートだけを要求する項目は 2 項目（R110Q05 が A1 だけ、R216Q01 が A2 だけ）しかありません。この点は後の識別性の話で問題になってきます。

### Q 行列の組立

PISA の項目は問題文が公開されていないものがあるので、Q 行列の作り方を見るには、問題文が分かっている例のほうが向いています。Tatsuoka の分数の引き算のテスト（536 人 × 20 項目）は、DCM の研究で最もよく使われるデータの一つで、flexpydcm に同梱されています。Q 行列は de la Torre & Douglas (2004) の 8 アトリビュートのものです。

```python
frac = fx.datasets.load_fraction_subtraction()
qf = frac.q_matrix
qf.columns.tolist()
```

```text:出力
['convert_whole',
 'separate_whole',
 'simplify_first',
 'common_denominator',
 'borrow_whole',
 'column_borrow',
 'subtract_numerators',
 'reduce_answer']
```

| 記号 | 列名 | アトリビュート |
|---|---|---|
| α1 | convert_whole | 整数を分数に直す |
| α2 | separate_whole | 帯分数の整数部分を分ける |
| α3 | simplify_first | 引く前に仮分数を直す |
| α4 | common_denominator | 通分する |
| α5 | borrow_whole | 整数部分から 1 を借りる |
| α6 | column_borrow | 分子どうしを引くために繰り下げる |
| α7 | subtract_numerators | 分子を引く |
| α8 | reduce_answer | 答えを約分する |

問題文（Tatsuoka, 1984。R の edmdata パッケージの説明による）と Q 行列を並べると、行の意味を（うまく作られているケースでは）解釈できます。

```python
items = [
    "5/3 - 3/4", "3/4 - 3/8", "5/6 - 1/9", "3 1/2 - 2 3/2", "4 3/5 - 3 4/10",
    "6/7 - 4/7", "3 - 2 1/5", "2/3 - 2/3", "3 7/8 - 2", "4 4/12 - 2 7/12",
    "4 1/3 - 2 4/3", "11/8 - 1/8", "3 3/8 - 2 5/6", "3 4/5 - 3 2/5", "2 - 1/3",
    "4 5/7 - 1 4/7", "7 3/5 - 2 4/5", "4 1/10 - 2 8/10", "4 - 1 4/3", "4 1/3 - 1 5/3",
]
short = ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8"]
pd.concat([pd.Series(items, index=qf.index, name="problem"),
           qf.set_axis(short, axis=1)], axis=1)
```

```text:出力
             problem  a1  a2  a3  a4  a5  a6  a7  a8
F1         5/3 - 3/4   0   0   0   1   0   1   1   0
F2         3/4 - 3/8   0   0   0   1   0   0   1   0
F3         5/6 - 1/9   0   0   0   1   0   0   1   0
F4     3 1/2 - 2 3/2   0   1   1   0   1   0   1   0
F5    4 3/5 - 3 4/10   0   1   0   1   0   0   1   1
F6         6/7 - 4/7   0   0   0   0   0   0   1   0
F7         3 - 2 1/5   1   1   0   0   0   0   1   0
F8         2/3 - 2/3   0   0   0   0   0   0   1   0
F9         3 7/8 - 2   0   1   0   0   0   0   0   0
F10  4 4/12 - 2 7/12   0   1   0   0   1   0   1   1
F11    4 1/3 - 2 4/3   0   1   0   0   1   0   1   0
F12       11/8 - 1/8   0   0   0   0   0   0   1   1
F13    3 3/8 - 2 5/6   0   1   0   1   1   0   1   0
F14    3 4/5 - 3 2/5   0   1   0   0   0   0   1   0
F15          2 - 1/3   1   0   0   0   0   0   1   0
F16    4 5/7 - 1 4/7   0   1   0   0   0   0   1   0
F17    7 3/5 - 2 4/5   0   1   0   0   1   0   1   0
F18  4 1/10 - 2 8/10   0   1   0   0   1   1   1   0
F19        4 - 1 4/3   1   1   1   0   1   0   1   0
F20    4 1/3 - 1 5/3   0   1   1   0   1   0   1   0
```

たとえば F4「3 1/2 − 2 3/2」は、帯分数の整数部分を分け（α2）、引く数の 3/2 を先に 1 1/2 に直し（α3）、整数部分から借りて（α5）、分子を引く（α7）、と読めます。F8「2/3 − 2/3」は分子を引くだけ（α7）です。Q 行列は「この問題を正しく解くには何ができている必要があるか」を項目ごとに書いた表であり、作る人の解き方の想定がそのまま入ります。同じ問題でも、解き方が違えば Q 行列も変わりえます。

:::message
Q 行列を専門家が作る作業は手間がかかり、作る人によってぶれます。データから Q 行列を点検・推定する方法は[第 13 章](./13-q-matrix-validation)で、LLM に Q 行列の下書きを作らせる近年の研究は[第 14 章](./14-llm-q-matrix)で扱います。
:::

## 理想反応

アトリビュート習得パタン $\boldsymbol{\alpha}$ の受検者が、項目 $j$ の要求するアトリビュートを**すべて**習得しているかどうかを

$$
\eta_j(\boldsymbol{\alpha})=\prod_{k=1}^{K}\alpha_k^{q_{jk}}
$$

と書きます。$q_{jk}=0$ のアトリビュートは $\alpha_k^0=1$ なので積に影響しません。$\eta_j(\boldsymbol{\alpha})$ を並べたベクトルを**理想反応**（ideal response）と呼びます。当て推量もスリップもない理想的な状況で、そのパタンの受検者が返すはずの反応です。

32 パタン × 20 項目の理想反応を NumPy で計算します。

```python
Q = q.to_numpy()
# eta[c, j] = 1 if pattern c has every attribute item j requires
eta = (patterns @ Q.T == Q.sum(axis=1)).astype(int)
ideal = pd.DataFrame(eta, index=["".join(map(str, p)) for p in patterns], columns=q.index)
ideal.iloc[:8, :10]
```

```text:出力
       R040Q02  R040Q03A  R040Q03B  R040Q04  R040Q06  R077Q02  R077Q04  R077Q06  R088Q01  R088Q07
00000        0         0         0        0        0        0        0        0        0        0
00001        0         0         0        0        0        0        0        0        0        0
00010        0         0         0        0        0        0        0        0        0        0
00011        0         0         1        0        0        0        0        0        0        0
00100        0         0         0        0        0        0        0        0        0        0
00101        0         0         0        0        0        0        0        0        0        0
00110        0         0         0        0        0        0        0        0        0        0
00111        0         0         1        0        0        0        0        0        0        0
```

32 パタンすべてを描くと次のようになります。行がパタン、列が項目で、黒いマスが理想反応 1 です。たとえば項目 R110Q05 は A1 だけを要求するので、A1 を習得している 16 パタン（1 から始まる行）がすべて黒になります。

![32 パタン × 20 項目の理想反応](/images/flexpydcm-dcm/02-attributes-and-q-matrix-ideal.png)

ここで大事なのは、**違うパタンが同じ理想反応を持つことがある**という点です。同じ理想反応を持つパタンの組を数えます。

```python
groups = {}
for pattern, row in ideal.iterrows():
    groups.setdefault(tuple(row), []).append(pattern)
print(len(groups), "distinct ideal responses for", len(ideal), "patterns")
for members in groups.values():
    if len(members) > 1:
        print(members)
```

```text:出力
25 distinct ideal responses for 32 patterns
['00000', '00001', '00010', '00100', '00101', '00110']
['00011', '00111']
['10000', '10010']
```

32 パタンに対して、理想反応は 25 通りしかありません。たとえば `00000`・`00001`・`00010`・`00100`・`00101`・`00110` の 6 パタンは、どの項目でも理想反応が 0 です。A1 も A2 も習得していないと、A3・A4・A5 のどれを習得していても、R040Q03B（A4 と A5）以外の項目の要求は満たせません。そして R040Q03B の要求を満たすには A4 と A5 の両方が必要です。A3・A4・A5 のどれか 1 つだけを要求する項目がないことが、こうした「見分けのつかないパタン」を生んでいます。

[第 4 章](./04-dina-dino)で見る DINA モデルは、正答確率が理想反応だけで決まるモデルです。DINA では、理想反応が同じパタンどうしはデータから区別できません。もっと柔軟なモデル（G-DINA など）なら区別できる場合がありますが、それも Q 行列の形次第です。

## 識別性

**識別性**（identifiability）は、データの分布からモデルのパラメタが一意に決まるかどうかという性質です。違う 2 組のパラメタが同じ反応の分布を生むなら、受検者をいくら増やしても、データからはどちらが正しいか決められません。前の節の「見分けのつかないパタン」はその一例です。DCM では Q 行列の形が識別性を左右します。

識別性には、強さの違う 2 つの考え方があります。

- **厳密な識別性**（strict identifiability）: パラメタがどんな値でも、データの分布からパラメタが 1 つに決まる。
- **generic identifiability**: 例外となる値はあるが、ごく特殊な値に限られる。たとえば、違うクラスの正答確率がすべての項目でたまたまぴったり同じになる、といった値です。パラメタを連続分布から適当に選べば、例外に当たる確率は 0 です（例外の集合の測度が 0 である、といいます）。

実際のデータでパラメタがちょうど例外の値になることはまずないので、応用上は generic identifiability が成り立てば十分と考えます。日本語の論文で定まった訳語は見当たらないので、本書では英語のまま使います。本質的には「ほぼすべての値で識別できる」と言い換えることができるでしょう。

Gu & Xu (2021) は、DINA・DINO モデルについて、次の 3 つの条件がそろうことが厳密な識別性の必要十分条件であることを示しました。

1. **完全性**（completeness）: 行を並べ替えると、Q 行列の上に $K\times K$ の単位行列が現れる。つまり、各アトリビュートについて、そのアトリビュートだけを要求する項目がある。
2. **区別性**（distinctness）: 単位行列を除いた残りの Q 行列の列が、互いに異なる。
3. **反復**（repetition）: 各アトリビュートが少なくとも 3 項目で要求される。

G-DINA のような一般的なモデルでは、この 3 つは厳密な識別性の必要条件にとどまります。generic identifiability のための条件は、もう少し緩和されたものです（Gu & Xu, 2021）。

- **generic completeness**: 行を並べ替えると、対角がすべて 1 の $K\times K$ の部分行列が現れる。完全性と違い、対角の外が 1 でもかまいません。これと反復が必要条件です。
- **double generic completeness**: そのような部分行列が重ならずに 2 つ取れて、残りの行がどのアトリビュートも少なくとも 1 回は要求している。これが十分条件です。

flexpydcm の `check_identifiability` はこれらの条件を判定します。結果の `strict` が厳密な識別性、`generic` がほぼすべての値で識別できるかを表します。`model="dina"` では DINA・DINO の条件を、`model="general"` では G-DINA など、より一般的なモデルの条件を使います。

```python
fx.check_identifiability(q, model="dina")
```

```text:出力
QMatrixIdentifiability(strict=False, generic=False, conditions={'completeness': False, 'distinctness': False, 'repetition': True})
```

```python
fx.check_identifiability(q, model="general")
```

```text:出力
QMatrixIdentifiability(strict=False, generic=True, conditions={'completeness': False, 'distinctness': False, 'repetition': True, 'generic_completeness': True, 'double_generic_completeness': True})
```

PISA の Q 行列は、A3・A4・A5 だけを要求する項目がないので完全性を満たさず、DINA では厳密に識別できません。一方、G-DINA などの一般的なモデルでは double generic completeness を満たすので、ほぼすべての値で識別できます（`generic=True`）。分数の引き算の Q 行列も調べてみます。

```python
fx.check_identifiability(qf, model="general")
```

```text:出力
QMatrixIdentifiability(strict=False, generic=False, conditions={'completeness': False, 'distinctness': False, 'repetition': False, 'generic_completeness': True, 'double_generic_completeness': False})
```

こちらは完全性・区別性に加えて、反復の条件も満たしません。反復は一般的なモデルでも必要条件なので、ほぼすべての値で識別できるとも言えません（`generic=False`）。各アトリビュートを要求する項目の数を数えるとその理由が分かります。

```python
qf.sum(axis=0)
```

```text:出力
convert_whole           3
separate_whole         13
simplify_first          3
common_denominator      5
borrow_whole            8
column_borrow           2
subtract_numerators    19
reduce_answer           3
dtype: int64
```

column_borrow（α6）は F1 と F18 の 2 項目でしか要求されず、3 項目に届きません。よく使われるデータの Q 行列でも、識別性の条件を満たしているとは限らないのです。

:::message alert
識別性の条件を満たさない Q 行列で適当なモデルの推定を実行しても、たいていのソフトウェアでは何らかの数値が返ってきます（中にはプログラム実行前にそれら条件をチェックして、警告やエラーを返すものもあるかもしれません。flexpydcm は特に警告は出しません）。その数値は初期値によって変わったり、パタンの割合が一つに決まらなかったり、推定の標準誤差が極端に大きい、もしくはその計算が破綻したりします。推定する前に `check_identifiability` で確かめる習慣をつけてください。
:::

## まとめ

- アトリビュートは指導につながり、項目から観察でき、互いに区別できる単位として、専門家が決める。
- Q 行列は「項目を解くのにどのアトリビュートが必要か」の表で、作る人の解き方の想定が入る。
- 理想反応 $\eta_j(\boldsymbol{\alpha})$ が同じパタンは、DINA モデルでは区別できない。
- Q 行列の識別性（完全性・区別性・反復）を `check_identifiability` で確かめる。

:::message
関連するチュートリアル: 「チュートリアル 4: Q 行列の点検」。
:::

## 参考文献

- de la Torre, J., & Douglas, J. A. (2004). Higher-order latent trait models for cognitive diagnosis. *Psychometrika*, 69(3), 333–353.
- Gu, Y., & Xu, G. (2021). Sufficient and necessary conditions for the identifiability of the Q-matrix. *Statistica Sinica*, 31(1), 449–472.
- Tatsuoka, K. K. (1983). Rule space: An approach for dealing with misconceptions based on item response theory. *Journal of Educational Measurement*, 20(4), 345–354.
- Tatsuoka, K. K. (1984). *Analysis of errors in fraction addition and subtraction problems* (Final report for NIE-G-81-0002). University of Illinois.
