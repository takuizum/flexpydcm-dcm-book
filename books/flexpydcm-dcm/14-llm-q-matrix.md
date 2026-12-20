---
title: "LLM で Q 行列をつくる"
free: true
---

:::message
**Colab で動かす**: [Google Colab で開く](https://colab.research.google.com/drive/1H2ccievCQo66CmQuO05DFbCzPf7Bf-cV)（開いたら「ファイル → ドライブにコピーを保存」で自分のコピーを作ってから実行してください）
:::

Q 行列は、専門家が項目を 1 つずつ読み、どのアトリビュートが必要かを判断して作ります。項目が多いと手間がかかり、専門家どうしで判断が割れることもあります。ここ 2〜3 年、この作業を大規模言語モデル（LLM）に手伝わせる研究が急に増えました。この章では、まず研究で分かってきたことを整理し、次に分数の引き算のデータで「LLM に Q 行列の下書きを作らせ、データと専門家の Q 行列で点検する」流れを手を動かして確かめます。

:::message
この章の LLM は、大規模言語モデル（large language model）の略です。[第 6 章](./06-reduced-models)以降に出てくる下位モデルの linear logistic model（LLM、flexpydcm の `fx.LLM()`）とは別のものです。略語が同じなので、取り違えないように注意してください。
:::

:::message
この章のコードは、API キーがなくても最後まで動きます。LLM に問い合わせるセルは「任意」にしてあり、Google の Gemini API の無料枠を使えば、お金をかけずに実際に動かせます。コード上では、ダミーとして本書の執筆中に得た出力が埋め込んであります。この出力の扱いには注意が必要ので、後で詳しく説明します。
:::

## LLM を使った Q 行列作成に関する先行研究

### 基本の手順

LLM による Q 行列の作成は、以下のような手順で行われることが多いようです。

1. 項目の問題文と、アトリビュートの定義を LLM に渡す
2. 各項目にどのアトリビュートが必要かを答えさせ、Q 行列にする
3. 専門家が作った Q 行列と、要素ごとの一致率や Cohen の κ で比べる
4. 回答データに DCM を当てはめ、Q 行列ごとに適合度や分類を比べる

3 は「専門家と同じ判断ができるか」、4 は「データをうまく説明できるか」を見ています。この 2 つは同じではありません。

### 主な研究例

**専門家の Q 行列との一致**: Fan, Bialo & Li (2026) は、Li & Suen (2013) が検証した読解テストの Q 行列を基準に、複数の AI ツールに Q 行列を作らせました。2025 年 5 月の実行では、検証済みの Q 行列との一致は最も良いもので κ = 0.63 でした。ところが 2026 年 1 月に新しい版のモデルで同じことをすると、一致はむしろ下がりました。モデルが更新されると結果が変わる、という再現性の問題がはっきり出ています。

**データへの当てはまり**: Xue & Appleton (2026) は、TIMSS 2007・2011 と PISA 2012 の数学項目で、汎用のマルチモーダル AI チャットボット 3 つに Q 行列を作らせました。全項目を一度に渡すか、1 項目ずつ渡すかというプロンプトの組み立て方も比べています。TIMSS では AI の Q 行列は専門家のものより 1 の少ない（疎な）ものでしたが、適合度は同じかそれ以上でした。PISA では専門家の Q 行列と同程度でした。プロンプトの組み立て方にどれだけ左右されるかは、モデルによって違いました。

**同じ分数の引き算のデータで**: Zhang, Jin & Xue (2026) は、この章と同じ Tatsuoka の分数の引き算のデータ（536 人）のうち 11 項目で、4 つの LLM、最大 3 つの温度設定、各 100 回の繰り返しを調べました。専門家の Q 行列との重なりは、考えた過程を書かせる chain-of-thought（CoT）で 0.809、直接答えさせると 0.877 で、CoT のほうが低く、回ごとのばらつきも大きくなりました。また、専門家の Q 行列との重なりが同じくらいの Q 行列どうしでも、データへの適合は違いました。Lopes & Netto (2026) も、例を数個見せる few-shot は zero-shot より専門家の構造に近づけ、CoT の上積みはわずかで、DINA での予測の良さはどの Q 行列でもほぼ同じだったと報告しています。

**人と AI の分担**: Du, Shen & Ma (2026) は、英語（外国語としての英語）の読解テストで、3 つの生成 AI が作った Q 行列、専門家だけの Q 行列、AI の下書きを専門家が直した Q 行列を比べました。専門家どうしの一致は、話し合いの前は Fleiss の κ = .569 で、話し合いの後に .833 になりました。シミュレーション（N = 1000）と実データ（1083 人）に G-DINA・ACDM・RRUM を当てはめたところ、AI の下書きを専門家が直した Q 行列が最もよく、生成 AI だけの Q 行列の成績はまちまちでした。Aşiret & Ömür Sünbül (2026) も、ChatGPT-4o が作った Q 行列を診断テストで評価しています。

**関連する方向**: LLM に Q 行列を直接答えさせるのではなく、LLM を推定の材料に使う研究もあります。Chen et al. (2025) は、LLM が問題文から抽出した概念で Q 行列を補い、ニューラルネットワークを使った DCM に組み込みました。Liu, Xu & Gu (2026) は、LLM 自身の能力を DCM で診断する場面で、問題文のテキストの埋め込み（embedding）を Q 行列の事前分布に使い、Q 行列をデータと同時に推定しています（[第 13 章](./13-q-matrix-validation)の Q 行列の推定と同じ方向です）。

### まとめ

- LLM の Q 行列は専門家のものとある程度一致するが、モデル、プロンプト、版、実行日で結果が変わる。
- 専門家との一致とデータへの適合は別のもので、片方だけでは判断できない。
- 現時点で最も良い結果は、LLM の下書きを専門家とデータで直す使い方から出ている。

:::message alert
ここで紹介した研究の多くは 2026 年に出たばかりで、arXiv のプレプリント（査読前の原稿）も含まれます。数値はそれぞれの研究の条件でのものです。
:::

## 準備

```python
%pip install -q flexpydcm
```

```python
import jax
jax.config.update("jax_enable_x64", True)

import json

import numpy as np
import pandas as pd
import flexpydcm as fx

pd.set_option("display.precision", 3)
pd.set_option("display.width", 100)

frac = fx.datasets.load_fraction_subtraction()
yf, qf = frac.responses, frac.q_matrix
yf.shape
```

```text:出力
(536, 20)
```

## 問題文とアトリビュートの定義

LLM に渡すのは、問題文とアトリビュートの定義です。問題文は[第 2 章](./02-attributes-and-q-matrix)と同じもの、定義は de la Torre & Douglas (2004) の 8 アトリビュートです。定義の文が LLM の判断を大きく左右するので、ここでは元の英語の定義をそのまま使います。

```python
items = dict(zip(qf.index, [
    "5/3 - 3/4", "3/4 - 3/8", "5/6 - 1/9", "3 1/2 - 2 3/2", "4 3/5 - 3 4/10",
    "6/7 - 4/7", "3 - 2 1/5", "2/3 - 2/3", "3 7/8 - 2", "4 4/12 - 2 7/12",
    "4 1/3 - 2 4/3", "11/8 - 1/8", "3 3/8 - 2 5/6", "3 4/5 - 3 2/5", "2 - 1/3",
    "4 5/7 - 1 4/7", "7 3/5 - 2 4/5", "4 1/10 - 2 8/10", "4 - 1 4/3", "4 1/3 - 1 5/3",
]))

definitions = {
    "convert_whole": "convert a whole number to a fraction",
    "separate_whole": "separate a whole number from a fraction",
    "simplify_first": "simplify before subtracting",
    "common_denominator": "find a common denominator",
    "borrow_whole": "borrow from the whole number part",
    "column_borrow": "column borrow to subtract the second numerator from the first",
    "subtract_numerators": "subtract numerators",
    "reduce_answer": "reduce answers to simplest form",
}
```

## プロンプトを作る

Xue & Appleton (2026) が比べたように、全項目を一度に渡す方法と、1 項目ずつ渡す方法があります。ここでは 1 項目ずつ渡し、答えを JSON で返させます。理由（reason）も 1 文で書かせておくと、後で人が読んで判断するときに役立ちます。

```python
def build_prompt(item_id, problem):
    attr_lines = "\n".join(f"- {k}: {v}" for k, v in definitions.items())
    return f"""You are an expert in mathematics education and cognitive diagnostic assessment.
A student solves the fraction subtraction problem below.
Decide which of the following attributes (skills) are REQUIRED to answer it correctly.

Attributes:
{attr_lines}

Problem {item_id}: {problem}

Answer in JSON only, with no other text:
{{"item": "{item_id}", "attributes": [<attribute names>], "reason": "<one sentence>"}}"""


print(build_prompt("F7", items["F7"]))
```

```text:出力
You are an expert in mathematics education and cognitive diagnostic assessment.
A student solves the fraction subtraction problem below.
Decide which of the following attributes (skills) are REQUIRED to answer it correctly.

Attributes:
- convert_whole: convert a whole number to a fraction
- separate_whole: separate a whole number from a fraction
- simplify_first: simplify before subtracting
- common_denominator: find a common denominator
- borrow_whole: borrow from the whole number part
- column_borrow: column borrow to subtract the second numerator from the first
- subtract_numerators: subtract numerators
- reduce_answer: reduce answers to simplest form

Problem F7: 3 - 2 1/5

Answer in JSON only, with no other text:
{"item": "F7", "attributes": [<attribute names>], "reason": "<one sentence>"}
```

## LLM に問い合わせる

LLM に指示を与えることを「問い合わせる」と呼びます。この問い合わせの部分は、プロンプトの文字列を受け取って答えの文字列を返す関数 `ask_llm(prompt)` にまとめます。この形にしておけば、使う LLM を替えるときに、ほかのコードは変えずにこの関数だけを差し替えれば済みます。

全項目に 1 項目ずつ問い合わせる処理はどの LLM でも共通なので、関数 `ask_all` にまとめておきます。

```python
def ask_all(ask_llm, items, wait=5.0):
    """1 項目ずつ問い合わせ、答えの文字列のリストを返す。wait 秒ずつ間を空ける。"""
    import time

    answers = []
    for item_id, problem in items.items():
        answers.append(ask_llm(build_prompt(item_id, problem)))
        time.sleep(wait)
    return answers
```

### 無料で動かす: Gemini API の無料枠

多くの提供元とローカルで動かす LLM は、OpenAI 互換の API を用意しています。Google の Gemini API にも無料枠があり、OpenAI 互換の接続先から呼び出せます。手順は次のとおりです。

1. [Google AI Studio](https://aistudio.google.com/) で API キーを作る（無料枠のままなら支払いの設定は不要です）
2. Colab の左の鍵のアイコン（シークレット）に、名前 `GEMINI_API_KEY` でキーを登録し、このノートブックからのアクセスを許可する
3. 次のセルを実行する

```python:任意（Gemini API の無料の API キーが必要）
%pip install -q openai
from google.colab import userdata
from openai import OpenAI

client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=userdata.get("GEMINI_API_KEY"),
)
model = "gemini-3.5-flash-lite"


def ask_llm(prompt):
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return r.choices[0].message.content


raw_answers = ask_all(ask_llm, items)
```

キーをノートブックに直接書くと、共有したときに一緒に渡ってしまいます。シークレットに入れておけば、ノートブックには残りません。

無料枠には、1 分あたり・1 日あたりの回数の上限があります。上限はモデルとプロジェクトによって違い、変わることもあるので、AI Studio で確かめてください。20 項目を 1 回問い合わせる程度なら、`wait=5.0`（5 秒おき）で収まるはずです。上限を超えたというエラー（429）が出たら、`wait` を増やすか、時間をおいて実行し直してください。モデル名も入れ替わるので、動かないときは AI Studio で使えるモデルを確かめて `model` を書き換えてください。

また、無料枠に送った内容と答えは、Google のサービスの改善に使われることがあります。ここで送るのは公開されている問題文と定義だけですが、自分の試験の未公開の項目を送るときは、有料枠を使うなど扱いに気をつけてください。

### ほかの LLM に替える

ほかの LLM を使うときは、`ask_llm(prompt)` を作り直すだけです。

- **OpenAI 互換の API:** 上のセルの `base_url`、`api_key`、`model` を、使う提供元のものに替えます。OpenAI 自身の API なら `base_url=None` です。ローカルの Ollama なら `base_url="http://localhost:11434/v1"` で、キーは任意の文字列で構いません。
- **それ以外の API:** プロンプトを受け取り、答えの文字列を返す `ask_llm(prompt)` を自分で書きます。たとえば Colab の有料プランには、キーなしで Gemini を呼べる `google.colab.ai` があります。

```python:任意（例: Colab の有料プランの google.colab.ai を使う）
from google.colab import ai


def ask_llm(prompt):
    return ai.generate_text(prompt)
```

あとは Gemini API のときと同じく、`raw_answers = ask_all(ask_llm, items)` で問い合わせます。どの LLM でも、答えが `{"item": ..., "attributes": [...], "reason": ...}` の JSON になっていれば、この後のコードはそのまま動きます。

## 執筆時に得た出力を使う

ここからは、次のセルに埋め込んだ出力を使います。上で自分の LLM に問い合わせた人は、このセルを飛ばしてください。

:::message alert
以下の出力は、本書の執筆中に活用している LLM に、同じ定義と問題文から 1 項目ずつ判断させたものです。LLM は同じ作業の中で、公開されている専門家の Q 行列を知っていた可能性が高く、データがリークしている可能性があります。また、公開データの Q 行列は LLM の学習データに含まれている可能性もあります。この結果だけをもって、「LLM で Q 行列が作れる」根拠とすることはできない、と個人的には考えています。
:::

```python
raw_answers = [
    '{"item": "F1", "attributes": ["common_denominator", "subtract_numerators"], "reason": "分母が違うので通分してから分子を引く。"}',
    '{"item": "F2", "attributes": ["common_denominator", "subtract_numerators"], "reason": "8 にそろえてから分子を引く。"}',
    '{"item": "F3", "attributes": ["common_denominator", "subtract_numerators"], "reason": "18 にそろえてから分子を引く。"}',
    '{"item": "F4", "attributes": ["separate_whole", "simplify_first", "subtract_numerators"], "reason": "整数部分を分け、引く数の 3/2 を先に直してから分子を引く。"}',
    '{"item": "F5", "attributes": ["separate_whole", "common_denominator", "subtract_numerators", "reduce_answer"], "reason": "整数部分を分け、10 にそろえて引き、答えの 2/10 を約分する。"}',
    '{"item": "F6", "attributes": ["subtract_numerators"], "reason": "分母が同じなので分子を引くだけ。"}',
    '{"item": "F7", "attributes": ["separate_whole", "borrow_whole", "subtract_numerators"], "reason": "3 から 1 を借りて 2 5/5 にし、整数部分と分数部分を分けて引く。"}',
    '{"item": "F8", "attributes": ["subtract_numerators"], "reason": "分子を引くと 0 になる。"}',
    '{"item": "F9", "attributes": ["separate_whole"], "reason": "整数部分どうしを引けば分数部分はそのまま残る。"}',
    '{"item": "F10", "attributes": ["separate_whole", "borrow_whole", "subtract_numerators", "reduce_answer"], "reason": "4/12 から 7/12 は引けないので 1 を借り、引いた後 9/12 を約分する。"}',
    '{"item": "F11", "attributes": ["separate_whole", "simplify_first", "subtract_numerators"], "reason": "引く数の 4/3 は仮分数なので先に直してから引く。"}',
    '{"item": "F12", "attributes": ["subtract_numerators", "reduce_answer"], "reason": "分子を引いた 10/8 を約分する。"}',
    '{"item": "F13", "attributes": ["separate_whole", "common_denominator", "borrow_whole", "subtract_numerators"], "reason": "24 にそろえると 9/24 から 20/24 は引けないので 1 を借りる。"}',
    '{"item": "F14", "attributes": ["separate_whole", "subtract_numerators"], "reason": "整数部分を分けて分子を引く。"}',
    '{"item": "F15", "attributes": ["convert_whole", "subtract_numerators"], "reason": "2 を 6/3 に直してから分子を引く。"}',
    '{"item": "F16", "attributes": ["separate_whole", "subtract_numerators"], "reason": "整数部分を分けて分子を引く。"}',
    '{"item": "F17", "attributes": ["separate_whole", "borrow_whole", "subtract_numerators"], "reason": "3/5 から 4/5 は引けないので 1 を借りる。"}',
    '{"item": "F18", "attributes": ["separate_whole", "borrow_whole", "subtract_numerators"], "reason": "1/10 から 8/10 は引けないので 1 を借りる。"}',
    '{"item": "F19", "attributes": ["separate_whole", "simplify_first", "borrow_whole", "subtract_numerators"], "reason": "1 4/3 を 2 1/3 に直し、4 から 1 を借りて引く。"}',
    '{"item": "F20", "attributes": ["separate_whole", "simplify_first", "borrow_whole", "subtract_numerators"], "reason": "1 5/3 を 2 2/3 に直し、1/3 から 2/3 は引けないので借りる。"}',
]
```

LLM の答えは、JSON の前後に余計な文が付いたり、定義にない名前が混じったりします。読み取るときに点検します。

```python
def parse_answers(raw_answers, item_ids, attributes):
    q_llm = pd.DataFrame(0, index=item_ids, columns=attributes)
    reasons = {}
    for text in raw_answers:
        start, end = text.find("{"), text.rfind("}")
        ans = json.loads(text[start:end + 1])
        unknown = set(ans["attributes"]) - set(attributes)
        if unknown:
            raise ValueError(f"{ans['item']}: 定義にないアトリビュート {unknown}")
        q_llm.loc[ans["item"], ans["attributes"]] = 1
        reasons[ans["item"]] = ans["reason"]
    return q_llm, pd.Series(reasons)


q_llm, reasons = parse_answers(raw_answers, qf.index, qf.columns)
q_llm.sum()
```

```text:出力
convert_whole           1
separate_whole         13
simplify_first          4
common_denominator      5
borrow_whole            7
column_borrow           0
subtract_numerators    19
reduce_answer           3
dtype: int64
```

`column_borrow` は 1 つの項目にも選ばれていません。この LLM は、1 を借りる操作をすべて `borrow_whole` として扱いました。2 つの定義の違いが LLM には伝わらなかったということで、定義の書き方の問題でもあります。

## 専門家の Q 行列との比較

要素ごとの一致率は、0 が多いので高く出がちです。偶然の一致を除いた Cohen の κ も見ます。

```python
def q_agreement(a, b):
    x, z = a.to_numpy().ravel(), b.to_numpy().ravel()
    po = (x == z).mean()
    pe = x.mean() * z.mean() + (1 - x.mean()) * (1 - z.mean())
    return {"agreement": round(float(po), 3), "kappa": round(float((po - pe) / (1 - pe)), 3),
            "n_diff": int((x != z).sum())}


q_agreement(q_llm, qf)
```

```text:出力
{'agreement': 0.95, 'kappa': 0.888, 'n_diff': 8}
```

160 個の要素のうち 8 個が違います。どの項目が違うかを、LLM の理由と並べます。

```python
def row_attrs(qm, item):
    return ", ".join(qm.columns[qm.loc[item] == 1])


diff_items = qf.index[(q_llm != qf).any(axis=1)]
for i in diff_items:
    print(f"{i}: {items[i]}")
    print(f"  expert: {row_attrs(qf, i)}")
    print(f"  llm   : {row_attrs(q_llm, i)}")
    print(f"  reason: {reasons[i]}")
```

```text:出力
F1: 5/3 - 3/4
  expert: common_denominator, column_borrow, subtract_numerators
  llm   : common_denominator, subtract_numerators
  reason: 分母が違うので通分してから分子を引く。
F4: 3 1/2 - 2 3/2
  expert: separate_whole, simplify_first, borrow_whole, subtract_numerators
  llm   : separate_whole, simplify_first, subtract_numerators
  reason: 整数部分を分け、引く数の 3/2 を先に直してから分子を引く。
F7: 3 - 2 1/5
  expert: convert_whole, separate_whole, subtract_numerators
  llm   : separate_whole, borrow_whole, subtract_numerators
  reason: 3 から 1 を借りて 2 5/5 にし、整数部分と分数部分を分けて引く。
F11: 4 1/3 - 2 4/3
  expert: separate_whole, borrow_whole, subtract_numerators
  llm   : separate_whole, simplify_first, subtract_numerators
  reason: 引く数の 4/3 は仮分数なので先に直してから引く。
F18: 4 1/10 - 2 8/10
  expert: separate_whole, borrow_whole, column_borrow, subtract_numerators
  llm   : separate_whole, borrow_whole, subtract_numerators
  reason: 1/10 から 8/10 は引けないので 1 を借りる。
F19: 4 - 1 4/3
  expert: convert_whole, separate_whole, simplify_first, borrow_whole, subtract_numerators
  llm   : separate_whole, simplify_first, borrow_whole, subtract_numerators
  reason: 1 4/3 を 2 1/3 に直し、4 から 1 を借りて引く。
```

違いは 3 種類にまとまります。

- **繰り下げの扱い**（F1、F4、F18）: 専門家の Q 行列は `column_borrow` や `borrow_whole` を求めていますが、LLM は求めていないか、別のアトリビュートにしています
- **整数の扱い**（F7、F19）: 専門家は「整数を分数に直す」（`convert_whole`）とし、LLM は「整数から 1 を借りる」（`borrow_whole`）としました。`3 - 2 1/5` は、3 を 15/5 に直しても、2 5/5 に借りても解けます。問題文だけからはどちらの解き方が求められるのか決まりません
- **仮分数**（F11）: LLM は引く数の `4/3` を先に直す（`simplify_first`）とし、専門家は借りる操作（`borrow_whole`）としています。`2 4/3` を `3 1/3` に直せば `4 1/3 - 3 1/3` となり、借りる必要はなくなります

## 識別性の確認

[第 2 章](./02-attributes-and-q-matrix)で見たように、Q 行列は識別性の条件を満たしているかを確かめます。LLM の Q 行列には 1 項目も測っていないアトリビュートがあるので、条件は満たせません。

```python
for name, qm in {"expert": qf, "llm": q_llm}.items():
    print(name, fx.check_identifiability(qm, model="general").conditions)
```

```text:出力
expert {'completeness': False, 'distinctness': False, 'repetition': False, 'generic_completeness': True, 'double_generic_completeness': False}
llm {'completeness': False, 'distinctness': False, 'repetition': False, 'generic_completeness': False, 'double_generic_completeness': False}
```

専門家の Q 行列も、厳密な条件（completeness）は満たしていません（1 つのアトリビュートだけを求める項目が少ないからです）。ただし、より弱い generic completeness は満たしています。LLM の Q 行列はこれも満たしません。LLM の Q 行列では `column_borrow` の習得確率はデータから何も分かりません。flexpydcm は、このような Q 行列では推定に進まず、エラーで止まります。

```python
from flexpydcm.errors import SpecificationError

try:
    fx.fit(fx.Model.uniform(fx.DINA(), q_matrix=q_llm), yf)
except SpecificationError as e:
    print(type(e).__name__, ":", e)
```

```text:出力
SpecificationError : Every attribute must be required by at least one item; no item requires column_borrow, so it is not identified. Drop it from the q_matrix.
```

このあとデータで比べるときは、LLM の Q 行列から `column_borrow` の列を除き、7 アトリビュートの Q 行列として当てはめます。

```python
q_llm7 = q_llm.loc[:, q_llm.sum() > 0]
q_llm7.shape
```

```text:出力
(20, 7)
```

## 実データでの確認

それぞれの Q 行列で DINA と G-DINA を当てはめ、BIC と M2 統計量を比べます。

```python
rows = {}
for qname, qm in {"expert": qf, "llm": q_llm7}.items():
    for mname, kernel in {"DINA": fx.DINA(), "GDINA": fx.GDINA()}.items():
        r = fx.fit(fx.Model.uniform(kernel, q_matrix=qm), yf, method=fx.EM(max_iter=5000), se=None)
        m = r.m2(yf)
        rows[(qname, mname)] = {
            "loglik": r.loglik, "n_params": r.n_params, "BIC": r.bic,
            "M2 p": m.p.iloc[0], "RMSEA2": m.rmsea.iloc[0], "SRMSR": m.srmsr.iloc[0],
        }
pd.DataFrame(rows).T
```

```text:出力
                loglik  n_params        BIC       M2 p  RMSEA2  SRMSR
expert DINA  -4402.300     295.0  10658.419  3.525e-16   0.049  0.082
       GDINA -4154.965     445.0  11106.370  1.074e-09   0.067  0.054
llm    DINA  -4485.039     167.0  10019.528  2.793e-30   0.061  0.089
       GDINA -4208.775     281.0  10183.392  1.724e-07   0.053  0.060
```

パラメタ数の多くはクラスの割合です。専門家の Q 行列は 8 アトリビュートなので 256 クラス（割合のパラメタは 255 個）、`column_borrow` を除いた LLM の Q 行列は 7 アトリビュートなので 128 クラス（127 個）です（次の[第 15 章](./15-structural-models)で、これを減らす構造モデルを扱います）。対数尤度は、DINA でも G-DINA でも専門家の Q 行列のほうが高くなっています。一方、BIC はどちらのモデルでも LLM の Q 行列のほうが小さくなります。ただしこの差の大部分は、アトリビュートが 1 つ少なく、クラスの割合のパラメタが 128 個少ないことから来ています。BIC は「`column_borrow` を測らない」というより単純な説明を選んでいるのであって、LLM の q ベクトルのほうが正しいことを示しているわけではありません。どの組み合わせでも M2 の p 値は小さく、完全に当てはまっているものはありません。

## Q 行列の差

全体の比較では、どの行の違いが影響しているのかが分かりません。そこで、専門家の Q 行列を土台にして、食い違う行を 1 つだけ LLM の行に入れ替えて当てはめ直します。DINA では各項目のパラメタ数が q ベクトルによらず 2 つなので、BIC の差は対数尤度の差の −2 倍になり、比べやすくなります。

```python
def fit_dina(qm):
    return fx.fit(fx.Model.uniform(fx.DINA(), q_matrix=qm), yf, method=fx.EM(max_iter=5000), se=None)


base = fit_dina(qf)
swap = {}
for item in diff_items:
    qm = qf.copy()
    qm.loc[item] = q_llm.loc[item]
    r = fit_dina(qm)
    swap[item] = {"dloglik": r.loglik - base.loglik, "dBIC": r.bic - base.bic}
pd.DataFrame(swap).T
```

```text:出力
     dloglik     dBIC
F1     0.087   -0.173
F4     2.855   -5.709
F7   -68.777  137.554
F11   10.435  -20.870
F18    2.865   -5.729
F19  -30.244   60.489
```

dBIC が負なら LLM の行のほうが、正なら専門家の行のほうがデータに合っています。F7 と F19 では専門家の行がはっきり良く、整数を分数に直す解き方のほうが、この受検者たちの正誤をよく説明します。F11 では LLM の行がはっきり良く、上で見た「借りる必要はない」という読みと合っています。F4 と F18 では LLM の行が少し良く、F1 はほとんど差がありません。

ただし、この比較は 1 行ずつで、他の行は専門家のものに固定しています。また同じデータで選んでいるので、選んだ結果はこのデータに合わせすぎている可能性があります。dBIC は「どこを専門家が見直すべきか」の手がかりで、行を入れ替える根拠そのものではありません。

## Q 行列検証

[第 13 章](./13-q-matrix-validation)の Q 行列の検証（PVAF）を、LLM の Q 行列から始めるとどうなるでしょうか。

```python
res_llm = fx.fit(fx.Model.uniform(fx.GDINA(), q_matrix=q_llm7), yf, method=fx.EM(max_iter=5000), se=None)
val = res_llm.validate_q_matrix(yf, method="pvaf")
q_val = val.q_matrix.reindex(columns=qf.columns, fill_value=0)
print("suggested changes:", len(val.changed))
print("entries different from expert:", q_agreement(q_val, qf)["n_diff"])
```

```text:出力
suggested changes: 24
entries different from expert: 32
```

PVAF は 24 か所の変更を提案し、その結果は専門家の Q 行列から 32 か所も離れてしまいます。LLM の下書きのほうが専門家に近いのです。8 アトリビュート（256 クラス）を 536 人で推定するのは、データ駆動の方法にとって厳しい条件です。[第 13 章](./13-q-matrix-validation)の PISA の例（5 アトリビュート、1095 人）とは違い、ここでは提案をそのまま受け入れるべきではありません。

## LLM の Q 行列を使う手順

ここまでの結果と、Du, Shen & Ma (2026) が「LLM の下書きを専門家が直す」方法で最も良い結果を得たことから、次の手順が考えられます。

1. **定義を整える**: アトリビュートの定義は、LLM にとっても専門家にとっても区別できる書き方にする（`borrow_whole` と `column_borrow` のような重なりをなくす）
2. **下書きを作る**: 1 項目ずつ問い合わせ、理由も書かせる。モデル名、版、日付、温度、プロンプトを記録する
3. **ばらつきを見る**: 同じプロンプトで何回か問い合わせ、答えが割れる要素を印にする（Zhang, Jin & Xue, 2026）
4. **形を点検する**: 1 項目も測っていないアトリビュートがないか、識別性の条件を満たすかを確かめる
5. **専門家が読む**: 専門家の判断と食い違う要素、答えが割れた要素を優先して読み、理由と照らし合わせる
6. **データで点検する**: 全体の適合度と、食い違う行ごとの比較で、見直す場所を絞る。データの結果だけで行を書き換えない

公開データで試すときは、その Q 行列が LLM の学習データに含まれている可能性を忘れないでください。新しく作ったテストでなければ、専門家との一致の高さは割り引いて読む必要があります。

## まとめ

- LLM で Q 行列を作る研究では、専門家との一致は中程度から高いものの、モデル・プロンプト・版で結果が変わる。
- 分数の引き算の例では、LLM の下書きは専門家の Q 行列と 160 要素中 8 要素で違い、`column_borrow` を 1 度も使わなかった。
- Q 行列全体で比べると、対数尤度は専門家の Q 行列が高く、BIC は LLM の Q 行列が小さい。BIC の差はアトリビュートが 1 つ少ないことによるところが大きい。
- 食い違う行ごとの比較では、専門家の行が良い項目と LLM の行が良い項目があった。
- LLM の下書き → 形の点検 → 専門家の判断 → データによる点検、という順で使うのがよい。

次の[第 15 章](./15-structural-models)では、アトリビュートどうしの関係を表す構造モデルを扱います。

## 参考文献

- Aşiret, S., & Ömür Sünbül, S. (2026). Evaluating ChatGPT-4o's performance in construction of Q-matrix for a cognitive diagnostic assessment. *Humanities and Social Sciences Communications*. https://doi.org/10.1057/s41599-026-09817-x
- Chen, X., Zhang, J., Zhou, T., & Zhang, F. (2025). LLM-CDM: A large language model enhanced cognitive diagnosis for intelligent education. *IEEE Access*. https://doi.org/10.1109/ACCESS.2025.3549309
- de la Torre, J., & Douglas, J. A. (2004). Higher-order latent trait models for cognitive diagnosis. *Psychometrika*, 69(3), 333–353. https://doi.org/10.1007/BF02295640
- Du, W., Shen, J., & Ma, X. (2026). Applying GenAI to optimize Q-matrix construction for cognitive diagnostic assessment in EFL reading. *Journal of Intelligence*, 14(5), 79. https://doi.org/10.3390/jintelligence14050079
- Fan, K., Bialo, J. A., & Li, H. (2026). The use of AI tools to develop and validate Q-matrices. arXiv:2602.08796. https://doi.org/10.48550/arXiv.2602.08796
- Li, H., & Suen, H. K. (2013). Constructing and validating a Q-matrix for cognitive diagnostic analyses of a reading test. *Educational Assessment*. https://doi.org/10.1080/10627197.2013.761522
- Liu, J., Xu, Z., & Gu, Y. (2026). Scalable text-embedding-informed cognitive diagnosis of large language models. arXiv:2603.14676. https://doi.org/10.48550/arXiv.2603.14676
- Lopes, A. M., & Netto, J. F. (2026). Large language models for learning technologies: Structural and functional evaluation of automated Q-matrix generation for educational assessment. *IEEE Access*. https://doi.org/10.1109/ACCESS.2026.3683811
- Tatsuoka, K. K. (1984). *Analysis of errors in fraction addition and subtraction problems* (Final report for NIE-G-81-0002). University of Illinois.
- Xue, K., & Appleton, J. J. (2026). Evaluating general-purpose multimodal AI for Q-matrix generation from math items: A cognitive diagnostic modeling exploration. *Journal of Educational Measurement*. https://doi.org/10.1111/jedm.70028
- Zhang, J., Jin, Z., & Xue, M. (2026). Reasoning-trace analysis using large language models for interpretable Q-matrix construction. arXiv:2611.26422. https://doi.org/10.48550/arXiv.2611.26422
