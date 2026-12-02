# 医用データ科学II 第1・2回：識別問題とロジスティック回帰

## 到達目標

1. 回帰と識別の違いを説明し、特徴量・クラス・決定境界を説明できる。
2. ロジスティック回帰の出力と二値分類の関係を説明できる。
3. Pythonでデータを可視化し、識別モデルを学習・評価できる。
4. 混同行列と正解率を求め、学習データでの結果と未知データに対する性能を区別できる。

第1回は練習4まで、第2回は「4. Pythonによる学習と評価」以降を扱う。

# 第1回

## 授業用Python環境の準備と確認

第1回の最初に、第5・6回で使用するCNNを含め、後期の演習用環境を準備する。Windowsでは **Anaconda Prompt**、Macではターミナルを開く。AnacondaまたはMiniforgeが利用できることを前提とする。

### 1. 授業用環境を作る（初回のみ）

次のコマンドを入力し、途中で確認されたら `y` を入力する。インストールにはネット接続と時間が必要である。環境名 `medical-ds` は、後で使うため覚えておこう。

```bash
conda create -n medical-ds python=3.11 "numpy<2" matplotlib scikit-learn pytorch -c conda-forge
```

### 2. 環境を有効にする

```bash
conda activate medical-ds
```

通常、行の先頭に `(medical-ds)` と表示される。**次回以降も、演習前にこのコマンドを実行する。** VS Codeを使う場合は、Pythonインタープリターも `medical-ds` のものに切り替える。

### 3. 動作を確認する

次のコマンドを実行し、NumPyとPyTorchのバージョン、および `変換: tensor([1.])` のような結果が表示されることを確認する。

```bash
python -c "import numpy, matplotlib, sklearn, torch; print('NumPy:', numpy.__version__); print('PyTorch:', torch.__version__); print('変換:', torch.from_numpy(numpy.array([1.0])))"
```

このほか、第1・2回の演習には `pandas` も必要である。上記の環境を有効にしたまま、次のコマンドで追加する。

```bash
conda install pandas -c conda-forge
```

配布された `check_medical_ds.py` を保存したフォルダに移動して、次のように実行すると、使用中のPythonと必要なライブラリ、NumPyからPyTorchへの変換をまとめて確認できる。

```bash
python check_medical_ds.py
```

最後に「必要なライブラリとNumPy・PyTorchの連携を確認できました」と表示されれば確認完了である。エラーが出た場合は、画面の表示を教員またはTAに知らせる。ターミナルを新しく開いた場合は、再び `conda activate medical-ds` を実行する。

## 1. 回帰から識別へ

前期に学んだ回帰では、観測されたデータから、体重や測定値などの**量的な値**を予測した。これに対し識別（分類）では、与えられた特徴から、あらかじめ定めた**クラス**を予測する。例えば検査値から「所見あり」「所見なし」を予測する問題である。

患者ごとの検査値など、予測に使う値を**特徴量**、予測したい分類を**クラス**と呼ぶ。クラスを0と1で表しても、その数字はラベルであり、1が0より量的に1大きいという意味ではない。

![回帰と識別](images/5_1.png){width=11cm}

*図1. 回帰と識別の考え方。識別では特徴量の空間にクラスを分ける境界を考える。*

識別モデルは特徴量からクラスを予測する。特徴量が2つなら、それぞれを横軸と縦軸に取った図で、予測クラスが変わる場所を線として描ける。この線を**決定境界**という。実際のデータには重なりや誤りがあるため、すべてを完全に分けられるとは限らない。

**練習1** 次のうち回帰問題と識別問題をそれぞれ選び、予測する値を答えよ。

1. 検査値から血圧を予測する。
2. 検査値から所見の有無を予測する。

## 2. ロジスティック回帰

二値分類で、特徴量 $\boldsymbol{x}=(x_1,x_2,\ldots,x_D)$ を持つデータがクラス1に属する確率を $p$ とする。ロジスティック回帰では、まず特徴量の線形結合 $z$ を計算し、これをシグモイド関数に入力する。

$$
z=w_0+w_1x_1+\cdots+w_Dx_D, \qquad
p=\sigma(z)=\frac{1}{1+\exp(-z)}.
$$

$w_0$ は切片、$w_1,\ldots,w_D$ は特徴量の重みである。$p$ は0と1の間の値を取り、$z=0$ で $p=0.5$ となる。例えば、$p\geq0.5$ ならクラス1、それ以外ならクラス0と予測する。この $0.5$ を**しきい値**と呼ぶ。しきい値は目的に応じて変更できる。

2つの特徴量の場合、しきい値0.5での決定境界は $w_0+w_1x_1+w_2x_2=0$ という直線である。出力が確率を表すため名前に「回帰」が含まれるが、しきい値を用いて分類にも使える。

**練習2** $z=x_1+x_2$ のとき、しきい値0.5の決定境界を式で表せ。また $(x_1,x_2)=(2,-1)$ はどちらのクラスと予測されるか。

### パラメータはどのように決めるか

前期の回帰では、観測値と予測値の差に基づく二乗和誤差を小さくするように重みを決めた。識別でも同様に、データに合うように損失関数を小さくする。ただし、二値分類では次の**交差エントロピー誤差**を用いる。

$$
L(\boldsymbol{w})=-\sum_{n=1}^{N}\left[t_n\log p_n+(1-t_n)\log(1-p_n)\right].
$$

ここで $t_n$ は正解クラス（0または1）、$p_n$ はクラス1と予測する確率である。正解が1なら $-\log p_n$、正解が0なら $-\log(1-p_n)$ が損失となる。正解に低い確率を与えるほど損失は大きい。独立な二値データをベルヌーイ分布で表したとき、尤度を最大にすることはこの損失を最小にすることと対応する。

重みが大きくなりすぎるのを抑えるため、損失にペナルティを加えることがある。これが前期にも学んだ**正則化**である。scikit-learnの `LogisticRegression` では、通常のL2正則化において `C` を小さくすると正則化が強くなる。適切な値はデータに依存する。詳しい選び方は後の授業で扱う。

**練習3** 正解が1のデータに対し、モデルAは0.9、モデルBは0.1の確率を出力した。どちらの交差エントロピー誤差が小さいか、理由を述べよ。

## 3. データを見てみよう

`producted_data.csv` は授業用に作られた人工データで、200行のデータにクラス `class`（1または2）と2つの特徴量 `x1`, `x2` が入っている。実際の患者データではない。例えば特徴量を検査値、クラスを所見の有無に見立てて考えることができる。

以下のプログラムは、資料とCSVを同じフォルダに置き、そのフォルダで実行する。Pythonに `numpy`、`pandas`、`matplotlib`、`scikit-learn` が必要である。

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("producted_data.csv")
print(df.head())
print(df["class"].value_counts())
for label in [1, 2]:
    group = df[df["class"] == label]
    plt.scatter(group["x1"], group["x2"], label=f"class {label}", alpha=0.7)
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.show()
```

**練習4** 散布図を描き、2つのクラスを直線で完全に分けられそうか考えよ。次に `x1` と `x2` それぞれについて、クラス1とクラス2のヒストグラムを同じグラフに重ねて描き、分布を比べよ。クラス1を赤、クラス2を青とし、重なりが見えるように半透明にする。

ヒント：次は `x1` についてクラス1のヒストグラムを描く例である。`alpha` は透明度を指定する。クラス2も追加し、`x2` についても別のグラフを作成しよう。比較しやすいよう、同じグラフに重ねる2つのヒストグラムには共通の区切り（`bins`）を使う。

```python
import numpy as np

bins = np.linspace(df["x1"].min(), df["x1"].max(), 16)
plt.hist(df.loc[df["class"] == 1, "x1"], bins=bins,
         color="red", alpha=0.5, label="class 1")
# ここにクラス2のヒストグラムを追加する
plt.xlabel("x1")
plt.ylabel("count")
plt.legend()
plt.show()
```

# 第2回

## 4. Pythonによる学習と評価

モデルの性能を調べるには、学習に使わなかったデータで予測を評価する必要がある。ここではデータを**学習データ**と**テストデータ**に分ける。`stratify` は各クラスの割合が分割後も概ね保たれるようにする指定である。`random_state` を固定すると同じ分割を再現できる。

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

X = df[["x1", "x2"]]
y = df["class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
model = LogisticRegression(C=1.0, max_iter=1000)
model.fit(X_train, y_train)
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)
print("classes:", model.classes_)
print("係数:", model.coef_, "切片:", model.intercept_)
print("学習データの正解率:", accuracy_score(y_train, train_pred))
print("テストデータの正解率:", accuracy_score(y_test, test_pred))
print("混同行列（行：正解、列：予測）:\n", confusion_matrix(y_test, test_pred, labels=[1, 2]))
```

このデータのラベルは1と2である。上のモデルでは `model.classes_` の順に確率が並び、`model.predict_proba(X_test)[:, 1]` はクラス2に属する確率を表す。節2の式でクラス1と呼んだ側を、ここではデータのクラス2に対応させている。

混同行列は正解と予測の組合せごとの件数を表す。上のコードでは、行が正解、列が予測で、順序はクラス1、クラス2である。クラス2を陽性とみなすと、左上が真陰性、右上が偽陽性、左下が偽陰性、右下が真陽性となる。

$$
\text{正解率} = \frac{\text{正しく予測した数}}{\text{全データ数}}
=\frac{\text{真陽性数}+\text{真陰性数}}{\text{全データ数}}.
$$

正解率だけでは誤りの種類や少数クラスの見落としが分からない。例えば陽性が少ないデータでは、すべて陰性と予測しても高い正解率になる場合がある。感度・特異度などの評価は後の授業でも扱う。

**練習5** 学習データとテストデータの件数、混同行列、正解率を確認せよ。テストデータの混同行列を用いて正解率を手計算し、プログラムの結果と比べよ。

**練習6** 学習データの正解率だけから未知データに対する性能を判断できない理由を述べよ。

## 5. 小テスト

以下の問いに取り組み、Manabaの小テスト欄に回答を記入する。

追加ファイル `producted_data_add.csv` の `x3` を用い、特徴量が `x1, x2` の場合と `x1, x2, x3` の場合を比較する。2つのCSVは同じ行順に対応している。

1. それぞれの特徴量の組合せで、同じ分割（`random_state=42`、`stratify=y`）を使い、`C=0.1, 1, 10` のモデルを学習する。
2. 各条件で学習データとテストデータの正解率を表にまとめ、混同行列も確認する。
3. `x3` や `C` の変更による結果の違いを考察する。学習データの結果とテストデータの結果を区別して述べる。

```python
extra = pd.read_csv("producted_data_add.csv")
df = pd.concat([df, extra[["x3"]]], axis=1)
```

ここでは比較の練習として同じテストデータを使う。**テスト結果を見て最良の条件を選び、その同じ結果を最終性能として報告すると楽観的になりうる。** モデルや `C` の選択には別の検証データや交差検証を用い、最後に独立したテストデータで評価する方法を後の授業で学ぶ。
