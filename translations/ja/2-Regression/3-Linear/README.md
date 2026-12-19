# Scikit-learnを使って回帰モデルを構築する：4つの回帰手法

## 初心者向けノート

回帰は、次の値を予測したいときに使います： <strong>数値</strong> (たとえば、住宅価格、気温、売上など).
入力特徴量と出力の関係を最もよく表す直線を見つけることで機能します。

このレッスンでは、より高度な回帰手法を学ぶ前に、まず概念の理解に重点を置きます。
![線形回帰と多項式回帰のインフォグラフィック](../../../../translated_images/ja/linear-polynomial.5523c7cb6576ccab.webp)
> インフォグラフィック作成： [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [事前確認クイズ](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [このレッスンはRでも利用できます!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### はじめに 

これまで、レッスン全体で使用するカボチャの価格データセットから集めたサンプルデータを使って、回帰とは何かを見てきました。また、Matplotlibを使って可視化もしました。

これから、機械学習における回帰をさらに深く学んでいきます。可視化によってデータを理解できますが、機械学習の真の力は _モデルの学習_. にあります。モデルは過去のデータで学習して、データの依存関係を自動的に捉えます。また、モデルがまだ見たことのない新しいデータの結果を予測できます。

このレッスンでは、次の2種類の回帰について学びます。 _基本的な線形回帰_ と _多項式回帰_, さらに、これらの手法を支える数学についても学びます。これらのモデルを使えば、さまざまな入力データに応じてカボチャの価格を予測できます。 

[![初心者向け機械学習 - 線形回帰を理解する](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 線形回帰の概要を紹介する短い動画を見るには、上の画像をクリックしてください。

> このカリキュラムでは、数学の知識がほとんどないことを前提とし、他分野から来た学生にもわかりやすい内容を目指しています。理解を助けるノート、🧮の補足、図などの学習ツールにも注目してください。

### 前提条件

ここまでで、検討しているカボチャデータの構造は把握できたはずです。このレッスンの _notebook.ipynb_ ファイルには、事前に読み込みとクリーニングを済ませたデータが用意されています。このファイルでは、カボチャの価格がブッシェル当たりの値として新しいデータフレームに表示されています。Visual Studio Codeのカーネルでこれらのノートブックを実行できることを確認してください。

### 準備

念のためお伝えすると、このデータを読み込むのは、データに問いかけるためです。 

- カボチャを買うのに最適な時期はいつでしょうか？ 
- ミニチュアカボチャ1箱はいくらくらいでしょうか？
- 半ブッシェルのかごで買うべきでしょうか、それとも1 1/9ブッシェル箱で買うべきでしょうか？
このデータをさらに詳しく見ていきましょう。

前のレッスンでは、Pandasのデータフレームを作成し、元のデータセットの一部を格納して、価格をブッシェル当たりに標準化しました。しかしその方法では、秋の数か月分に限られた約400件のデータポイントしか集められませんでした。 

このレッスンに付属するノートブックに事前に読み込まれているデータを見てみましょう。データはあらかじめ読み込まれており、月ごとのデータを示す初期の散布図も作成されています。さらにクリーニングすれば、データの性質をもう少し詳しく把握できるかもしれません。

## 線形回帰直線

レッスン1で学んだように、線形回帰の目的は、次のことができる直線を描くことです。

- <strong>変数間の関係を示す</strong>. 変数間の関係を示す
- <strong>予測を行う</strong>. 新しいデータポイントがその直線との関係でどこに位置するかを正確に予測する。 
 
一般に <strong>最小二乗回帰</strong> では、このような直線を引きます。「最小二乗」とは、モデルの誤差の合計を最小化する処理を指します。各データポイントについて、実際の点と回帰直線との垂直距離を測ります。 (残差と呼ばれます) 。  

主に2つの理由から、これらの距離を二乗します。  

1. **方向ではなく大きさを重視:** -5の誤差も+5の誤差も同じように扱いたいからです。二乗すると、すべての値が正になります。  

2. **外れ値に大きなペナルティを与える:** 二乗すると大きな誤差により大きな重みが与えられ、離れた点に近づくよう直線が引かれます。  

次に、これらの二乗値をすべて足し合わせます。最終的な合計が最小になる特定の直線を見つけることが目標です。 (可能な限り小さい値)これが「最小二乗」と呼ばれる理由です。  

> **🧮 数学を見てみましょう** 
> 
> この直線は _最適な近似直線_ と呼ばれ、次のように [式で表せます：](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` は「説明変数」です。 `Y` は「従属変数」です。直線の傾きは `b` で、 `a` はy切片です。これは、 `Y` のときの値を指します。 `X = 0`. 
>
>![傾きを計算する](../../../../translated_images/ja/slope.f3c9d5910ddbfcf9.webp)
>
> まず、傾きを計算します `b`。インフォグラフィック作成： [Jen Looper](https://twitter.com/jenlooper)
>
> つまり、カボチャデータの元の問いである「月ごとのブッシェル当たりのカボチャの価格を予測する」に当てはめると、 `X` は価格を指し、 `Y` は販売月を指します。 
>
>![式を完成させる](../../../../translated_images/ja/calculation.a209813050a1ddb1.webp)
>
> Yの値を計算します。もし価格が $4なら、4月ということです! インフォグラフィック作成： [Jen Looper](https://twitter.com/jenlooper)
>
> 直線を計算する数学では、傾きと、切片、つまり `Y` がどこに位置するかに応じて、直線の傾きが示されます。 `X = 0`.
>
> これらの値の計算方法は、次のサイトで確認できます。 [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) のウェブサイトです。また、 [こちらの最小二乗計算ツール](https://www.mathsisfun.com/data/least-squares-calculator.html) も使って、数値が直線にどのような影響を与えるか見てみましょう。

## 相関

もうひとつ理解しておきたい用語は、 <strong>相関係数</strong> です。指定したX変数とY変数の間の相関係数は、散布図を使うとすぐに視覚化できます。データポイントがきれいな直線状に並ぶプロットは相関が高く、XとYの間にデータポイントがばらばらに散らばるプロットは相関が低くなります。

優れた線形回帰モデルは、 (0よりも1に近い) 相関係数を持つものです。回帰直線を使う最小二乗回帰法では、相関係数を計算します。

✅ このレッスンに付属するノートブックを実行し、「月」と「価格」の散布図を見てください。カボチャの販売における「月」と「価格」の関連性は、散布図を見た印象では高いでしょうか、低いでしょうか？「月」ではなく、より細かい単位を使うと結果は変わるでしょうか？ `Month`（例： <em>年の通算日</em> (つまり、年初からの日数）)?

以下のコードでは、データをクリーニングし、次のようなデータフレームを取得したと仮定します。 `new_pumpkins`という名前のデータフレームです。

ID | 月 | 年の通算日 | 品種 | 都市 | 包装単位 | 最低価格 | 最高価格 | 価格
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | パイ用タイプ | ボルチモア | 1 1/9ブッシェル入りカートン | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | パイ用タイプ | ボルチモア | 1 1/9ブッシェル入りカートン | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | パイ用タイプ | ボルチモア | 1 1/9ブッシェル入りカートン | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | パイ用タイプ | ボルチモア | 1 1/9ブッシェル入りカートン | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | パイ用タイプ | ボルチモア | 1 1/9ブッシェル入りカートン | 15.0 | 15.0 | 13.636364

> データをクリーニングするコードは、 [`notebook.ipynb`](notebook.ipynb)で確認できます。前のレッスンと同じ手順でクリーニングし、次の式を使って `DayOfYear` 列を計算しました。 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

線形回帰の背後にある数学を理解できたところで、回帰モデルを作成し、最もお得な価格でカボチャを買えるパッケージを予測できるか試してみましょう。休日のカボチャ畑用にカボチャを買う人は、購入を最適化するためにこの情報を活用したいと思うかもしれません。

## 相関を調べる

[![初心者向け機械学習 - 相関を調べる：線形回帰の鍵](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 相関の概要を紹介する短い動画を見るには、上の画像をクリックしてください。

前のレッスンで、月ごとの平均価格はおそらく次のようになることを見たでしょう。

<img alt="Average price by month" src="../../../../translated_images/ja/barchart.a833ea9194346d76.webp" width="50%"/>

これは何らかの相関があることを示唆しているため、線形回帰モデルを学習させて、次の関係を予測できるか試せます： `Month` と `Price`の関係、または `DayOfYear` と `Price`の関係です。後者の関係を示す散布図は次のとおりです。

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ja/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

次の `corr` 関数を使って、相関があるか確かめましょう。

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

相関はかなり小さいようです。 `Month` では-0.15、 `DayOfYear`では-0.17ですが、ほかに重要な関係があるかもしれません。カボチャの品種によって価格のクラスターが異なるようです。この仮説を確かめるため、それぞれのカボチャのカテゴリを異なる色でプロットしましょう。 `ax` パラメーターを `scatter` プロット関数に渡すと、すべての点を同じグラフ上にプロットできます。

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ja/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

調査の結果、販売日そのものよりも品種のほうが全体の価格に大きく影響するようです。これは棒グラフで確認できます。

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/ja/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

ここでは「パイ用タイプ」のカボチャ1品種だけに注目し、日付が価格にどのような影響を与えるか見てみましょう。

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ja/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

ここで、次の間の相関を計算すると、 `Price` と `DayOfYear` を使って `corr` 関数で計算した場合、次のような値が得られます。 `-0.27` これは、予測モデルを学習させる意味があることを示しています。

> 線形回帰モデルを学習させる前に、データがきれいであることを確認することが重要です。線形回帰は欠損値があるとうまく機能しないため、空のセルをすべて取り除くのがよいでしょう。

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

別の方法として、空の値を対応する列の平均値で埋めることもできます。

## 単回帰

[![初心者向け機械学習 - Scikit-learnを使った線形回帰と多項式回帰](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 線形回帰と多項式回帰の概要を紹介する短い動画を見るには、上の画像をクリックしてください。

線形回帰モデルの学習には、 **Scikit-learn** ライブラリを使います。

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

まず、入力値である (特徴量) と、期待される出力である (ラベル) を別々のnumpy配列に分けます。

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> 入力データに `reshape` を適用する必要がありました。これにより、線形回帰パッケージが入力を正しく理解できます。線形回帰では、配列の各行が入力特徴量のベクトルに対応する2D配列が入力として必要です。今回は入力が1つだけなので、形状がN&times;1の配列が必要です。ここでNはデータセットのサイズです。

次に、学習後にモデルを検証できるよう、データを学習用データセットとテスト用データセットに分割する必要があります。

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

最後に、線形回帰モデルそのものの学習は、わずか2行のコードでできます。 `LinearRegression` オブジェクトを定義し、 `fit` メソッドを使ってデータに適合させます。

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

この `LinearRegression` オブジェクトは `fit`すると回帰のすべての係数が含まれており、次を使ってアクセスできます `.coef_` プロパティです。この場合、係数は1つだけで、およそ `-0.017`です。つまり、価格は時間とともに少し下がるようですが、その幅は大きくなく、1日あたり約2セントです。また、回帰直線とY軸との交点にもアクセスできます。次を使います `lin_reg.intercept_` で、およそ `21` になります。これは年初の価格を示しています。

モデルの精度を確認するには、テストデータセットの価格を予測し、その予測値が期待値にどれだけ近いかを測定します。これは二乗平均平方根誤差 (RMSE) 指標を使って行えます。これは、期待値と予測値の差の二乗の平均の平方根です。

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

誤差はおよそ2ポイント、つまり ~17%のようです。あまり良くありません。モデルの品質を示すもう1つの指標は <strong>決定係数</strong>, で、次のように求められます。

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
値が0の場合、モデルは入力データを考慮せず、 <em>最も性能の低い線形予測器</em>, として動作します。これは単に結果の平均値を予測するものです。値が1の場合、期待されるすべての出力を完全に予測できます。この場合、係数はおよそ0.06とかなり低い値です。

この場合に回帰がどのように機能するかをよりよく確認するため、テストデータと回帰直線を一緒にプロットすることもできます。

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/ja/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## 多項式回帰

線形回帰には、多項式回帰という別の種類があります。変数間に線形関係がある場合もあります。たとえば、カボチャの体積が大きいほど価格が高くなる関係です。しかし、平面や直線では表せない関係もあります。 

✅ こちらに [さらにいくつかの例](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) 多項式回帰を適用できるデータの

日付と価格の関係をもう一度見てみましょう。この散布図は、必ずしも直線で分析すべきだと思いますか？価格が変動することはないでしょうか？この場合は、多項式回帰を試すことができます。

✅ 多項式は、1つ以上の変数と係数から成る数学的な式です

多項式回帰では、非線形データによりよく適合する曲線を作成します。この場合、入力データに二乗した `DayOfYear` 変数を含めると、放物線でデータに適合させることができます。この曲線は、年内のある時点で最小値になります。

Scikit-learnには便利な [パイプラインAPI](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) が用意されており、複数のデータ処理ステップを組み合わせられます。 <strong>パイプライン</strong> は、複数の <strong>推定器</strong>. を連結したものです。この場合、まずモデルに多項式特徴量を追加し、その後で回帰モデルを学習するパイプラインを作成します。

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

を使用すると、 `PolynomialFeatures(2)` 入力データから2次までの多項式をすべて含めることになります。この場合は単に `DayOfYear`<sup>2</sup>となりますが、入力変数XとYが2つある場合は、X<sup>2</sup>、XY、Y<sup>2</sup>が追加されます。必要であれば、より高次の多項式を使うこともできます。

パイプラインは、元の `LinearRegression` オブジェクトと同様に使用できます。つまり、パイプラインを `fit` してから、 `predict` を使って予測結果を取得できます。

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

滑らかな近似曲線をプロットするには、 `np.linspace` 順序がばらばらのテストデータに直接プロットするのではなく、入力値の均一な範囲を作成します。 (そうしないとジグザグの線になってしまいます):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

テストデータと近似曲線を示したグラフです。

<img alt="Polynomial regression" src="../../../../translated_images/ja/poly-results.ee587348f0f1f60b.webp" width="50%" />

多項式回帰を使用すると、RMSEをわずかに下げ、決定係数を上げることができますが、大きな改善ではありません。他の特徴量も考慮する必要があります!

> カボチャの価格が最も安くなるのは、ハロウィーンの頃のようです。これをどう説明できますか？ 

🎃 おめでとうございます。パイ用カボチャの価格予測に役立つモデルを作成できました。同じ手順をすべての種類のカボチャに繰り返すこともできますが、手間がかかります。次は、カボチャの品種をモデルで考慮する方法を学びましょう!

## カテゴリ特徴量

理想的には、同じモデルを使ってさまざまな品種の価格を予測したいところです。しかし、 `Variety` 列は、 `Month`のような列とは少し異なり、数値以外の値が含まれています。このような列は <strong>カテゴリ</strong>.

[![初心者向け機械学習 - 線形回帰によるカテゴリ特徴量の予測](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 カテゴリ特徴量の使用方法を短い動画で確認するには、上の画像をクリックしてください。

品種によって平均価格がどのように異なるかを確認できます。

<img alt="Average price by variety" src="../../../../translated_images/ja/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

品種を考慮するには、まず数値形式に変換、つまり <strong>エンコード</strong> する必要があります。いくつかの方法があります。

* 単純な <strong>数値エンコーディング</strong> では、品種の一覧表を作成し、品種名をその表でのインデックスに置き換えます。これは線形回帰には最適な方法ではありません。線形回帰ではインデックスの実際の数値を結果に加算し、係数を掛けるためです。この場合、インデックス番号と価格の関係は明らかに非線形です。インデックスを特定の順序に並べても同じです。
* <strong>ワンホットエンコーディング</strong> では、 `Variety` 列を品種ごとに4つの列に置き換えます。各列には、対応する行がその品種であれば `1` を、それ以外の場合は `0` を格納します。つまり、線形回帰ではカボチャの品種ごとに1つずつ、合計4つの係数が使われます。それぞれの係数は、その品種の「基準価格」 (あるいは、より正確には「追加価格」) を表します。

以下のコードは、品種をワンホットエンコーディングする方法を示しています。

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

ワンホットエンコードした品種を入力として線形回帰を学習するには、 `X` と `y` データを正しく初期化するだけです。

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

残りのコードは、先ほど線形回帰を学習させたときに使ったものと同じです。試してみると、平均二乗誤差はほぼ同じですが、決定係数が大幅に高くなることがわかります (~77%)。さらに正確な予測を得るには、より多くのカテゴリ特徴量に加えて、次のような数値特徴量も考慮できます。 `Month` や `DayOfYear`。特徴量を1つの大きな配列にまとめるには、 `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

ここではさらに、 `City` と `Package` の種類も考慮しており、RMSEは2.84 (10.5%)、決定係数は0.94になります!

## すべてをまとめる

最適なモデルを作るには、上の例の (ワンホットエンコードしたカテゴリデータと数値データを組み合わせて) 多項式回帰と一緒に使用できます。参考までに、完全なコードを示します。

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

これにより、決定係数はほぼ97%、RMSEは2.23となり、最も高い性能が得られるはずです (~予測誤差8%).

| モデル | RMSE | 決定係数 |
|-------|-----|---------------|
| `DayOfYear` 線形 | 2.77 (17.2%) | 0.07 |
| `DayOfYear` 多項式 | 2.73 (17.0%) | 0.08 |
| `Variety` 線形 | 5.24 (19.7%) | 0.77 |
| すべての特徴量を使った線形回帰 | 2.84 (10.5%) | 0.94 |
| すべての特徴量を使った多項式回帰 | 2.23 (8.25%) | 0.97 |

🏆 よくできました! このレッスンで4つの回帰モデルを作成し、モデルの品質を97%まで向上させました。回帰の最後のセクションでは、カテゴリを判定するためのロジスティック回帰について学びます。 

---
## 🚀チャレンジ

このノートブックでさまざまな変数を試し、相関関係がモデルの精度にどのように関係するか確認してください。

## [講義後の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## 復習と自主学習

このレッスンでは線形回帰について学びました。他にも重要な種類の回帰があります。ステップワイズ、リッジ、ラッソ、Elasticnetの各手法について調べてみましょう。さらに学ぶためのおすすめの講座は、 [スタンフォード大学の統計的学習コース](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## 課題 

[モデルを構築する](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->