# Scikit-learnで回帰モデルを構築する：データの準備と可視化

![データ可視化のインフォグラフィック](../../../../translated_images/ja/data-visualization.54e56dded7c1a804.webp)

インフォグラフィック： [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [このレッスンはRでも利用できます!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## はじめに

Scikit-learnを使って機械学習モデルの構築に取り組むためのツールがそろったので、データに問いかける準備ができました。データを扱い、MLソリューションを適用する際には、データセットの可能性を適切に引き出すため、正しい問いの立て方を理解することが非常に重要です。

このレッスンでは、次のことを学びます。

- モデル構築に向けたデータの準備方法。
- データの可視化にMatplotlibを使う方法。
- より表現力豊かなデータ可視化にSeabornを使う方法。

## データに適切な問いを投げかける

答えたい問いによって、活用するMLアルゴリズムの種類が決まります。そして、得られる答えの質は、データの性質に大きく左右されます。

このレッスンで使用する [データ](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) を見てみましょう。この.csvファイルはVS Codeで開けます。ざっと目を通すだけで、空欄があり、文字列と数値データが混在していることがわかります。また、「Package」という奇妙な列には、「sacks」や「bins」など、さまざまな値が混在しています。実際のところ、このデータは少々扱いにくい状態です。

[![初心者向けML - データセットの分析とクリーニング方法](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 上の画像をクリックすると、このレッスン用のデータを準備する手順を紹介する短い動画を視聴できます。

実際、MLモデルをすぐに作成できる状態でデータセットを受け取れることは、あまりありません。このレッスンでは、標準的なPythonライブラリを使って生のデータセットを準備する方法を学びます。また、データを可視化するさまざまな手法も学びます。

## ケーススタディ：「カボチャ市場」

このフォルダーのルートにある `data` フォルダーには、.csvファイルが含まれています [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) このファイルには、都市ごとに分類されたカボチャ市場に関する1,757行のデータが含まれています。これは、米国農務省が配布する [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) から抽出した生データです。

### データの準備

このデータはパブリックドメインです。USDAのウェブサイトから都市ごとの個別ファイルとしてダウンロードできます。ファイルが多くなりすぎないよう、すべての都市のデータを1つのスプレッドシートにまとめてあります。そのため、データはすでにある程度 _準備_ されています。それでは、データを詳しく見ていきましょう。

### カボチャのデータからわかること - 最初の考察

このデータから何がわかりますか？すでに見たように、文字列、数値、空欄、そして意味を理解する必要がある奇妙な値が混在しています。

回帰手法を使って、このデータからどのような問いに答えられるでしょうか？たとえば、「特定の月に販売されるカボチャの価格を予測する」という問いはどうでしょう。データをもう一度見ると、この作業に必要なデータ構造を作るために変更すべき点がいくつかあります。
## 演習 - カボチャのデータを分析する

ここでは [Pandas](https://pandas.pydata.org/), (という名前は `Python Data Analysis`) を意味します。これは、カボチャのデータを整形、分析、準備するのにとても便利なツールです。

### まず、日付の欠損を確認する

まず、日付の欠損を確認するために、次の手順を行います。

1. 日付を月の形式に変換する (日付は米国形式なので、形式は `MM/DD/YYYY`).
2. 月を新しい列に抽出する

Visual Studio Codeで _notebook.ipynb_ ファイルを開き、スプレッドシートを新しいPandasデータフレームに読み込みます。

1. 最初の5行を表示するには `head()` 関数を使います。

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ 最後の5行を表示するには、どの関数を使いますか？

1. 現在のデータフレームに欠損データがあるか確認します。

    ```python
    pumpkins.isnull().sum()
    ```

    欠損データがありますが、今回の作業には影響しないかもしれません。

1. データフレームを扱いやすくするため、必要な列だけを選択します。 `loc` 元のデータフレームから行のグループを抽出する (第1引数として渡し) 、列を (第2引数として渡す)関数を使います。式 `:` は、以下の例では「すべての行」を意味します。

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### 次に、カボチャの平均価格を求める

特定の月におけるカボチャの平均価格を求める方法を考えてみましょう。この作業ではどの列を選べばよいでしょうか？ヒント：必要な列は3つです。

解決策： `Low Price` と `High Price` の各列の平均を求めて、新しいPrice列に入力し、Date列は月だけを示すように変換します。幸い、先ほどの確認によると、日付や価格に欠損データはありません。

1. 平均を計算するには、次のコードを追加します。

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ 確認したいデータは、自由に `print(month)`.

2. を使って出力してください。次に、変換したデータを新しいPandasデータフレームにコピーします。

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    データフレームを出力すると、きれいに整理されたデータセットが表示されます。これを使って、新しい回帰モデルを構築できます。

### ちょっと待って! 何かおかしな点があります

列を見ると、カボチャはさまざまな形態で販売されています。1 1 `Package` 9ブッシェル単位で販売されるものもあれば、1/2ブッシェル単位のものもあります。また、カボチャ1個単位やポンド単位で販売されるもの、大きさがさまざまな大箱で販売されるものもあります。/カボチャの重さを一貫した方法で量るのは、とても難しそうです

> 元データを詳しく見ると、

が「EACH」または「PER BIN」の場合、 `Unit of Sale` もインチ単位、ビン単位、または「each」になっているのがおもしろい点です。カボチャの重さを一貫した方法で量るのは難しそうです。そこで、 `Package` 列に「bushel」という文字列を含むカボチャだけを選択して絞り込みましょう。 `Package` 最初の.csv読み込み処理の下に、ファイルの先頭でフィルターを追加します。

1. ここでデータを出力すると、ブッシェル単位のカボチャを含む約415行だけが得られていることを確認できます。

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    ちょっと待って

### もう1つやることがあります! 行ごとにブッシェルの量が異なることに気づきましたか？ブッシェルあたりの価格を表示するには、価格を正規化する必要があります。計算して標準化しましょう。

を作成するコードブロックの後に、次の行を追加します。

1. データフレーム new_pumpkins ✅

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

によると [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)、ブッシェルの重さは農産物の種類によって異なります。ブッシェルは体積の単位だからです。「たとえば、トマト1ブッシェルは56ポンドの重さとされています……葉物野菜は軽い一方でかさばるため、ほうれん草1ブッシェルの重さはわずか20ポンドです。」なかなか複雑です! ブッシェルからポンドへの換算はせず、ブッシェル単位の価格を使うことにしましょう。ただし、カボチャのブッシェルについて調べると、データの性質を理解することがいかに重要かがよくわかります!

これで、ブッシェルの測定値に基づいて単位あたりの価格を分析できます。データをもう一度出力すると、標準化されていることを確認できます。

✅ 半ブッシェル単位で販売されているカボチャは、とても高価だと気づきましたか？その理由がわかりますか？ヒント：小さなカボチャは大きなカボチャよりずっと高価です。中が空洞の大きなパイ用カボチャが占める空間のため、1ブッシェルあたりの個数がずっと多いからでしょう。

## 可視化の方法

データサイエンティストの役割の一つは、扱っているデータの質や性質を示すことです。そのために、データのさまざまな側面を示す興味深い可視化、プロット、グラフ、チャートを作成することがよくあります。こうすることで、ほかの方法では見つけにくい関係性やデータの欠落を視覚的に示せます。

[![初心者向けML - Matplotlibでデータを可視化する方法](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 上の画像をクリックすると、このレッスンのデータを可視化する手順を紹介する短い動画を視聴できます。

可視化は、データに最も適した機械学習手法を判断する助けにもなります。たとえば、直線に沿っているように見える散布図は、そのデータが線形回帰に適していることを示します。

Jupyter Notebookで使いやすいデータ可視化ライブラリの1つが [Matplotlib](https://matplotlib.org/) (です。これは前のレッスンでも紹介しました).

> データ可視化について、さらに学ぶには [こちらのチュートリアル](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## 演習 - Matplotlibを試す

先ほど作成した新しいデータフレームを表示する、基本的なプロットをいくつか作成してみましょう。基本的な折れ線グラフでは何がわかるでしょうか？

1. ファイルの先頭にあるPandasのインポートの下に、Matplotlibをインポートします。

    ```python
    import matplotlib.pyplot as plt
    ```

1. ノートブック全体を再実行して、内容を更新します。
1. ノートブックの一番下にセルを追加し、データを箱ひげ図としてプロットします。

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![価格と月の関係を示す散布図](../../../../translated_images/ja/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### 役立つグラフにする

グラフで役立つデータを表示するには、通常、何らかの方法でデータをグループ化する必要があります。y軸に月を表示し、データの分布を示すプロットを作ってみましょう。

1. セルを追加して、グループ化した棒グラフを作成します。

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![価格と月の関係を示す棒グラフ](../../../../translated_images/ja/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## 演習 - Seabornを試す

Matplotlibは強力ですが、見栄えのよいグラフを作るには多くのコードが必要になることがあります。 [Seaborn](https://seaborn.pydata.org/) は、統計データの可視化を目的に設計されたライブラリで、 _Matplotlibをベースに構築されています。_ Pandasのデータフレームを直接扱い、魅力的な既定のスタイルを適用して、はるかに少ないコードでわかりやすいプロットを作成できます。SeabornはMatplotlibのオブジェクトを返すため、Matplotlibについてすでに知っていることを活用して、結果をさらに調整することもできます。

> Seabornがまだインストールされていない場合は、次のコマンドでインストールします `pip install seaborn`.

1. ノートブックの先頭で、ほかのライブラリのインポートの下にSeabornをインポートします。慣例として、次の名前でインポートします `sns`:

    ```python
    import seaborn as sns
    ```

### 関係を示す散布図

モデルを構築する前のデータ探索では、 _関係性_ を変数間で探すことが重要です。 [散布図](https://en.wikipedia.org/wiki/Scatter_plot) はそのための最適なツールの1つです。点が直線に沿っているように見える場合、2つの変数には相関がある可能性があり、線形回帰モデルがうまく機能する兆候です。

1. 先ほどの価格と月の散布図を、今度はSeabornの [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (関係性プロット)を使って再作成します。このプロットはデータフレームの列を直接扱えます。

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![価格と月の関係を示すSeabornの散布図](../../../../translated_images/ja/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. を渡すと、折れ線グラフに切り替えられます。 `kind="line"`。Seabornは線の信頼区間を示す網掛けの帯も描画します。

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![価格と月の関係を示すSeabornの折れ線グラフ](../../../../translated_images/ja/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### 分布を示す棒グラフ

先ほどはデータを手作業でグループ化し、Matplotlibで棒グラフを作成しました。Seabornの [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (カテゴリプロット) を使うと、グループ化と集計を自動で行えます。デフォルトでは `kind="bar"` 各カテゴリの平均値を、信頼区間を示す黒い線とともに表示します。

1. 月ごとの平均価格を棒グラフで表示してみましょう：

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![月ごとの価格分布を示すSeabornの棒グラフ](../../../../translated_images/ja/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### 相関を示すヒートマップ

散布図では一度に2つの変数を比較します。数値列が複数ある場合、 [ヒートマップ](https://en.wikipedia.org/wiki/Heat_map) を使うと、次の間の関係の強さを確認できます _すべての_ 列の組み合わせについて一度に確認できます。これは、モデルに入力する特徴量を選ぶ前に、最も相関の強い特徴量を見つける一般的な方法です (また、分類の混同行列を表示する際にも、後に同種のグラフが使われます).

1. Pandasで相関行列を作成し、Seabornの [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)で描画します。この `annot=True` オプションを指定すると、各セルに相関係数が表示されます：

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![数値列間の相関を示すSeabornのヒートマップ](../../../../translated_images/ja/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### MatplotlibとSeaborn、どちらを使う？

どちらのライブラリも知っておく価値があります：

- **Matplotlib** はグラフのあらゆる要素を細かく調整でき、ほぼすべてのPythonグラフ作成ライブラリの基盤となっています。
- **Seaborn** は統計グラフ向けの高水準な関数と魅力的なデフォルト設定を提供し、データフレームをそのまま扱えるため、探索的データ分析をより手早く行えます。

一般的なワークフローでは、まずSeabornでデータをすばやく探索し、細部を調整する必要があるときにMatplotlibを使います。

---

## 🚀チャレンジ

MatplotlibとSeabornが提供するさまざまな可視化の種類を調べてみましょう。回帰問題にはどの種類が最も適しているでしょうか？

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## 復習と自主学習

データを可視化するさまざまな方法を調べてみましょう。利用できるライブラリをリストアップし、2D可視化と3D可視化のように、どのタスクにどのライブラリが最適かを記録してください。どんなことが分かりますか？

## 課題

[可視化を探る](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->