# クラスタリング入門

クラスタリングは [教師なし学習](https://wikipedia.org/wiki/Unsupervised_learning) の一種で、データセットにラベルが付いていない、または入力が事前に定義された出力と対応付けられていないことを前提とします。さまざまなアルゴリズムを使ってラベルのないデータを調べ、データ内のパターンに基づいてグループ分けします。 

[![PSquareの「No One Like You」](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 上の画像をクリックすると動画を視聴できます。クラスタリングを使った機械学習を学びながら、ナイジェリアのダンスホール音楽を楽しみましょう。これはPSquareによる、2014年の高評価の曲です。

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### はじめに

[クラスタリング](https://doi.org/10.1007/978-0-387-30164-8_124) はデータ探索にとても役立ちます。ナイジェリアの人々が音楽を聴く方法に見られる傾向やパターンを見つけるのに役立つか、見てみましょう。

✅ クラスタリングの用途について、少し考えてみましょう。日常生活では、洗濯物の山から家族それぞれの服を仕分けるときにもクラスタリングが行われています 🧦👕👖🩲。データサイエンスでは、ユーザーの好みを分析したり、ラベルのないデータセットの特徴を特定したりするときに使われます。クラスタリングは、靴下の引き出しのような混乱を整理し、意味を見いだすのに役立ちます。

[![機械学習入門](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 上の画像をクリックすると動画を視聴できます。MITのJohn Guttagがクラスタリングについて紹介します。

実務では、クラスタリングを市場の細分化や、どの年齢層がどの商品を購入するかの特定などに利用できます。また、クレジットカード取引のデータセットから不正を検出するなど、異常検知にも使えます。あるいは、医療画像の一群から腫瘍を見つけるためにクラスタリングを利用することもできます。 

✅ 銀行、電子商取引、ビジネスなどの場面で、実際にクラスタリングに遭遇したことがあるか、少し考えてみましょう。

> 🎓 興味深いことに、クラスター分析は1930年代に人類学と心理学の分野で始まりました。どのように使われたか、想像できますか？

あるいは、買い物リンク、画像、レビューなどで検索結果をグループ分けするのにも使えます。クラスタリングは、規模の大きなデータセットを縮約し、より細かな分析を行いたい場合に便利です。そのため、ほかのモデルを構築する前にデータについて学ぶ手法として利用できます。

✅ データをクラスターに整理したら、クラスターIDを割り当てます。この手法は、データセットのプライバシーを守るときにも役立ちます。識別につながる情報を使う代わりに、データポイントをクラスターIDで参照できるからです。クラスター内のほかの要素ではなく、クラスターIDを使って識別する理由をほかにも思いつきますか？

クラスタリング手法について、さらに理解を深めるにはこちらの [学習モジュール](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## クラスタリングを始める

[Scikit-learnには、クラスタリングを行うためのさまざまな](https://scikit-learn.org/stable/modules/clustering.html) 手法が用意されています。どの手法を選ぶかは、用途によって異なります。ドキュメントによると、それぞれの手法にはさまざまな利点があります。以下に、Scikit-learnがサポートする手法と、それぞれに適した用途を簡略化した表で示します。

| 手法名                  | 用途                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | 汎用、帰納的                                             |
| アフィニティ伝播法         | 多数の不均等なクラスター、帰納的                                       |
| 平均シフト法                   | 多数の不均等なクラスター、帰納的                                       |
| スペクトラルクラスタリング          | 少数の均等なクラスター、トランスダクティブ                                       |
| Ward階層的クラスタリング | 多数の制約付きクラスター、トランスダクティブ                               |
| 凝集型クラスタリング     | 多数の制約付きクラスター、非ユークリッド距離、トランスダクティブ               |
| DBSCAN                       | 非平坦な幾何学、不均等なクラスター、トランスダクティブ                       |
| OPTICS                       | 非平坦な幾何学、密度が変化する不均等なクラスター、トランスダクティブ |
| ガウス混合モデル            | 平坦な幾何学、帰納的                                               |
| BIRCH                        | 外れ値を含む大規模データセット、帰納的                                 |

> 🎓 クラスターの作成方法は、データポイントをどのように集めてグループ化するかと大きく関係しています。用語をいくつか見ていきましょう。
>
> 🎓 [「トランスダクティブ」と「帰納的」](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> トランスダクティブ推論は、特定のテスト事例に対応する、観測済みの訓練事例から導かれます。帰納的推論は、一般的な規則に対応する訓練事例から導かれ、その規則が後になってテスト事例に適用されます。 
> 
> 例を挙げましょう。データセットにラベルが一部しか付いていないとします。「レコード」もあれば、「CD」もあり、空欄のものもあります。あなたの仕事は、空欄にラベルを付けることです。帰納的な方法を選ぶ場合、「レコード」と「CD」を探すモデルを訓練し、そのラベルをラベルのないデータに適用します。この方法では、実際には「カセットテープ」であるものを分類するのが難しくなります。一方、トランスダクティブな方法は、似た項目をまとめてからグループにラベルを付けるため、このような未知のデータをより効果的に扱えます。この例では、クラスターが「丸い形の音楽関連のもの」と「四角い形の音楽関連のもの」を表すかもしれません。 
> 
> 🎓 [「非平坦」と「平坦」な幾何学](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> 数学用語に由来する「非平坦」と「平坦」な幾何学とは、点間の距離を「平坦」な ([ユークリッド](https://wikipedia.org/wiki/Euclidean_geometry)) または「非平坦」な (非ユークリッド) 幾何学的手法によって測定することを指します。 
>
>ここでいう「平坦」とは、ユークリッド幾何学を指します。 (その一部は「平面」幾何学として教えられ、)非平坦とは非ユークリッド幾何学を指します。幾何学は機械学習とどう関係するのでしょうか？どちらも数学に根ざした分野であるため、クラスター内の点間の距離を測る共通の方法が必要です。データの性質に応じて、「平坦」または「非平坦」な方法で測定できます。 [ユークリッド距離](https://wikipedia.org/wiki/Euclidean_distance) は、2点間の線分の長さとして測定されます。 [非ユークリッド距離](https://wikipedia.org/wiki/Non-Euclidean_geometry) は曲線に沿って測定されます。データを可視化したとき、平面上に存在していないように見える場合は、それを扱うための専用アルゴリズムが必要になることがあります。
>
![平坦・非平坦な幾何学のインフォグラフィック](../../../../translated_images/ja/flat-nonflat.d1c8c6e2a96110c1.webp)
> インフォグラフィック制作： [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [「距離」](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> クラスターは距離行列、たとえば点間の距離によって定義されます。この距離はいくつかの方法で測定できます。ユークリッド距離を使うクラスターは、点の値の平均で定義され、「重心」または中心点を持ちます。そのため、距離はその重心までの距離として測定されます。非ユークリッド距離では「クラストロイド」を使い、これはほかの点に最も近い点を指します。クラストロイドは、さらにさまざまな方法で定義できます。
> 
> 🎓 [「制約付き」](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [制約付きクラスタリング](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) は、この教師なし手法に「半教師あり」学習を取り入れます。点どうしの関係に「連結不可」または「連結必須」の印を付けることで、データセットに特定の規則を適用します。
>
>例を挙げましょう。ラベルなし、または一部だけラベル付けされたデータの一群をアルゴリズムに自由に処理させると、生成されるクラスターの質が低くなることがあります。上の例では、「丸い形の音楽関連のもの」「四角い形の音楽関連のもの」「三角形のもの」「クッキー」が同じクラスターにまとめられるかもしれません。何らかの制約、つまり従うべき規則を与えれば、 (「アイテムはプラスチック製でなければならない」「アイテムは音楽を再生できなければならない」) アルゴリズムがより適切な選択をするよう「制約」できます。
> 
> 🎓「密度」
> 
> 「ノイズの多い」データは「高密度」と見なされます。各クラスター内の点間の距離を調べると、密度が高かったり低かったり、つまり「密集」していたりする場合があります。そのため、こうしたデータは適切なクラスタリング手法で分析する必要があります。 [この記事](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) では、密度にばらつきがあるノイズの多いデータセットを調べる際に、K-MeansクラスタリングとHDBSCANアルゴリズムを使う違いを示しています。

## クラスタリングアルゴリズム

クラスタリングアルゴリズムは100種類以上あり、どれを使うかは対象データの性質によって異なります。主なものをいくつか見てみましょう。

- <strong>階層的クラスタリング</strong>. あるオブジェクトが、遠くにあるオブジェクトではなく近くのオブジェクトとの近さによって分類される場合、ほかのオブジェクトとの距離に基づいてクラスターが形成されます。Scikit-learnの凝集型クラスタリングは階層的手法です。

   ![階層的クラスタリングのインフォグラフィック](../../../../translated_images/ja/hierarchical.bf59403aa43c8c47.webp)
   > インフォグラフィック制作： [Dasani Madipalli](https://twitter.com/dasani_decoded)

- <strong>重心ベースのクラスタリング</strong>. このよく使われるアルゴリズムでは、まず形成するクラスターの数「k」を選ぶ必要があります。その後、アルゴリズムがクラスターの中心点を求め、その周囲にデータを集めます。 [K-meansクラスタリング](https://wikipedia.org/wiki/K-means_clustering) は、重心ベースのクラスタリングの中でもよく使われる手法です。最も近い平均値によって中心を決めることから、この名前が付いています。クラスターからの二乗距離が最小化されます。

   ![重心ベースのクラスタリングのインフォグラフィック](../../../../translated_images/ja/centroid.097fde836cf6c918.webp)
   > インフォグラフィック制作： [Dasani Madipalli](https://twitter.com/dasani_decoded)

- <strong>分布ベースのクラスタリング</strong>. 統計モデリングに基づく分布ベースのクラスタリングでは、データポイントがあるクラスターに属する確率を求め、それに応じて割り当てます。ガウス混合モデルはこの種類に属します。

- <strong>密度ベースのクラスタリング</strong>. データポイントは、密度、つまり互いに集まっている度合いに基づいてクラスターに割り当てられます。グループから離れたデータポイントは、外れ値またはノイズと見なされます。DBSCAN、平均シフト法、OPTICSはこの種類のクラスタリングに属します。

- <strong>グリッドベースのクラスタリング</strong>. 多次元データセットではグリッドを作成し、データをグリッドのセルに分割することでクラスターを形成します。

## 演習：データをクラスタリングする

クラスタリングという手法は、適切な可視化によって大きな効果を発揮します。まずは音楽データを可視化してみましょう。この演習では、データの性質に最も適したクラスタリング手法を選ぶための手がかりを得ます。

1. このフォルダーにある [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) ファイルを開きます。

1. データを適切に可視化するための `Seaborn` パッケージをインポートします。

    ```python
    !pip install seaborn
    ```

1. 次のファイルから曲のデータを追加します： [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv)曲に関するデータを含むデータフレームを読み込みます。ライブラリをインポートし、データを出力して、このデータを調べる準備をしましょう。

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    データの最初の数行を確認します：

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. 以下を呼び出してデータフレームの情報を取得します `info()`:

    ```python
    df.info()
    ```

   出力は次のようになります：

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 530 entries, 0 to 529
    Data columns (total 16 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   name              530 non-null    object 
     1   album             530 non-null    object 
     2   artist            530 non-null    object 
     3   artist_top_genre  530 non-null    object 
     4   release_date      530 non-null    int64  
     5   length            530 non-null    int64  
     6   popularity        530 non-null    int64  
     7   danceability      530 non-null    float64
     8   acousticness      530 non-null    float64
     9   energy            530 non-null    float64
     10  instrumentalness  530 non-null    float64
     11  liveness          530 non-null    float64
     12  loudness          530 non-null    float64
     13  speechiness       530 non-null    float64
     14  tempo             530 non-null    float64
     15  time_signature    530 non-null    int64  
    dtypes: float64(8), int64(4), object(4)
    memory usage: 66.4+ KB
    ```

1. 以下を呼び出して、null値がないか再確認します `isnull()` 合計が0であることを確認します：

    ```python
    df.isnull().sum()
    ```

    問題ありません：

    ```output
    name                0
    album               0
    artist              0
    artist_top_genre    0
    release_date        0
    length              0
    popularity          0
    danceability        0
    acousticness        0
    energy              0
    instrumentalness    0
    liveness            0
    loudness            0
    speechiness         0
    tempo               0
    time_signature      0
    dtype: int64
    ```

1. データを要約します：

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | count | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | mean  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | std   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 ラベル付きデータを必要としない教師なし手法であるクラスタリングを行うのに、なぜこのデータをラベル付きで表示しているのでしょうか？データ探索の段階ではラベルが役立ちますが、クラスタリングアルゴリズムの実行に必須ではありません。列見出しを削除して、列番号でデータを参照してもかまいません。 

データの全体的な値を確認しましょう。人気度が「0」の場合があることに注目してください。これはランキングがない曲を示しています。これは後ほど削除します。

1. 棒グラフを使って、最も人気のあるジャンルを調べましょう：

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![最も人気のあるジャンル](../../../../translated_images/ja/popular.9c48d84b3386705f.webp)

✅ 上位の値をもっと表示するには、topの値を `[:5]` 大きくするか、削除してすべて表示します。

上位のジャンルが「Missing」と表示されている場合、Spotifyがそのジャンルを分類していないことを意味します。これを除外しましょう。

1. 欠損データをフィルタリングして除外します

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ジャンルをもう一度確認しましょう：

    ![most popular](../../../../translated_images/ja/all-genres.1d56ef06cefbfcd6.webp)

1. 上位3つのジャンルが、このデータセットの大部分を占めています。ここでは `afro dancehall`, `afropop`、および `nigerian pop`に加えて、人気度が0の項目を除外するようデータセットをさらにフィルタリングします (これはデータセット内で人気度が分類されていないことを意味し、今回の目的ではノイズとみなせます):

    ```python
    # value_counts() lists genres from most to least common; keep the names of the top three
    top_genres = df['artist_top_genre'].value_counts().index[:3]
    # Keep rows in one of those genres (isin) that also have a popularity above 0
    df = df[df['artist_top_genre'].isin(top_genres) & (df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. データ間に特に強い相関があるか、簡単に確認してみましょう：

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![相関](../../../../translated_images/ja/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

このデータセットでは、曲の人気度に対する認識とダンス性の間に収束が見られるでしょうか？FacetGridを見ると、ジャンルに関係なく同心円状に並んでいます。このジャンルでは、ナイジェリアの人々の好みが特定のダンス性のレベルに収束しているのでしょうか？  

✅ さまざまなデータポイントを試してみましょう (energy、loudness、speechiness) など、ほかのデータポイントや、異なるジャンルも試してみましょう。何がわかるでしょうか？ `df.describe()` 表を見て、データポイント全体の分布を確認してください。

### 演習 - データの分布

人気度を踏まえたとき、ダンス性に対する認識はこの3つのジャンルで大きく異なるでしょうか？

1. 上位3つのジャンルについて、指定したx軸とy軸に沿った人気度とダンス性のデータ分布を調べましょう。

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    全体的な収束点の周囲に同心円状の分布が見られ、データポイントの分布を確認できます。

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/ja/distribution.9be11df42356ca95.webp)

1. 散布図を作成します：

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    同じ軸を使った散布図でも、同様の収束パターンが見られます

    ![Facetgrid](../../../../translated_images/ja/facetgrid.9b2e65ce707eba1f.webp)

一般に、クラスタリングでは散布図を使ってデータのクラスターを示すことができるため、この種の可視化を習得することは非常に役立ちます。次のレッスンでは、このフィルタリング済みデータにk-meansクラスタリングを適用し、興味深い形で重なり合っているように見えるデータ内のグループを見つけます。

---

## 🚀課題

次のレッスンに備えて、本番環境で見つけて利用する可能性のあるさまざまなクラスタリングアルゴリズムについて、図表を作成しましょう。クラスタリングでは、どのような問題に対処しようとしているのでしょうか？

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## 復習と自主学習

これまで学んだように、クラスタリングアルゴリズムを適用する前に、データセットの性質を理解しておくとよいでしょう。このトピックについて、 [こちら](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[こちらの参考になる記事では](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) さまざまな形状のデータに対して、それぞれのクラスタリングアルゴリズムがどのように振る舞うかを、さまざまな方法で説明しています。

## 課題

[クラスタリングのためのほかの可視化手法を調べましょう](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->