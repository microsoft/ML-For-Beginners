# K-Meansクラスタリング

## [講義前クイズ](https://ff-quizzes.netlify.app/en/ml/quiz/29)

このレッスンでは、Scikit-learnと、先ほどインポートしたナイジェリア音楽のデータセットを使ってクラスターを作成する方法を学びます。クラスタリングにおけるK-Meansの基本を扱います。前のレッスンで学んだように、クラスターを扱う方法はさまざまで、使用する手法はデータによって異なることを覚えておいてください。最も一般的なクラスタリング手法であるK-Meansを試してみましょう。それでは始めましょう!

学習する用語:

- シルエットスコア
- エルボー法
- 慣性
- 分散

## はじめに

[K-Meansクラスタリング](https://wikipedia.org/wiki/K-means_clustering) は信号処理の分野に由来する手法です。一連の観測値を使って、データのグループを「k」個のクラスターに分割します。各観測値は、データポイントを最も近い「平均」、つまりクラスターの中心点に基づいてグループ化します。

クラスターは次のように可視化できます: [ボロノイ図](https://wikipedia.org/wiki/Voronoi_diagram)。これは点を含み (、または「シード」と) その対応領域を表します。 

![ボロノイ図](../../../../translated_images/ja/voronoi.1dc1613fb0439b95.webp)

> インフォグラフィック作成: [Jen Looper](https://twitter.com/jenlooper)

K-Meansクラスタリングのプロセス [は3段階で実行されます](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. アルゴリズムはデータセットからサンプリングして、k個の中心点を選択します。その後、次の処理を繰り返します:
    1. 各サンプルを最も近い重心に割り当てます。
    2. 前の重心に割り当てられたすべてのサンプルの平均値を求め、新しい重心を作成します。
    3. 次に、新旧の重心の差を計算し、重心が安定するまで繰り返します。

K-Meansを使用する際の欠点の一つは、「k」、つまり重心の数を決める必要があることです。幸い、「エルボー法」を使うと「k」の適切な初期値を推定できます。すぐに試してみましょう。

## 前提条件

このレッスンでは、 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) ファイルを使います。このファイルには、前のレッスンで行ったデータのインポートと初期クリーニングが含まれています。

## 演習 - 準備

まず、曲のデータをもう一度確認しましょう。

1. 箱ひげ図を作成するには、 `boxplot()` 各列に対して呼び出します:

    ```python
    plt.figure(figsize=(20,20), dpi=200)
    
    plt.subplot(4,3,1)
    sns.boxplot(x = 'popularity', data = df)
    
    plt.subplot(4,3,2)
    sns.boxplot(x = 'acousticness', data = df)
    
    plt.subplot(4,3,3)
    sns.boxplot(x = 'energy', data = df)
    
    plt.subplot(4,3,4)
    sns.boxplot(x = 'instrumentalness', data = df)
    
    plt.subplot(4,3,5)
    sns.boxplot(x = 'liveness', data = df)
    
    plt.subplot(4,3,6)
    sns.boxplot(x = 'loudness', data = df)
    
    plt.subplot(4,3,7)
    sns.boxplot(x = 'speechiness', data = df)
    
    plt.subplot(4,3,8)
    sns.boxplot(x = 'tempo', data = df)
    
    plt.subplot(4,3,9)
    sns.boxplot(x = 'time_signature', data = df)
    
    plt.subplot(4,3,10)
    sns.boxplot(x = 'danceability', data = df)
    
    plt.subplot(4,3,11)
    sns.boxplot(x = 'length', data = df)
    
    plt.subplot(4,3,12)
    sns.boxplot(x = 'release_date', data = df)
    ```

    このデータには少しノイズがあります。各列を箱ひげ図で見ると、外れ値を確認できます。

    ![outliers](../../../../translated_images/ja/boxplots.8228c29dabd0f292.webp)

データセットを調べて外れ値を取り除くこともできますが、そうするとデータがかなり少なくなってしまいます。

1. 今回は、クラスタリング演習に使用する列を選びます。範囲が似ている列を選び、 `artist_top_genre` 列を数値データとしてエンコードします:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. 次に、対象とするクラスター数を選ぶ必要があります。データセットから3つの曲のジャンルを取り出したので、3つにしてみましょう:

    ```python
    from sklearn.cluster import KMeans
    
    nclusters = 3 
    seed = 0
    
    km = KMeans(n_clusters=nclusters, random_state=seed)
    km.fit(X)
    
    # Predict the cluster for each data point
    
    y_cluster_kmeans = km.predict(X)
    y_cluster_kmeans
    ```

各行について予測されたクラスターを示す配列が出力されます (0、1、または2) がデータフレームの各行に割り当てられています。

1. この配列を使って「シルエットスコア」を計算します:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## シルエットスコア

1に近いシルエットスコアを目指します。このスコアは-1から1の範囲で変化し、スコアが1なら、クラスターは密集しており、他のクラスターから明確に分離されています。0に近い値は、クラスターが重なり、サンプルが隣接クラスターとの境界に非常に近いことを示します。 [(出典)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

スコアは **.53**, なので、ちょうど中間あたりです。これは、このデータがこの種のクラスタリングに特に適しているわけではないことを示していますが、続けてみましょう。

### 演習 - モデルを構築する

1. をインポートし、 `KMeans` クラスタリング処理を始めます。

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    ここには、説明が必要な箇所がいくつかあります。

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### エルボー法

先ほど、対象とする曲のジャンルが3つなので、クラスターも3つにすべきだと考えました。しかし、本当にそうでしょうか？

1. 「エルボー法」を使って確認しましょう。

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    次の `wcss` 変数は前のステップで作成しました。これを使って、エルボーの「曲がり目」がどこにあるかを示すグラフを作成します。これは最適なクラスター数を示します。もしかすると <strong>は</strong> 3!

    ![elbow method](../../../../translated_images/ja/elbow.72676169eed744ff.webp)

## 演習 - クラスターを表示する

1. 今度はクラスター数を3に設定して、同じ手順を繰り返し、散布図でクラスターを表示してみましょう:

    ```python
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters = 3)
    kmeans.fit(X)
    labels = kmeans.predict(X)
    plt.scatter(df['popularity'],df['danceability'],c = labels)
    plt.xlabel('popularity')
    plt.ylabel('danceability')
    plt.show()
    ```

1. モデルの精度を確認しましょう:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    このモデルの精度はあまり高くありません。クラスターの形状を見ると、その理由がわかります。 

    ![clusters](../../../../translated_images/ja/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ja/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## 分散

分散は「平均からの差の二乗の平均」と定義されます [(出典)](https://www.mathsisfun.com/data/standard-deviation.html)。このクラスタリングの問題では、データセット内の値が平均から大きく離れる傾向にあることを指します。 

✅ この問題を解決する方法を考える絶好の機会です。データをもう少し調整しますか？別の列を使いますか？別のアルゴリズムを使いますか？ヒント: 試してみましょう [データをスケーリング](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) して正規化し、他の列も試してみましょう。

> この「[分散計算機](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)」を使って、概念をもう少し理解しましょう。

---

## 🚀チャレンジ

このノートブックを使って、パラメーターを調整しながら時間をかけて取り組みましょう。データをさらにクリーニングして、モデルの精度を改善できますか (たとえば、外れ値を取り除く)ことで改善できるでしょうか？重みを使って、特定のデータサンプルをより重視することもできます。より良いクラスターを作るために、他に何ができるでしょうか？

ヒント: データをスケーリングしてみましょう。ノートブックには、データ列の範囲が互いに近くなるよう標準スケーリングを追加するコードがコメントアウトされています。シルエットスコアは下がる一方で、エルボーグラフの「折れ曲がり」がなだらかになることがわかるでしょう。これは、データをスケーリングしないと、分散の小さいデータのほうが大きな重みを持つためです。この問題について、もう少し読んでみましょう [こちら](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [講義後クイズ](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## 復習と自主学習

K-Meansシミュレーターを見てみましょう [たとえば、こちらのようなツール](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)を使うと、サンプルデータポイントを可視化し、重心を特定できます。データのランダム性、クラスター数、重心の数を編集できます。このツールを使うと、データをどのようにグループ化できるかイメージしやすくなりますか？

また、 [K-Meansに関するこちらの配布資料](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) もスタンフォード大学のものです。

## 課題

[さまざまなクラスタリング手法を試してみましょう](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->