# K-Means 分群

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/29)

在本課中，你將學習如何使用 Scikit-learn，以及你之前匯入的尼日利亞音樂資料集建立分群。我們會介紹 K-Means 分群的基礎知識。請記住，正如你在上一課學到的，處理分群的方法有很多，而所用的方法取決於你的數據。我們會嘗試使用 K-Means，因為它是最常用的分群技術。現在就開始吧!

你將會學到以下術語：

- 輪廓分數
- 肘部法
- 慣性
- 變異

## 簡介

[K-Means 分群](https://wikipedia.org/wiki/K-means_clustering) 是一種源自訊號處理領域的方法。它透過一系列觀察結果，將數據群組分割及劃分為「k」個分群。每項觀察都會將指定的數據點歸入最接近的「平均值」，亦即分群的中心點。

這些分群可以視覺化為 [Voronoi 圖](https://wikipedia.org/wiki/Voronoi_diagram)，當中包括一個點 (或「種子」) 以及相應的區域。 

![Voronoi 圖](../../../../translated_images/zh-HK/voronoi.1dc1613fb0439b95.webp)

> 資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

K-Means 分群程序 [分三個步驟執行](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. 演算法會從資料集中抽樣，選取 k 個中心點。之後會進入循環：
    1. 將每個樣本分配至最近的質心。
    2. 以分配至先前質心的所有樣本的平均值，建立新的質心。
    3. 然後計算新舊質心之間的差異，並重複此步驟，直到質心穩定為止。

使用 K-Means 的其中一個缺點，是你需要設定「k」，即質心的數目。幸好，「肘部法」有助估算合適的「k」初始值。你很快就會試用這個方法。

## 先決條件

在本課中，你會使用 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) 檔案，當中包含你在上一課匯入的數據，以及進行的初步清理。

## 練習－準備

先再次查看歌曲數據。

1. 建立箱形圖，呼叫 `boxplot()` 以處理每一欄：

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

    這些數據有點雜亂：逐欄查看箱形圖時，你會看到離群值。

    ![outliers](../../../../translated_images/zh-HK/boxplots.8228c29dabd0f292.webp)

你可以逐一檢查資料集並移除這些離群值，但這樣會令數據變得相當少。

1. 目前，先選擇要在分群練習中使用的欄。選取範圍相近的欄，並將 `artist_top_genre` 欄編碼為數值數據：

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. 現在你需要選擇目標分群數目。你知道我們從資料集中挑選出了 3 種歌曲流派，所以先試試 3：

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

你會看到一個列印出來的陣列，顯示預測的分群 (0、1 或 2) 對應資料框中的每一列。

1. 使用這個陣列計算「輪廓分數」：

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## 輪廓分數

嘗試找出接近 1 的輪廓分數。此分數介乎 -1 至 1；若分數為 1，表示分群密集，且與其他分群清晰分隔。接近 0 的值則代表分群重疊，樣本非常接近相鄰分群的決策邊界。 [(來源)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

我們的分數是 **.53**, 所以正好處於中間位置。這表示我們的數據並不特別適合這種分群方式，但我們還是繼續吧。

### 練習－建立模型

1. 匯入 `KMeans` 並開始分群程序。

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    這裡有幾個部分值得解釋。

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### 肘部法

之前你推斷，由於目標是分出 3 種歌曲流派，因此應選擇 3 個分群。但真的是這樣嗎？

1. 使用「肘部法」確認一下。

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    使用你在上一步建立的 `wcss` 變數製作圖表，找出肘部的「彎折」位置，這代表最佳分群數目。也許它 <strong>是</strong> 3!

    ![elbow method](../../../../translated_images/zh-HK/elbow.72676169eed744ff.webp)

## 練習－顯示分群

1. 再次嘗試這個程序，這次設定三個分群，並以散佈圖顯示分群：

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

1. 檢查模型的準確度：

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    此模型的準確度不太理想，而分群的形狀可以讓你看出原因。 

    ![clusters](../../../../translated_images/zh-HK/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/zh-HK/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## 變異

變異的定義是「每個數值與平均值之差的平方的平均值」 [(來源)](https://www.mathsisfun.com/data/standard-deviation.html)。在這個分群問題中，這指的是資料集中的數值往往與平均值相差太大。 

✅ 現在正是思考如何解決這個問題的好時機。進一步調整數據？使用不同的欄？改用其他演算法？提示：試試 [縮放數據](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) 以進行正規化，並測試其他欄。

> 試用這個「[變異計算器](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)」，進一步了解這個概念。

---

## 🚀挑戰

花點時間調整這本筆記簿中的參數。透過進一步清理數據（例如 (移除離群值)），你能改善模型的準確度嗎？你可以使用權重，讓某些數據樣本佔更大比重。還可以怎樣做，才能建立更好的分群？

提示：試試縮放數據。筆記簿中有一段已註解的程式碼，會加入標準縮放，讓數據各欄的範圍更接近。你會發現，雖然輪廓分數會下降，但肘部圖上的「彎折」會變得平滑。這是因為不縮放數據，會令變異較小的數據佔更大比重。深入了解這個問題 [請看這裡](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## 複習及自學

看看 K-Means 模擬器 [例如這個](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)。你可以使用這個工具將樣本數據點視覺化，並找出其質心。你可以調整數據的隨機性、分群數目及質心數目。這有助你了解數據可以如何分組嗎？

另外，也可以看看 [這份 K-Means 講義](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) ，由史丹福大學提供。

## 作業

[嘗試不同的分群方法](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->