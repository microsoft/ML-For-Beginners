# K-Means 分群

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/29)

在本課中，你將學習如何使用 Scikit-learn 和先前匯入的尼日利亞音樂資料集建立群集。我們會介紹 K-Means 分群的基本知識。請記住，正如你在上一課中學到的，處理群集的方法有很多，而你所使用的方法取決於資料。我們會嘗試使用 K-Means，因為它是最常見的分群技術。現在開始吧!

你將會學到以下詞彙：

- 輪廓係數評分
- 肘部法
- 慣性
- 方差

## 簡介

[K-Means 分群](https://wikipedia.org/wiki/K-means_clustering) 是一種源自訊號處理領域的方法。它透過一系列觀察，將一組資料劃分為「k」個群集。每項觀察都會將指定資料點歸入最接近的「平均值」，亦即群集中心點所在的群組。

這些群集可以用 [Voronoi 圖](https://wikipedia.org/wiki/Voronoi_diagram)呈現，其中包括一個點 (或「種子」) 及其相應的區域。 

![Voronoi 圖](../../../../translated_images/zh-MO/voronoi.1dc1613fb0439b95.webp)

> 資訊圖由 [Jen Looper 製作](https://twitter.com/jenlooper)

K-Means 分群流程 [分為三個步驟執行](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. 演算法會從資料集中抽樣，選出 k 個中心點。之後，它會不斷循環：
    1. 將每個樣本指派給最近的質心。
    2. 計算指派給上一輪質心的所有樣本的平均值，並以此建立新的質心。
    3. 然後，計算新舊質心之間的差異，並重複此步驟，直至質心穩定為止。

使用 K-Means 的其中一個缺點是，你需要設定「k」，也就是質心的數量。幸好，「肘部法」有助估算一個適合作為「k」起始值的數字。你稍後會試試這個方法。

## 先備條件

在本課中，你會使用 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) 檔案，當中包含你在上一課匯入的資料，以及初步清理的內容。

## 練習 — 準備工作

首先，再看看歌曲資料。

1. 為每個欄位建立箱形圖，呼叫 `boxplot()` ：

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

    這些資料有點嘈雜：透過查看每個欄位的箱形圖，你會看到離群值。

    ![outliers](../../../../translated_images/zh-MO/boxplots.8228c29dabd0f292.webp)

你可以逐一檢查資料集並移除這些離群值，但這樣會令資料量大幅減少。

1. 目前，選擇要用於分群練習的欄位。選取取值範圍相近的欄位，並將 `artist_top_genre` 欄位編碼為數值資料：

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. 現在，你需要選擇目標群集數量。你知道我們從資料集中挑選了 3 種歌曲類型，所以試試設定為 3：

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

你會看到列印出一個陣列，顯示預測的群集 (0、1 或 2) ，分別對應資料框中的每一列。

1. 使用這個陣列計算「輪廓係數」：

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## 輪廓係數

輪廓係數越接近 1 越好。此分數介乎 -1 至 1；若分數為 1，表示群集密集，並與其他群集清楚分隔。接近 0 的值表示群集互相重疊，樣本非常接近相鄰群集的決策邊界。 [(來源)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

我們的分數是 **.53**, ，正好處於中間。這表示我們的資料不太適合採用這種分群方式，但我們還是繼續吧。

### 練習 — 建立模型

1. 匯入 `KMeans` 並開始分群流程。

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

之前你推斷，由於目標是將歌曲分成 3 種類型，因此應選擇 3 個群集。但真的是這樣嗎？

1. 使用「肘部法」確認一下。

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    使用你在上一步建立的 `wcss` 變數建立圖表，找出肘部的「彎折」位置，以此判斷最佳群集數量。也許它 <strong>是</strong> 3!

    ![elbow method](../../../../translated_images/zh-MO/elbow.72676169eed744ff.webp)

## 練習 — 顯示群集

1. 再試一次這個流程，這次設定三個群集，並以散佈圖顯示群集：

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

    這個模型的準確度不太理想，而群集的形狀正好提示了原因。 

    ![clusters](../../../../translated_images/zh-MO/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/zh-MO/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## 方差

方差的定義是「各數值與平均值之差的平方的平均值」 [(來源)](https://www.mathsisfun.com/data/standard-deviation.html)。在這個分群問題中，它指的是資料集中的數值與平均值相差過大。 

✅ 現在正是思考如何解決這個問題的好時機。再稍微調整資料？使用不同的欄位？改用其他演算法？提示：試試 [縮放資料](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) 以進行正規化，並測試其他欄位。

> 試用這個「[方差計算器](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)」，進一步了解這個概念。

---

## 🚀挑戰

花點時間研究這個筆記本並調整參數。你能否透過進一步清理資料來提高模型的準確度 (例如移除離群值)？你可以使用權重，讓指定的資料樣本佔更大比重。你還可以怎樣做，才能建立更好的群集？

提示：試試縮放資料。筆記本中有一段已註解的程式碼，可加入標準縮放，令各資料欄位的取值範圍更接近。你會發現，雖然輪廓係數會下降，但肘部圖中的「轉折」會變得平滑。這是因為不縮放資料會令方差較小的資料佔更大比重。你可以進一步閱讀這個問題的相關資料 [此處](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## 複習及自學

看看 K-Means 模擬器 [例如這個](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)。你可以使用這個工具將樣本資料點視覺化，並找出其質心。你可以調整資料的隨機程度、群集數量及質心數量。這有助你了解如何將資料分組嗎？

另外，也看看 [這份有關 K-Means 的講義](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) ，由 Stanford 提供。

## 作業

[試試不同的分群方法](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->