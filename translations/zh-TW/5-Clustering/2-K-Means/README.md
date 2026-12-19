# K-Means 分群

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/29)

在本課程中，你將學習如何使用 Scikit-learn 和先前匯入的奈及利亞音樂資料集建立群集。我們將介紹 K-Means 分群的基礎知識。請記得，如同你在前一課學到的，處理群集的方法有很多種，而使用哪種方法取決於你的資料。我們將嘗試使用 K-Means，因為它是最常見的分群技術。開始吧!

你將學到的術語：

- 輪廓係數評分
- 肘部法
- 慣性
- 變異

## 簡介

[K-Means 分群](https://wikipedia.org/wiki/K-means_clustering) 是一種源自訊號處理領域的方法。此方法會透過一系列觀測值，將資料群組劃分為「k」個群集。每筆觀測值都會將指定的資料點歸入最接近的「平均值」，也就是群集中心點。

群集可以視覺化為 [Voronoi 圖](https://wikipedia.org/wiki/Voronoi_diagram)，其中包含一個點 (或「種子點」) 及其對應的區域。 

![Voronoi 圖](../../../../translated_images/zh-TW/voronoi.1dc1613fb0439b95.webp)

> 資訊圖表由 [Jen Looper 製作](https://twitter.com/jenlooper)

K-Means 分群流程 [分為三個步驟執行](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. 演算法會從資料集中抽樣，選出 k 個中心點。接著進入迴圈：
    1. 將每個樣本指派給最近的質心。
    2. 取指派給前一批質心的所有樣本之平均值，建立新的質心。
    3. 接著計算新舊質心之間的差異，並重複此過程，直到質心穩定為止。

使用 K-Means 的一個缺點是，你必須先決定「k」，也就是質心的數量。幸運的是，「肘部法」有助於估算「k」的良好起始值。你很快就會試試看。

## 先備知識

在本課程中，你會使用 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) 檔案，其中包含上一課匯入的資料，以及你進行的初步清理。

## 練習－準備

先再看一次歌曲資料。

1. 建立箱形圖，並呼叫 `boxplot()` 來處理每個欄位：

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

    這份資料有點雜訊：逐一觀察各欄位的箱形圖，就能看出離群值。

    ![outliers](../../../../translated_images/zh-TW/boxplots.8228c29dabd0f292.webp)

你可以檢查整個資料集並移除這些離群值，但這樣會讓資料變得相當精簡。

1. 目前先選擇要用於分群練習的欄位。挑選範圍相近的欄位，並將 `artist_top_genre` 欄位編碼為數值資料：

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. 現在你需要選擇目標群集數量。你知道我們從資料集中挑出了 3 種歌曲類型，所以先試試 3：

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

你會看到列印出一個陣列，其中包含預測的群集 (0、1 或 2) ，分別對應資料框中的每一列。

1. 使用這個陣列計算「輪廓係數」：

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## 輪廓係數

輪廓係數越接近 1 越好。此分數介於 -1 到 1 之間；若分數為 1，代表群集密集，且與其他群集明確分離。接近 0 的值則代表群集彼此重疊，樣本非常靠近相鄰群集的決策邊界。 [(來源)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

我們的分數是 **.53**, ，正好位於中間。這表示我們的資料不太適合使用這種分群方式，但我們還是繼續吧。

### 練習－建立模型

1. 匯入 `KMeans` 並開始分群流程。

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    這裡有幾個部分值得說明。

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### 肘部法

先前你推測，既然目標是分出 3 種歌曲類型，就應該選擇 3 個群集。但真的是這樣嗎？

1. 使用「肘部法」確認一下。

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    使用你在前一個步驟建立的 `wcss` 變數來建立圖表，找出肘部的「彎折處」，這代表最佳的群集數量。或許它 <strong>確實</strong> 3!

    ![elbow method](../../../../translated_images/zh-TW/elbow.72676169eed744ff.webp)

## 練習－顯示群集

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

    這個模型的準確度不太好，而群集的形狀能讓你看出原因。 

    ![clusters](../../../../translated_images/zh-TW/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/zh-TW/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## 變異

變異的定義是「與平均值之差的平方之平均值」 [(來源)](https://www.mathsisfun.com/data/standard-deviation.html)。在這個分群問題中，它指的是資料集中的數值與平均值相差太大。 

✅ 現在正是思考如何修正這個問題的好時機。再調整一下資料？使用不同欄位？改用其他演算法？提示：試著 [縮放資料](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) 以進行正規化，並測試其他欄位。

> 試試這個「[變異計算器](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)」，進一步了解這個概念。

---

## 🚀挑戰

花點時間研究這個筆記本，調整參數。你能透過進一步清理資料來提升模型的準確度嗎， (例如移除離群值)？你可以使用權重，讓特定資料樣本有更大的權重。你還能做些什麼來建立更好的群集？

提示：試著縮放資料。筆記本中有一段註解掉的程式碼，會加入標準縮放，讓各資料欄位的範圍更接近。你會發現，雖然輪廓係數降低了，但肘部圖上的「彎折」變得較平滑。這是因為不縮放資料時，變異較小的資料會有更大的影響力。進一步閱讀這個問題的相關內容 [請見此處](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## 複習與自學

看看 K-Means 模擬器 [例如這個](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)。你可以使用這項工具將範例資料點及其質心視覺化。你可以調整資料的隨機性、群集數量和質心數量。這能幫助你了解資料如何分群嗎？

另外，也可以看看 [這份 K-Means 講義](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) ，由史丹佛大學提供。

## 作業

[嘗試不同的分群方法](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->