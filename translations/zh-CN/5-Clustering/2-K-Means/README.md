# K&#45;Means 聚类

## [课前测验](https://ff-quizzes.netlify.app/en/ml/quiz/29)

在本课中，你将学习如何使用 Scikit&#45;learn 和之前导入的尼日利亚音乐数据集创建簇。我们将介绍 K&#45;Means 聚类的基础知识。请记住，正如你在前一课中学到的，处理聚类的方法有很多，具体使用哪种方法取决于你的数据。我们将尝试使用 K&#45;Means，因为它是最常见的聚类技术。让我们开始吧!

你将学习以下术语：

- 轮廓系数评分
- 肘部法
- 惯性
- 方差

## 简介

[K&#45;Means 聚类](https://wikipedia.org/wiki/K-means_clustering) 是一种源自信号处理领域的方法。它使用一系列观测值，将数据组划分为“k”个簇。每个观测值都会将给定的数据点归入距离最近的“均值”（即簇的中心点）最近的组中。

这些簇可以通过以下图形进行可视化： [沃罗诺伊图](https://wikipedia.org/wiki/Voronoi_diagram)，其中包含一个点 (或“种子”) 及其对应的区域。 

![沃罗诺伊图](../../../../translated_images/zh-CN/voronoi.1dc1613fb0439b95.webp)

> 信息图作者： [Jen Looper](https://twitter.com/jenlooper)

K&#45;Means 聚类过程 [分为三个步骤执行](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. 算法通过从数据集中采样来选取 k 个中心点。之后，它会循环执行以下操作：
    1. 将每个样本分配给最近的质心。
    2. 通过计算分配给先前质心的所有样本的均值，创建新的质心。
    3. 然后，计算新旧质心之间的差异，并重复此过程，直到质心稳定下来。

使用 K&#45;Means 的一个缺点是，你需要确定“k”，也就是质心的数量。幸运的是，“肘部法”可以帮助估算一个合适的“k”初始值。你马上就会尝试使用它。

## 先决条件

在本课中，你将使用 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) 文件，其中包含数据导入以及你在上一课中进行的初步清理。

## 练习 &#45; 准备工作

首先，再看一遍歌曲数据。

1. 创建箱线图，并对每一列调用 `boxplot()` ：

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

    这些数据有些嘈杂：将每一列绘制成箱线图后，你可以看到异常值。

    ![outliers](../../../../translated_images/zh-CN/boxplots.8228c29dabd0f292.webp)

你可以遍历整个数据集并移除这些异常值，但这样会让数据变得相当少。

1. 现在，选择用于聚类练习的列。选择取值范围相近的列，并将 `artist_top_genre` 列编码为数值数据：

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. 现在你需要确定要聚成多少个簇。你知道我们从数据集中划分出了 3 种歌曲流派，所以试试 3 个簇：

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

你会看到打印出一个数组，其中包含预测的簇 (0、1 或 2) ，对应数据框中的每一行。

1. 使用这个数组计算“轮廓系数”：

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## 轮廓系数

轮廓系数越接近 1 越好。该分数的取值范围为 &#45;1 到 1。如果分数为 1，说明簇很密集，并且与其他簇分隔得很好。接近 0 的值表示簇之间存在重叠，样本与相邻簇的决策边界非常接近。 [(来源)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

我们的分数是 **.53**, &#42;&#42;&#46;53&#42;&#42;，正好处于中间位置。这表明我们的数据并不特别适合这种聚类方式，但我们还是继续吧。

### 练习 &#45; 构建模型

1. 导入 `KMeans` 并开始聚类过程。

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    这里有几个部分值得解释一下。

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### 肘部法

之前你推断，由于目标是 3 种歌曲流派，因此应该选择 3 个簇。但事实真的如此吗？

1. 使用“肘部法”来确认。

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    使用你在上一步中构建的 `wcss` 变量创建一张图表，显示肘部的“弯折”位置，该位置表示最佳簇数量。也许它 <strong>是</strong> 3!

    ![elbow method](../../../../translated_images/zh-CN/elbow.72676169eed744ff.webp)

## 练习 &#45; 显示簇

1. 再次尝试这个过程，这次设置三个簇，并用散点图显示这些簇：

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

1. 检查模型的准确率：

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    这个模型的准确率不太理想，簇的形状也能让你看出原因。 

    ![clusters](../../../../translated_images/zh-CN/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/zh-CN/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## 方差

方差的定义是“与均值之差的平方的平均值” [(来源)](https://www.mathsisfun.com/data/standard-deviation.html)。在这个聚类问题中，它指的是数据集中的数值与均值之间的偏离程度有些过大。 

✅ 现在正是思考如何解决这个问题的好时机。再调整一下数据？使用不同的列？换一种算法？提示：试试 [缩放数据](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) 来对数据进行归一化，并测试其他列。

> 试试这个“[方差计算器](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)”，进一步理解这个概念。

---

## 🚀挑战

花些时间研究这个笔记本，调整参数。通过进一步清理数据，你能提高模型的准确率吗 (例如，移除异常值)？你可以使用权重来提高某些数据样本的权重。还可以做些什么来创建更好的簇？

提示：试着缩放数据。笔记本中有一段注释掉的代码，可以添加标准缩放，使各数据列的取值范围更接近。你会发现，虽然轮廓系数会下降，但肘部图中的“拐点”会变得平缓。这是因为不对数据进行缩放，会让方差较小的数据占据更大的权重。你可以在这里 [进一步了解](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [课后测验](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## 复习与自学

看看 K&#45;Means 模拟器 [比如这个](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)。你可以使用此工具将样本数据点可视化并确定其质心。你可以调整数据的随机性、簇的数量以及质心的数量。这有助于你理解如何对数据进行分组吗？

另外，也可以看看 [这份关于 K&#45;Means 的讲义](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) ，来自斯坦福大学。

## 作业

[尝试不同的聚类方法](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->