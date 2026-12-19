# K-Means clustering

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/29)

For dis lesson, you go learn how to create clusters wit Scikit-learn and the Nigerian music dataset wey you import before. We go cover di basics of K-Means for clustering. Remember say, as you learn for di lesson before, plenty ways dey to work wit clusters, and di method wey you go use depend on your data. We go try K-Means because na di most common clustering technique. Make we start!

Terms wey you go learn about:

- Silhouette scoring
- Elbow method
- Inertia
- Variance

## Introduction

[K-Means Clustering](https://wikipedia.org/wiki/K-means_clustering) na method wey come from signal processing. Dem dey use am to divide and split groups of data into 'k' clusters by using different observations. Each observation dey help group one datapoint wit di nearest 'mean', or di center point of one cluster.

You fit show di clusters as [Voronoi diagrams](https://wikipedia.org/wiki/Voronoi_diagram), wey get one point (or 'seed') and di region wey match am. 

![voronoi diagram](../../../../translated_images/pcm/voronoi.1dc1613fb0439b95.webp)

> infographic by [Jen Looper](https://twitter.com/jenlooper)

Di K-Means clustering process [dey happen for three steps](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Di algorithm dey choose k number of center points by sampling from di dataset. After dat, e dey repeat dis process:
    1. E dey assign each sample to di nearest centroid.
    2. E dey create new centroids by finding di mean value of all di samples wey dem assign to di old centroids.
    3. Den, e dey calculate di difference between di new and old centroids and repeat am until di centroids don stabilize.

One wahala wit using K-Means na say you go need to set 'k', wey be di number of centroids. Luckily, di 'elbow method' dey help estimate one good starting value for 'k'. You go try am soon.

## Wetin you need before you start

For dis lesson, you go work wit di [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) file wey get di data import and di first cleaning wey you do for di last lesson.

## Exercise - preparation

First, check di songs data again.

1. Create one boxplot, call `boxplot()` for each column:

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

    Dis data get small noise: if you look at each column as boxplot, you go see outliers.

    ![outliers](../../../../translated_images/pcm/boxplots.8228c29dabd0f292.webp)

You fit go through di dataset and remove dese outliers, but dat go make di data too small.

1. For now, choose di columns wey you go use for your clustering exercise. Pick di ones wey get similar ranges and encode di `artist_top_genre` column as numeric data:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Now you need to choose how many clusters you wan target. You know say we separate 3 song genres from di dataset, so make we try 3:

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

You go see one array wey show di predicted clusters (0, 1,or 2) for each row of di dataframe.

1. Use dis array to calculate one 'silhouette score':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhouette score

Look for silhouette score wey dey closer to 1. Dis score dey range from -1 to 1, and if di score na 1, di cluster dey dense and well-separated from other clusters. Value wey near 0 mean say di clusters dey overlap, and samples dey very close to di decision boundary of di neighboring clusters. [(Source)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Our score na **.53**, so e dey right for di middle. Dis show say our data no really suit dis kind clustering, but make we continue.

### Exercise - build one model

1. Import `KMeans` and start di clustering process.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Some parts for here need explanation.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Elbow method

Before, you reason say since you target 3 song genres, you suppose choose 3 clusters. But na so e be?

1. Use di 'elbow method' to make sure.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Use di `wcss` variable wey you create for di step before to make one chart wey show where di 'bend' dey for di elbow, because e dey show di best number of clusters. Maybe e **na** 3!

    ![elbow method](../../../../translated_images/pcm/elbow.72676169eed744ff.webp)

## Exercise - show di clusters

1. Try di process again, dis time set three clusters, and show di clusters as scatterplot:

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

1. Check how accurate di model be:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Dis model no too accurate, and di shape of di clusters go give you clue why. 

    ![clusters](../../../../translated_images/pcm/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/pcm/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Variance

Dem define variance as "di average of di squared differences from di Mean" [(Source)](https://www.mathsisfun.com/data/standard-deviation.html). For dis clustering problem, e mean say di numbers for our dataset dey move too far from di mean. 

✅ Na good time to think about all di ways wey you fit fix dis issue. Adjust di data small more? Use different columns? Use another algorithm? Hint: Try [to scale your data](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) to normalize am and test other columns.

> Try dis '[variance calculator](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' to understand di idea small more.

---

## 🚀Challenge

Spend some time wit dis notebook and adjust di parameters. You fit improve di model accuracy if you clean di data more (for example, by removing outliers)? You fit use weights to give some data samples more importance. Wetin else you fit do to create better clusters?

Hint: Try to scale your data. Notebook get commented code wey add standard scaling so di data columns go get more similar ranges. You go notice say even though di silhouette score go down, di 'kink' for di elbow graph go smooth out. Na because if you leave di data unscaled, data wey get less variance go carry more weight. Read small more about dis problem [here](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz after lesson](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Review & Self Study

Check one K-Means Simulator [like dis one](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). You fit use dis tool to show sample data points and find their centroids. You fit edit di data randomness, number of clusters, and number of centroids. E help you understand how dem fit group di data?

Also, check [dis handout about K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) from Stanford.

## Assignment

[Try different clustering methods](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->