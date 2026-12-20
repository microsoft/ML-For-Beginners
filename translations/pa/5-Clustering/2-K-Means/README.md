# K-Means ਕਲੱਸਟਰਿੰਗ

## [ਲੈਕਚਰ ਤੋਂ ਪਹਿਲਾਂ ਦੀ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/29)

ਇਸ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਸਿੱਖੋਗੇ ਕਿ Scikit-learn ਅਤੇ ਪਹਿਲਾਂ ਆਯਾਤ ਕੀਤੇ ਨਾਈਜੀਰੀਆਈ ਸੰਗੀਤ ਡੇਟਾਸੈੱਟ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕਲੱਸਟਰ ਕਿਵੇਂ ਬਣਾਉਣੇ ਹਨ। ਅਸੀਂ ਕਲੱਸਟਰਿੰਗ ਲਈ K-Means ਦੀਆਂ ਬੁਨਿਆਦੀ ਗੱਲਾਂ ਸਿੱਖਾਂਗੇ। ਧਿਆਨ ਰੱਖੋ ਕਿ ਜਿਵੇਂ ਤੁਸੀਂ ਪਿਛਲੇ ਪਾਠ ਵਿੱਚ ਸਿੱਖਿਆ ਸੀ, ਕਲੱਸਟਰਾਂ ਨਾਲ ਕੰਮ ਕਰਨ ਦੇ ਕਈ ਤਰੀਕੇ ਹਨ ਅਤੇ ਤੁਹਾਡੇ ਵੱਲੋਂ ਵਰਤਿਆ ਜਾਣ ਵਾਲਾ ਤਰੀਕਾ ਤੁਹਾਡੇ ਡੇਟਾ 'ਤੇ ਨਿਰਭਰ ਕਰਦਾ ਹੈ। ਅਸੀਂ K-Means ਅਜ਼ਮਾਵਾਂਗੇ, ਕਿਉਂਕਿ ਇਹ ਸਭ ਤੋਂ ਆਮ ਕਲੱਸਟਰਿੰਗ ਤਕਨੀਕ ਹੈ। ਆਓ ਸ਼ੁਰੂ ਕਰੀਏ!

ਤੁਸੀਂ ਇਹ ਸ਼ਬਦ ਸਿੱਖੋਗੇ:

- ਸਿਲੂਐਟ ਸਕੋਰਿੰਗ
- ਐਲਬੋ ਵਿਧੀ
- ਇਨਰਸ਼ੀਆ
- ਵੈਰੀਅੰਸ

## ਜਾਣ-ਪਛਾਣ

[K-Means ਕਲੱਸਟਰਿੰਗ](https://wikipedia.org/wiki/K-means_clustering) ਸਿਗਨਲ ਪ੍ਰੋਸੈਸਿੰਗ ਦੇ ਖੇਤਰ ਤੋਂ ਲਿਆ ਗਿਆ ਇੱਕ ਤਰੀਕਾ ਹੈ। ਇਸਦੀ ਵਰਤੋਂ ਨਿਰੀਖਣਾਂ ਦੀ ਲੜੀ ਰਾਹੀਂ ਡੇਟਾ ਦੇ ਸਮੂਹਾਂ ਨੂੰ 'k' ਕਲੱਸਟਰਾਂ ਵਿੱਚ ਵੰਡਣ ਅਤੇ ਭਾਗ ਕਰਨ ਲਈ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਹਰ ਨਿਰੀਖਣ ਕਿਸੇ ਦਿੱਤੇ ਡੇਟਾ ਪੁਆਇੰਟ ਨੂੰ ਉਸਦੇ ਸਭ ਤੋਂ ਨੇੜਲੇ 'ਮੀਨ' ਜਾਂ ਕਲੱਸਟਰ ਦੇ ਕੇਂਦਰ ਬਿੰਦੂ ਦੇ ਨੇੜੇ ਵਾਲੇ ਸਮੂਹ ਵਿੱਚ ਰੱਖਣ ਵਿੱਚ ਮਦਦ ਕਰਦਾ ਹੈ।

ਕਲੱਸਟਰਾਂ ਨੂੰ ਇਸ ਤਰ੍ਹਾਂ ਦ੍ਰਿਸ਼ਮਾਨ ਕੀਤਾ ਜਾ ਸਕਦਾ ਹੈ [ਵੋਰੋਨੋਈ ਡਾਇਗ੍ਰਾਮਾਂ](https://wikipedia.org/wiki/Voronoi_diagram)ਦੇ ਰੂਪ ਵਿੱਚ, ਜਿਨ੍ਹਾਂ ਵਿੱਚ ਇੱਕ ਬਿੰਦੂ (ਜਾਂ 'ਬੀਜ') ਅਤੇ ਉਸਦਾ ਸੰਬੰਧਿਤ ਖੇਤਰ ਸ਼ਾਮਲ ਹੁੰਦਾ ਹੈ। 

![ਵੋਰੋਨੋਈ ਡਾਇਗ੍ਰਾਮ](../../../../translated_images/pa/voronoi.1dc1613fb0439b95.webp)

> ਇਨਫੋਗ੍ਰਾਫਿਕ [Jen Looper ਵੱਲੋਂ](https://twitter.com/jenlooper)

K-Means ਕਲੱਸਟਰਿੰਗ ਦੀ ਪ੍ਰਕਿਰਿਆ [ਤਿੰਨ ਕਦਮਾਂ ਵਿੱਚ ਪੂਰੀ ਹੁੰਦੀ ਹੈ](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. ਐਲਗੋਰਿਦਮ ਡੇਟਾਸੈੱਟ ਵਿੱਚੋਂ ਨਮੂਨੇ ਲੈ ਕੇ k ਗਿਣਤੀ ਦੇ ਕੇਂਦਰੀ ਬਿੰਦੂ ਚੁਣਦਾ ਹੈ। ਇਸ ਤੋਂ ਬਾਅਦ, ਇਹ ਦੁਹਰਾਉਂਦਾ ਹੈ:
    1. ਇਹ ਹਰ ਨਮੂਨੇ ਨੂੰ ਸਭ ਤੋਂ ਨੇੜਲੇ ਸੈਂਟਰੋਇਡ ਨਾਲ ਜੋੜਦਾ ਹੈ।
    2. ਇਹ ਪਿਛਲੇ ਸੈਂਟਰੋਇਡਾਂ ਨੂੰ ਦਿੱਤੇ ਗਏ ਸਾਰੇ ਨਮੂਨਿਆਂ ਦੇ ਔਸਤ ਮੁੱਲ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਨਵੇਂ ਸੈਂਟਰੋਇਡ ਬਣਾਉਂਦਾ ਹੈ।
    3. ਫਿਰ, ਇਹ ਨਵੇਂ ਅਤੇ ਪੁਰਾਣੇ ਸੈਂਟਰੋਇਡਾਂ ਵਿਚਕਾਰ ਫ਼ਰਕ ਕੱਢਦਾ ਹੈ ਅਤੇ ਸੈਂਟਰੋਇਡ ਸਥਿਰ ਹੋਣ ਤੱਕ ਇਹ ਪ੍ਰਕਿਰਿਆ ਦੁਹਰਾਉਂਦਾ ਹੈ।

K-Means ਦੀ ਵਰਤੋਂ ਕਰਨ ਦੀ ਇੱਕ ਕਮੀ ਇਹ ਹੈ ਕਿ ਤੁਹਾਨੂੰ 'k', ਯਾਨੀ ਸੈਂਟਰੋਇਡਾਂ ਦੀ ਗਿਣਤੀ, ਤੈਅ ਕਰਨੀ ਪਵੇਗੀ। ਖੁਸ਼ਕਿਸਮਤੀ ਨਾਲ, 'ਐਲਬੋ ਵਿਧੀ' 'k' ਲਈ ਇੱਕ ਵਧੀਆ ਸ਼ੁਰੂਆਤੀ ਮੁੱਲ ਦਾ ਅੰਦਾਜ਼ਾ ਲਗਾਉਣ ਵਿੱਚ ਮਦਦ ਕਰਦੀ ਹੈ। ਤੁਸੀਂ ਇਸਨੂੰ ਥੋੜ੍ਹੀ ਦੇਰ ਵਿੱਚ ਅਜ਼ਮਾਓਗੇ।

## ਪੂਰਵ-ਲੋੜ

ਇਸ ਪਾਠ ਵਿੱਚ ਤੁਸੀਂ ਇਸ [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) ਫ਼ਾਈਲ 'ਤੇ ਕੰਮ ਕਰੋਗੇ, ਜਿਸ ਵਿੱਚ ਡੇਟਾ ਆਯਾਤ ਅਤੇ ਪਿਛਲੇ ਪਾਠ ਵਿੱਚ ਕੀਤੀ ਮੁੱਢਲੀ ਸਫ਼ਾਈ ਸ਼ਾਮਲ ਹੈ।

## ਅਭਿਆਸ - ਤਿਆਰੀ

ਸ਼ੁਰੂਆਤ ਵਿੱਚ ਗੀਤਾਂ ਦੇ ਡੇਟਾ ਨੂੰ ਮੁੜ ਦੇਖੋ।

1. ਇੱਕ ਬਾਕਸਪਲਾਟ ਬਣਾਓ, ਹਰ ਕਾਲਮ ਲਈ `boxplot()` ਦੀ ਵਰਤੋਂ ਕਰਦੇ ਹੋਏ:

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

    ਇਸ ਡੇਟਾ ਵਿੱਚ ਕੁਝ ਸ਼ੋਰ ਹੈ: ਹਰ ਕਾਲਮ ਨੂੰ ਬਾਕਸਪਲਾਟ ਵਜੋਂ ਦੇਖਣ ਨਾਲ ਤੁਹਾਨੂੰ ਬਾਹਰੀ ਮੁੱਲ ਨਜ਼ਰ ਆਉਣਗੇ।

    ![outliers](../../../../translated_images/pa/boxplots.8228c29dabd0f292.webp)

ਤੁਸੀਂ ਡੇਟਾਸੈੱਟ ਵਿੱਚੋਂ ਇਹ ਬਾਹਰੀ ਮੁੱਲ ਹਟਾ ਸਕਦੇ ਹੋ, ਪਰ ਇਸ ਨਾਲ ਡੇਟਾ ਕਾਫ਼ੀ ਘੱਟ ਰਹਿ ਜਾਵੇਗਾ।

1. ਫ਼ਿਲਹਾਲ, ਚੁਣੋ ਕਿ ਕਲੱਸਟਰਿੰਗ ਅਭਿਆਸ ਲਈ ਕਿਹੜੇ ਕਾਲਮ ਵਰਤਣੇ ਹਨ। ਮਿਲਦੀਆਂ-ਜੁਲਦੀਆਂ ਰੇਂਜਾਂ ਵਾਲੇ ਕਾਲਮ ਚੁਣੋ ਅਤੇ `artist_top_genre` ਕਾਲਮ ਨੂੰ ਸੰਖਿਆਤਮਕ ਡੇਟਾ ਵਜੋਂ ਇਨਕੋਡ ਕਰੋ:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. ਹੁਣ ਤੁਹਾਨੂੰ ਚੁਣਨਾ ਹੈ ਕਿ ਕਿੰਨੇ ਕਲੱਸਟਰ ਬਣਾਉਣੇ ਹਨ। ਤੁਹਾਨੂੰ ਪਤਾ ਹੈ ਕਿ ਡੇਟਾਸੈੱਟ ਵਿੱਚੋਂ ਅਸੀਂ ਗੀਤਾਂ ਦੀਆਂ 3 ਸ਼ੈਲੀਆਂ ਵੱਖ ਕੀਤੀਆਂ ਸਨ, ਇਸ ਲਈ ਆਓ 3 ਅਜ਼ਮਾਈਏ:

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

ਤੁਹਾਨੂੰ ਅਨੁਮਾਨਿਤ ਕਲੱਸਟਰਾਂ ਦੀ ਇੱਕ ਐਰੇ ਛਪੀ ਹੋਈ ਦਿਸਦੀ ਹੈ (0, 1 ਜਾਂ 2) ਡੇਟਾਫ੍ਰੇਮ ਦੀ ਹਰ ਕਤਾਰ ਲਈ।

1. ਇਸ ਐਰੇ ਦੀ ਵਰਤੋਂ ਕਰਕੇ 'ਸਿਲੂਐਟ ਸਕੋਰ' ਦੀ ਗਣਨਾ ਕਰੋ:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## ਸਿਲੂਐਟ ਸਕੋਰ

1 ਦੇ ਨੇੜੇ ਸਿਲੂਐਟ ਸਕੋਰ ਲੱਭੋ। ਇਹ ਸਕੋਰ -1 ਤੋਂ 1 ਤੱਕ ਹੁੰਦਾ ਹੈ, ਅਤੇ ਜੇ ਸਕੋਰ 1 ਹੋਵੇ, ਤਾਂ ਕਲੱਸਟਰ ਸੰਘਣਾ ਅਤੇ ਹੋਰ ਕਲੱਸਟਰਾਂ ਤੋਂ ਚੰਗੀ ਤਰ੍ਹਾਂ ਵੱਖਰਾ ਹੁੰਦਾ ਹੈ। 0 ਦੇ ਨੇੜੇ ਮੁੱਲ ਉਹਨਾਂ ਓਵਰਲੈਪ ਕਰਦੇ ਕਲੱਸਟਰਾਂ ਨੂੰ ਦਰਸਾਉਂਦਾ ਹੈ ਜਿਨ੍ਹਾਂ ਦੇ ਨਮੂਨੇ ਗੁਆਂਢੀ ਕਲੱਸਟਰਾਂ ਦੀ ਫ਼ੈਸਲਾ-ਸੀਮਾ ਦੇ ਬਹੁਤ ਨੇੜੇ ਹੁੰਦੇ ਹਨ। [(ਸਰੋਤ)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

ਸਾਡਾ ਸਕੋਰ ਹੈ **.53**, ਇਸ ਲਈ ਇਹ ਬਿਲਕੁਲ ਵਿਚਕਾਰ ਹੈ। ਇਹ ਦਰਸਾਉਂਦਾ ਹੈ ਕਿ ਸਾਡਾ ਡੇਟਾ ਇਸ ਕਿਸਮ ਦੀ ਕਲੱਸਟਰਿੰਗ ਲਈ ਖ਼ਾਸ ਤੌਰ 'ਤੇ ਢੁੱਕਵਾਂ ਨਹੀਂ ਹੈ, ਪਰ ਆਓ ਅੱਗੇ ਵਧੀਏ।

### ਅਭਿਆਸ - ਮਾਡਲ ਬਣਾਓ

1. ਆਯਾਤ ਕਰੋ `KMeans` ਅਤੇ ਕਲੱਸਟਰਿੰਗ ਦੀ ਪ੍ਰਕਿਰਿਆ ਸ਼ੁਰੂ ਕਰੋ।

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    ਇੱਥੇ ਕੁਝ ਹਿੱਸੇ ਹਨ ਜਿਨ੍ਹਾਂ ਬਾਰੇ ਸਮਝਾਉਣਾ ਲਾਜ਼ਮੀ ਹੈ।

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### ਐਲਬੋ ਵਿਧੀ

ਪਹਿਲਾਂ, ਤੁਸੀਂ ਅੰਦਾਜ਼ਾ ਲਾਇਆ ਸੀ ਕਿ ਕਿਉਂਕਿ ਤੁਸੀਂ ਗੀਤਾਂ ਦੀਆਂ 3 ਸ਼ੈਲੀਆਂ ਨੂੰ ਨਿਸ਼ਾਨਾ ਬਣਾਇਆ ਹੈ, ਇਸ ਲਈ ਤੁਹਾਨੂੰ 3 ਕਲੱਸਟਰ ਚੁਣਨੇ ਚਾਹੀਦੇ ਹਨ। ਪਰ ਕੀ ਇਹ ਸਹੀ ਹੈ?

1. 'ਐਲਬੋ ਵਿਧੀ' ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਪੱਕਾ ਕਰੋ।

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    ਪਿਛਲੇ ਕਦਮ ਵਿੱਚ ਬਣਾਏ `wcss` ਵੇਰੀਏਬਲ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਇੱਕ ਚਾਰਟ ਬਣਾਓ, ਜੋ ਦਿਖਾਏ ਕਿ ਐਲਬੋ ਵਿੱਚ 'ਮੋੜ' ਕਿੱਥੇ ਹੈ; ਇਹ ਕਲੱਸਟਰਾਂ ਦੀ ਸਰਵੋਤਮ ਗਿਣਤੀ ਦਰਸਾਉਂਦਾ ਹੈ। ਸ਼ਾਇਦ ਇਹ **ਹੈ** 3!

    ![elbow method](../../../../translated_images/pa/elbow.72676169eed744ff.webp)

## ਅਭਿਆਸ - ਕਲੱਸਟਰ ਦਿਖਾਓ

1. ਇਸ ਵਾਰ ਤਿੰਨ ਕਲੱਸਟਰ ਸੈੱਟ ਕਰਕੇ ਪ੍ਰਕਿਰਿਆ ਮੁੜ ਅਜ਼ਮਾਓ ਅਤੇ ਕਲੱਸਟਰਾਂ ਨੂੰ ਸਕੈਟਰਪਲਾਟ ਵਜੋਂ ਦਿਖਾਓ:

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

1. ਮਾਡਲ ਦੀ ਸ਼ੁੱਧਤਾ ਜਾਂਚੋ:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    ਇਸ ਮਾਡਲ ਦੀ ਸ਼ੁੱਧਤਾ ਬਹੁਤ ਚੰਗੀ ਨਹੀਂ ਹੈ, ਅਤੇ ਕਲੱਸਟਰਾਂ ਦੀ ਬਣਤਰ ਤੁਹਾਨੂੰ ਇਸਦਾ ਕਾਰਨ ਸਮਝਾਉਂਦੀ ਹੈ। 

    ![clusters](../../../../translated_images/pa/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/pa/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## ਵੈਰੀਅੰਸ

ਵੈਰੀਅੰਸ ਦੀ ਪਰਿਭਾਸ਼ਾ "ਔਸਤ ਤੋਂ ਵਰਗ ਕੀਤੇ ਅੰਤਰਾਂ ਦੀ ਔਸਤ" ਵਜੋਂ ਦਿੱਤੀ ਜਾਂਦੀ ਹੈ [(ਸਰੋਤ)](https://www.mathsisfun.com/data/standard-deviation.html)। ਇਸ ਕਲੱਸਟਰਿੰਗ ਸਮੱਸਿਆ ਦੇ ਸੰਦਰਭ ਵਿੱਚ, ਇਸਦਾ ਮਤਲਬ ਹੈ ਕਿ ਸਾਡੇ ਡੇਟਾਸੈੱਟ ਦੇ ਅੰਕ ਔਸਤ ਤੋਂ ਕੁਝ ਜ਼ਿਆਦਾ ਹੀ ਦੂਰ ਫੈਲੇ ਹੋਏ ਹਨ। 

✅ ਇਹ ਸੋਚਣ ਦਾ ਵਧੀਆ ਸਮਾਂ ਹੈ ਕਿ ਤੁਸੀਂ ਇਸ ਸਮੱਸਿਆ ਨੂੰ ਕਿਹੜੇ-ਕਿਹੜੇ ਤਰੀਕਿਆਂ ਨਾਲ ਠੀਕ ਕਰ ਸਕਦੇ ਹੋ। ਕੀ ਡੇਟਾ ਨੂੰ ਹੋਰ ਥੋੜ੍ਹਾ ਬਦਲਿਆ ਜਾ ਸਕਦਾ ਹੈ? ਵੱਖਰੇ ਕਾਲਮ ਵਰਤੇ ਜਾ ਸਕਦੇ ਹਨ? ਕੋਈ ਹੋਰ ਐਲਗੋਰਿਦਮ ਵਰਤਿਆ ਜਾ ਸਕਦਾ ਹੈ? ਇਸ਼ਾਰਾ: ਕੋਸ਼ਿਸ਼ ਕਰੋ [ਆਪਣੇ ਡੇਟਾ ਨੂੰ ਸਕੇਲ ਕਰਨ ਦੀ](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) ਤਾਂ ਜੋ ਇਸਨੂੰ ਨਾਰਮਲਾਈਜ਼ ਕੀਤਾ ਜਾ ਸਕੇ ਅਤੇ ਹੋਰ ਕਾਲਮ ਅਜ਼ਮਾਏ ਜਾ ਸਕਣ।

> ਇਸ ਧਾਰਨਾ ਨੂੰ ਹੋਰ ਚੰਗੀ ਤਰ੍ਹਾਂ ਸਮਝਣ ਲਈ ਇਹ '[ਵੈਰੀਅੰਸ ਕੈਲਕੁਲੇਟਰ](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' ਅਜ਼ਮਾਓ।

---

## 🚀ਚੁਣੌਤੀ

ਇਸ ਨੋਟਬੁੱਕ ਨਾਲ ਕੁਝ ਸਮਾਂ ਬਿਤਾਓ ਅਤੇ ਪੈਰਾਮੀਟਰਾਂ ਵਿੱਚ ਬਦਲਾਅ ਕਰੋ। ਕੀ ਤੁਸੀਂ ਡੇਟਾ ਨੂੰ ਹੋਰ ਸਾਫ਼ ਕਰਕੇ ਮਾਡਲ ਦੀ ਸ਼ੁੱਧਤਾ ਸੁਧਾਰ ਸਕਦੇ ਹੋ (ਉਦਾਹਰਨ ਲਈ, ਬਾਹਰੀ ਮੁੱਲ ਹਟਾ ਕੇ)? ਤੁਸੀਂ ਖ਼ਾਸ ਡੇਟਾ ਨਮੂਨਿਆਂ ਨੂੰ ਵੱਧ ਭਾਰ ਦੇਣ ਲਈ ਵਜ਼ਨ ਵਰਤ ਸਕਦੇ ਹੋ। ਬਿਹਤਰ ਕਲੱਸਟਰ ਬਣਾਉਣ ਲਈ ਹੋਰ ਕੀ ਕੀਤਾ ਜਾ ਸਕਦਾ ਹੈ?

ਇਸ਼ਾਰਾ: ਆਪਣੇ ਡੇਟਾ ਨੂੰ ਸਕੇਲ ਕਰਨ ਦੀ ਕੋਸ਼ਿਸ਼ ਕਰੋ। ਨੋਟਬੁੱਕ ਵਿੱਚ ਟਿੱਪਣੀ ਵਜੋਂ ਦਿੱਤਾ ਕੋਡ ਮਿਆਰੀ ਸਕੇਲਿੰਗ ਜੋੜਦਾ ਹੈ, ਤਾਂ ਜੋ ਡੇਟਾ ਕਾਲਮਾਂ ਦੀਆਂ ਰੇਂਜਾਂ ਇੱਕ-ਦੂਜੇ ਨਾਲ ਵਧੇਰੇ ਮਿਲਦੀਆਂ-ਜੁਲਦੀਆਂ ਹੋਣ। ਤੁਸੀਂ ਦੇਖੋਗੇ ਕਿ ਸਿਲੂਐਟ ਸਕੋਰ ਘਟ ਜਾਂਦਾ ਹੈ, ਪਰ ਐਲਬੋ ਗ੍ਰਾਫ਼ ਦਾ 'ਮੋੜ' ਮੁਲਾਇਮ ਹੋ ਜਾਂਦਾ ਹੈ। ਅਜਿਹਾ ਇਸ ਲਈ ਹੈ ਕਿਉਂਕਿ ਡੇਟਾ ਨੂੰ ਬਿਨਾਂ ਸਕੇਲ ਕੀਤੇ ਛੱਡਣ ਨਾਲ ਘੱਟ ਵੈਰੀਅੰਸ ਵਾਲੇ ਡੇਟਾ ਨੂੰ ਵੱਧ ਭਾਰ ਮਿਲਦਾ ਹੈ। ਇਸ ਸਮੱਸਿਆ ਬਾਰੇ ਹੋਰ ਪੜ੍ਹੋ [ਇੱਥੇ](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [ਲੈਕਚਰ ਤੋਂ ਬਾਅਦ ਦੀ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## ਸਮੀਖਿਆ ਅਤੇ ਸਵੈ-ਅਧਿਐਨ

K-Means Simulator 'ਤੇ ਇੱਕ ਨਜ਼ਰ ਮਾਰੋ [ਜਿਵੇਂ ਕਿ ਇਹ ਵਾਲਾ](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/)। ਤੁਸੀਂ ਇਸ ਸਾਧਨ ਦੀ ਵਰਤੋਂ ਨਮੂਨਾ ਡੇਟਾ ਪੁਆਇੰਟਾਂ ਨੂੰ ਦ੍ਰਿਸ਼ਮਾਨ ਕਰਨ ਅਤੇ ਉਨ੍ਹਾਂ ਦੇ ਸੈਂਟਰੋਇਡ ਨਿਰਧਾਰਤ ਕਰਨ ਲਈ ਕਰ ਸਕਦੇ ਹੋ। ਤੁਸੀਂ ਡੇਟਾ ਦੀ ਬੇਤਰਤੀਬੀ, ਕਲੱਸਟਰਾਂ ਦੀ ਗਿਣਤੀ ਅਤੇ ਸੈਂਟਰੋਇਡਾਂ ਦੀ ਗਿਣਤੀ ਬਦਲ ਸਕਦੇ ਹੋ। ਕੀ ਇਸ ਨਾਲ ਤੁਹਾਨੂੰ ਇਹ ਸਮਝਣ ਵਿੱਚ ਮਦਦ ਮਿਲਦੀ ਹੈ ਕਿ ਡੇਟਾ ਨੂੰ ਕਿਵੇਂ ਸਮੂਹਬੱਧ ਕੀਤਾ ਜਾ ਸਕਦਾ ਹੈ?

ਇਸ ਤੋਂ ਇਲਾਵਾ, ਦੇਖੋ [K-Means ਬਾਰੇ ਇਹ ਹੈਂਡਆਉਟ](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanford ਵੱਲੋਂ।

## ਅਸਾਈਨਮੈਂਟ

[ਵੱਖ-ਵੱਖ ਕਲੱਸਟਰਿੰਗ ਵਿਧੀਆਂ ਅਜ਼ਮਾਓ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->