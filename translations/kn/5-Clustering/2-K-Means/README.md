# K-Means ಕ್ಲಸ್ಟರಿಂಗ್

## [ಪಾಠಪೂರ್ವ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/29)

ಈ ಪಾಠದಲ್ಲಿ, ನೀವು Scikit-learn ಮತ್ತು ಮೊದಲು ಆಮದು ಮಾಡಿಕೊಂಡ ನೈಜೀರಿಯನ್ ಸಂಗೀತ ಡೇಟಾಸೆಟ್ ಬಳಸಿ ಕ್ಲಸ್ಟರ್‌ಗಳನ್ನು ಹೇಗೆ ರಚಿಸುವುದು ಎಂದು ಕಲಿಯುವಿರಿ. ಕ್ಲಸ್ಟರಿಂಗ್‌ಗಾಗಿ K-Means‌ನ ಮೂಲಭೂತ ಅಂಶಗಳನ್ನು ನಾವು ತಿಳಿದುಕೊಳ್ಳುತ್ತೇವೆ. ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ನೀವು ಕಲಿತಂತೆ, ಕ್ಲಸ್ಟರ್‌ಗಳೊಂದಿಗೆ ಕೆಲಸ ಮಾಡಲು ಹಲವು ಮಾರ್ಗಗಳಿವೆ ಮತ್ತು ನೀವು ಬಳಸುವ ವಿಧಾನವು ನಿಮ್ಮ ಡೇಟಾವನ್ನು ಅವಲಂಬಿಸಿರುತ್ತದೆ ಎಂಬುದನ್ನು ನೆನಪಿನಲ್ಲಿಡಿ. K-Means ಅತ್ಯಂತ ಸಾಮಾನ್ಯ ಕ್ಲಸ್ಟರಿಂಗ್ ತಂತ್ರವಾಗಿರುವುದರಿಂದ ಅದನ್ನು ಪ್ರಯತ್ನಿಸುತ್ತೇವೆ. ಪ್ರಾರಂಭಿಸೋಣ!

ನೀವು ಕಲಿಯಲಿರುವ ಪದಗಳು:

- ಸಿಲೂಯೆಟ್ ಸ್ಕೋರಿಂಗ್
- ಎಲ್ಬೋ ವಿಧಾನ
- ಇನರ್ಷಿಯಾ
- ವ್ಯತ್ಯಾಸ

## ಪರಿಚಯ

[K-Means ಕ್ಲಸ್ಟರಿಂಗ್](https://wikipedia.org/wiki/K-means_clustering) ಸಿಗ್ನಲ್ ಪ್ರೊಸೆಸಿಂಗ್ ಕ್ಷೇತ್ರದಿಂದ ರೂಪುಗೊಂಡ ವಿಧಾನವಾಗಿದೆ. ಸರಣಿ ವೀಕ್ಷಣೆಗಳನ್ನು ಬಳಸಿ ಡೇಟಾದ ಗುಂಪುಗಳನ್ನು 'k' ಕ್ಲಸ್ಟರ್‌ಗಳಾಗಿ ವಿಂಗಡಿಸಲು ಮತ್ತು ವಿಭಜಿಸಲು ಇದನ್ನು ಬಳಸಲಾಗುತ್ತದೆ. ಪ್ರತಿಯೊಂದು ವೀಕ್ಷಣೆಯು ನಿರ್ದಿಷ್ಟ ಡೇಟಾ ಬಿಂದುವನ್ನು ಅದರ ಸಮೀಪದ 'ಸರಾಸರಿ'ಗೆ, ಅಂದರೆ ಕ್ಲಸ್ಟರ್‌ನ ಕೇಂದ್ರಬಿಂದುವಿಗೆ, ಹತ್ತಿರವಿರುವಂತೆ ಗುಂಪು ಮಾಡಲು ನೆರವಾಗುತ್ತದೆ.

ಕ್ಲಸ್ಟರ್‌ಗಳನ್ನು ಹೀಗೆ ದೃಶ್ಯೀಕರಿಸಬಹುದು [ವೊರೊನೊಯ್ ರೇಖಾಚಿತ್ರಗಳು](https://wikipedia.org/wiki/Voronoi_diagram), ಇವುಗಳಲ್ಲಿ ಒಂದು ಬಿಂದು (ಅಥವಾ 'ಬೀಜ') ಮತ್ತು ಅದಕ್ಕೆ ಅನುಗುಣವಾದ ಪ್ರದೇಶ ಸೇರಿವೆ. 

![ವೊರೊನೊಯ್ ರೇಖಾಚಿತ್ರ](../../../../translated_images/kn/voronoi.1dc1613fb0439b95.webp)

> ಇನ್ಫೋಗ್ರಾಫಿಕ್: [Jen Looper](https://twitter.com/jenlooper)

K-Means ಕ್ಲಸ್ಟರಿಂಗ್ ಪ್ರಕ್ರಿಯೆ [ಮೂರು ಹಂತಗಳಲ್ಲಿ ನಡೆಯುತ್ತದೆ](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. ಅಲ್ಗಾರಿದಮ್ ಡೇಟಾಸೆಟ್‌ನಿಂದ ಮಾದರಿಗಳನ್ನು ಆಯ್ಕೆ ಮಾಡುವ ಮೂಲಕ k ಸಂಖ್ಯೆಯ ಕೇಂದ್ರಬಿಂದುಗಳನ್ನು ಆಯ್ಕೆಮಾಡುತ್ತದೆ. ಇದರ ನಂತರ, ಇದು ಪುನರಾವರ್ತಿಸುತ್ತದೆ:
    1. ಇದು ಪ್ರತಿಯೊಂದು ಮಾದರಿಯನ್ನು ಅತ್ಯಂತ ಸಮೀಪದ ಸೆಂಟ್ರಾಯ್ಡ್‌ಗೆ ನಿಯೋಜಿಸುತ್ತದೆ.
    2. ಹಿಂದಿನ ಸೆಂಟ್ರಾಯ್ಡ್‌ಗಳಿಗೆ ನಿಯೋಜಿಸಲಾದ ಎಲ್ಲ ಮಾದರಿಗಳ ಸರಾಸರಿ ಮೌಲ್ಯವನ್ನು ತೆಗೆದುಕೊಂಡು ಹೊಸ ಸೆಂಟ್ರಾಯ್ಡ್‌ಗಳನ್ನು ರಚಿಸುತ್ತದೆ.
    3. ನಂತರ, ಇದು ಹೊಸ ಮತ್ತು ಹಳೆಯ ಸೆಂಟ್ರಾಯ್ಡ್‌ಗಳ ನಡುವಿನ ವ್ಯತ್ಯಾಸವನ್ನು ಲೆಕ್ಕಹಾಕಿ, ಸೆಂಟ್ರಾಯ್ಡ್‌ಗಳು ಸ್ಥಿರವಾಗುವವರೆಗೆ ಪುನರಾವರ್ತಿಸುತ್ತದೆ.

K-Means ಬಳಸುವುದರ ಒಂದು ಮಿತಿಯೆಂದರೆ, ನೀವು 'k' ಅನ್ನು, ಅಂದರೆ ಸೆಂಟ್ರಾಯ್ಡ್‌ಗಳ ಸಂಖ್ಯೆಯನ್ನು ನಿರ್ಧರಿಸಬೇಕಾಗುತ್ತದೆ. ಅದೃಷ್ಟವಶಾತ್, 'ಎಲ್ಬೋ ವಿಧಾನ'ವು 'k'ಗೆ ಉತ್ತಮ ಆರಂಭಿಕ ಮೌಲ್ಯವನ್ನು ಅಂದಾಜಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ. ಇದನ್ನು ನೀವು ಇನ್ನೇನು ಸ್ವಲ್ಪ ಹೊತ್ತಿನಲ್ಲಿ ಪ್ರಯತ್ನಿಸುವಿರಿ.

## ಪೂರ್ವಾಪೇಕ್ಷೆ

ಈ ಪಾಠದಲ್ಲಿ ನೀವು [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) ಫೈಲ್‌ನಲ್ಲಿ ಕೆಲಸ ಮಾಡುವಿರಿ. ಇದರಲ್ಲಿ ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ನೀವು ಮಾಡಿದ ಡೇಟಾ ಆಮದು ಮತ್ತು ಪ್ರಾಥಮಿಕ ಸ್ವಚ್ಛಗೊಳಿಸುವಿಕೆ ಸೇರಿವೆ.

## ಅಭ್ಯಾಸ - ಸಿದ್ಧತೆ

ಹಾಡುಗಳ ಡೇಟಾವನ್ನು ಮತ್ತೊಮ್ಮೆ ಪರಿಶೀಲಿಸುವ ಮೂಲಕ ಪ್ರಾರಂಭಿಸಿ.

1. ಬಾಕ್ಸ್‌ಪ್ಲಾಟ್ ರಚಿಸಿ, ಇದಕ್ಕೆ `boxplot()` ಪ್ರತಿಯೊಂದು ಕಾಲಮ್‌ಗಾಗಿ ಬಳಸಿ:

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

    ಈ ಡೇಟಾದಲ್ಲಿ ಸ್ವಲ್ಪ ಶಬ್ದವಿದೆ: ಪ್ರತಿಯೊಂದು ಕಾಲಮ್ ಅನ್ನು ಬಾಕ್ಸ್‌ಪ್ಲಾಟ್‌ನಂತೆ ಗಮನಿಸಿದಾಗ, ಹೊರಗಿನ ಮೌಲ್ಯಗಳನ್ನು ನೀವು ಕಾಣಬಹುದು.

    ![outliers](../../../../translated_images/kn/boxplots.8228c29dabd0f292.webp)

ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿರುವ ಹೊರಗಿನ ಮೌಲ್ಯಗಳನ್ನು ಪರಿಶೀಲಿಸಿ ತೆಗೆದುಹಾಕಬಹುದು, ಆದರೆ ಹಾಗೆ ಮಾಡಿದರೆ ಡೇಟಾ ಬಹಳಷ್ಟು ಕಡಿಮೆಯಾಗುತ್ತದೆ.

1. ಸದ್ಯಕ್ಕೆ, ನಿಮ್ಮ ಕ್ಲಸ್ಟರಿಂಗ್ ಅಭ್ಯಾಸಕ್ಕಾಗಿ ಯಾವ ಕಾಲಮ್‌ಗಳನ್ನು ಬಳಸಬೇಕೆಂದು ಆಯ್ಕೆಮಾಡಿ. ಒಂದೇ ರೀತಿಯ ವ್ಯಾಪ್ತಿಯಿರುವ ಕಾಲಮ್‌ಗಳನ್ನು ಆರಿಸಿ ಮತ್ತು `artist_top_genre` ಕಾಲಮ್ ಅನ್ನು ಸಂಖ್ಯಾತ್ಮಕ ಡೇಟಾವಾಗಿ ಎನ್‌ಕೋಡ್ ಮಾಡಿ:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. ಈಗ ನೀವು ಗುರಿಯಾಗಿಸಬೇಕಾದ ಕ್ಲಸ್ಟರ್‌ಗಳ ಸಂಖ್ಯೆಯನ್ನು ಆಯ್ಕೆಮಾಡಬೇಕು. ಡೇಟಾಸೆಟ್‌ನಿಂದ ನಾವು 3 ಹಾಡಿನ ಪ್ರಕಾರಗಳನ್ನು ಪ್ರತ್ಯೇಕಿಸಿದ್ದೇವೆ ಎಂಬುದು ನಿಮಗೆ ತಿಳಿದಿದೆ; ಆದ್ದರಿಂದ 3 ಅನ್ನು ಪ್ರಯತ್ನಿಸೋಣ:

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

ಪ್ರತಿ ಸಾಲಿಗೆ ಊಹಿಸಲಾದ ಕ್ಲಸ್ಟರ್‌ಗಳಿರುವ ಒಂದು ಅರೇ ಮುದ್ರಿತವಾಗಿರುವುದನ್ನು ನೀವು ನೋಡುತ್ತೀರಿ (0, 1, ಅಥವಾ 2) ಡೇಟಾಫ್ರೇಮ್‌ನಲ್ಲಿನ ಪ್ರತಿಯೊಂದು ಸಾಲಿಗೆ.

1. 'ಸಿಲೂಯೆಟ್ ಸ್ಕೋರ್' ಲೆಕ್ಕಹಾಕಲು ಈ ಅರೇ ಬಳಸಿ:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## ಸಿಲೂಯೆಟ್ ಸ್ಕೋರ್

1ಕ್ಕೆ ಹತ್ತಿರವಿರುವ ಸಿಲೂಯೆಟ್ ಸ್ಕೋರ್ ಅನ್ನು ನೋಡಿ. ಈ ಸ್ಕೋರ್ -1ರಿಂದ 1ರವರೆಗೆ ಬದಲಾಗುತ್ತದೆ. ಸ್ಕೋರ್ 1 ಆಗಿದ್ದರೆ, ಕ್ಲಸ್ಟರ್ ದಟ್ಟವಾಗಿದ್ದು ಇತರ ಕ್ಲಸ್ಟರ್‌ಗಳಿಂದ ಚೆನ್ನಾಗಿ ಪ್ರತ್ಯೇಕವಾಗಿರುತ್ತದೆ. 0ಕ್ಕೆ ಹತ್ತಿರದ ಮೌಲ್ಯವು, ಪಕ್ಕದ ಕ್ಲಸ್ಟರ್‌ಗಳ ನಿರ್ಧಾರ ಗಡಿಯ ಸಮೀಪದಲ್ಲಿರುವ ಮಾದರಿಗಳೊಂದಿಗೆ ಕ್ಲಸ್ಟರ್‌ಗಳು ಒಂದರ ಮೇಲೊಂದು ಹರಡಿರುವುದನ್ನು ಸೂಚಿಸುತ್ತದೆ. [(ಮೂಲ)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

ನಮ್ಮ ಸ್ಕೋರ್ **.53**, ಆದ್ದರಿಂದ ಅದು ಸರಿಯಾಗಿ ಮಧ್ಯದಲ್ಲಿದೆ. ನಮ್ಮ ಡೇಟಾ ಈ ಬಗೆಯ ಕ್ಲಸ್ಟರಿಂಗ್‌ಗೆ ವಿಶೇಷವಾಗಿ ಸೂಕ್ತವಲ್ಲ ಎಂಬುದನ್ನು ಇದು ಸೂಚಿಸುತ್ತದೆ, ಆದರೆ ಮುಂದುವರಿಯೋಣ.

### ಅಭ್ಯಾಸ - ಮಾದರಿ ನಿರ್ಮಿಸಿ

1. ಆಮದುಮಾಡಿ `KMeans` ಮತ್ತು ಕ್ಲಸ್ಟರಿಂಗ್ ಪ್ರಕ್ರಿಯೆಯನ್ನು ಪ್ರಾರಂಭಿಸಿ.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    ಇಲ್ಲಿ ವಿವರಿಸಬೇಕಾದ ಕೆಲವು ಭಾಗಗಳಿವೆ.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### ಎಲ್ಬೋ ವಿಧಾನ

ಹಿಂದೆ, ನೀವು 3 ಹಾಡಿನ ಪ್ರಕಾರಗಳನ್ನು ಗುರಿಯಾಗಿಸಿಕೊಂಡಿರುವುದರಿಂದ 3 ಕ್ಲಸ್ಟರ್‌ಗಳನ್ನು ಆಯ್ಕೆಮಾಡಬೇಕು ಎಂದು ಊಹಿಸಿದ್ದೀರಿ. ಆದರೆ ನಿಜಕ್ಕೂ ಹಾಗೆಯೇನಾ?

1. ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಲು 'ಎಲ್ಬೋ ವಿಧಾನ'ವನ್ನು ಬಳಸಿ.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    ನೀವು `wcss` ಹಿಂದಿನ ಹಂತದಲ್ಲಿ ರಚಿಸಿದ ವೇರಿಯಬಲ್ ಅನ್ನು ಬಳಸಿ, ಎಲ್ಬೋದಲ್ಲಿನ 'ಬಾಗುವಿಕೆ' ಇರುವ ಸ್ಥಳವನ್ನು ತೋರಿಸುವ ಚಾರ್ಟ್ ರಚಿಸಿ. ಅದು ಕ್ಲಸ್ಟರ್‌ಗಳ ಅತ್ಯುತ್ತಮ ಸಂಖ್ಯೆಯನ್ನು ಸೂಚಿಸುತ್ತದೆ. ಬಹುಶಃ ಅದು **ಆಗಿದೆ** 3!

    ![elbow method](../../../../translated_images/kn/elbow.72676169eed744ff.webp)

## ಅಭ್ಯಾಸ - ಕ್ಲಸ್ಟರ್‌ಗಳನ್ನು ಪ್ರದರ್ಶಿಸಿ

1. ಈ ಬಾರಿ ಮೂರು ಕ್ಲಸ್ಟರ್‌ಗಳನ್ನು ಹೊಂದಿಸಿ ಪ್ರಕ್ರಿಯೆಯನ್ನು ಮತ್ತೊಮ್ಮೆ ಪ್ರಯತ್ನಿಸಿ ಮತ್ತು ಕ್ಲಸ್ಟರ್‌ಗಳನ್ನು ಸ್ಕ್ಯಾಟರ್‌ಪ್ಲಾಟ್‌ನಂತೆ ಪ್ರದರ್ಶಿಸಿ:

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

1. ಮಾದರಿಯ ನಿಖರತೆಯನ್ನು ಪರಿಶೀಲಿಸಿ:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    ಈ ಮಾದರಿಯ ನಿಖರತೆ ಅಷ್ಟೇನೂ ಉತ್ತಮವಾಗಿಲ್ಲ; ಕ್ಲಸ್ಟರ್‌ಗಳ ಆಕಾರವು ಏಕೆ ಎಂಬುದರ ಸುಳಿವು ನೀಡುತ್ತದೆ. 

    ![clusters](../../../../translated_images/kn/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/kn/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## ವ್ಯತ್ಯಾಸ

ವ್ಯತ್ಯಾಸವನ್ನು "ಸರಾಸರಿಯಿಂದ ವರ್ಗೀಕರಿಸಿದ ವ್ಯತ್ಯಾಸಗಳ ಸರಾಸರಿ" ಎಂದು ವ್ಯಾಖ್ಯಾನಿಸಲಾಗಿದೆ [(ಮೂಲ)](https://www.mathsisfun.com/data/standard-deviation.html). ಈ ಕ್ಲಸ್ಟರಿಂಗ್ ಸಮಸ್ಯೆಯ ಸಂದರ್ಭದಲ್ಲಿ, ನಮ್ಮ ಡೇಟಾಸೆಟ್‌ನ ಸಂಖ್ಯೆಗಳು ಸರಾಸರಿಯಿಂದ ಸ್ವಲ್ಪ ಹೆಚ್ಚು ದೂರ ಸರಿಯುವ ಪ್ರವೃತ್ತಿಯನ್ನು ಇದು ಸೂಚಿಸುತ್ತದೆ. 

✅ ಈ ಸಮಸ್ಯೆಯನ್ನು ಸರಿಪಡಿಸುವ ಎಲ್ಲ ಮಾರ್ಗಗಳ ಕುರಿತು ಯೋಚಿಸಲು ಇದು ಒಳ್ಳೆಯ ಸಮಯ. ಡೇಟಾವನ್ನು ಇನ್ನಷ್ಟು ಹೊಂದಿಸಿ? ಬೇರೆ ಕಾಲಮ್‌ಗಳನ್ನು ಬಳಸಿ? ಬೇರೆ ಅಲ್ಗಾರಿದಮ್ ಬಳಸಿ? ಸುಳಿವು: ಪ್ರಯತ್ನಿಸಿ [ನಿಮ್ಮ ಡೇಟಾವನ್ನು ಸ್ಕೇಲ್ ಮಾಡುವುದು](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) ಅದನ್ನು ಸಾಮಾನ್ಯೀಕರಿಸಲು ಮತ್ತು ಇತರ ಕಾಲಮ್‌ಗಳನ್ನು ಪರೀಕ್ಷಿಸಲು.

> ಪರಿಕಲ್ಪನೆಯನ್ನು ಇನ್ನಷ್ಟು ಚೆನ್ನಾಗಿ ಅರ್ಥಮಾಡಿಕೊಳ್ಳಲು ಈ '[ವ್ಯತ್ಯಾಸ ಕ್ಯಾಲ್ಕುಲೇಟರ್](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' ಅನ್ನು ಪ್ರಯತ್ನಿಸಿ.

---

## 🚀ಸವಾಲು

ಈ ನೋಟ್‌ಬುಕ್‌ನೊಂದಿಗೆ ಸ್ವಲ್ಪ ಸಮಯ ಕಳೆಯುತ್ತಾ, ಪ್ಯಾರಾಮೀಟರ್‌ಗಳನ್ನು ಹೊಂದಿಸಿ. ಡೇಟಾವನ್ನು ಇನ್ನಷ್ಟು ಸ್ವಚ್ಛಗೊಳಿಸುವ ಮೂಲಕ ಮಾದರಿಯ ನಿಖರತೆಯನ್ನು ಸುಧಾರಿಸಬಹುದೇ (ಉದಾಹರಣೆಗೆ, ಹೊರಗಿನ ಮೌಲ್ಯಗಳನ್ನು ತೆಗೆದುಹಾಕುವ ಮೂಲಕ)? ನಿರ್ದಿಷ್ಟ ಡೇಟಾ ಮಾದರಿಗಳಿಗೆ ಹೆಚ್ಚಿನ ತೂಕ ನೀಡಲು ನೀವು ತೂಕಗಳನ್ನು ಬಳಸಬಹುದು. ಉತ್ತಮ ಕ್ಲಸ್ಟರ್‌ಗಳನ್ನು ರಚಿಸಲು ಇನ್ನೇನು ಮಾಡಬಹುದು?

ಸುಳಿವು: ನಿಮ್ಮ ಡೇಟಾವನ್ನು ಸ್ಕೇಲ್ ಮಾಡಲು ಪ್ರಯತ್ನಿಸಿ. ನೋಟ್‌ಬುಕ್‌ನಲ್ಲಿ ಕಾಮೆಂಟ್ ಮಾಡಿರುವ ಕೋಡ್ ಇದೆ; ಅದು ಡೇಟಾ ಕಾಲಮ್‌ಗಳ ವ್ಯಾಪ್ತಿಯನ್ನು ಒಂದಕ್ಕೊಂದು ಹೆಚ್ಚು ಹೋಲುವಂತೆ ಮಾಡಲು ಸ್ಟ್ಯಾಂಡರ್ಡ್ ಸ್ಕೇಲಿಂಗ್ ಸೇರಿಸುತ್ತದೆ. ಸಿಲೂಯೆಟ್ ಸ್ಕೋರ್ ಕಡಿಮೆಯಾದರೂ, ಎಲ್ಬೋ ಗ್ರಾಫ್‌ನಲ್ಲಿನ 'ಬಾಗುವಿಕೆ' ಮೃದುವಾಗುವುದನ್ನು ನೀವು ಕಾಣುವಿರಿ. ಏಕೆಂದರೆ ಡೇಟಾವನ್ನು ಸ್ಕೇಲ್ ಮಾಡದೆ ಬಿಡುವುದರಿಂದ ಕಡಿಮೆ ವ್ಯತ್ಯಾಸವಿರುವ ಡೇಟಾಗೆ ಹೆಚ್ಚು ತೂಕ ಸಿಗುತ್ತದೆ. ಈ ಸಮಸ್ಯೆಯ ಕುರಿತು ಇನ್ನಷ್ಟು ಓದಿ [ಇಲ್ಲಿ](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [ಪಾಠಾನಂತರದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## ಪುನರವಲೋಕನ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

K-Means ಸಿಮ್ಯುಲೇಟರ್ ಅನ್ನು ನೋಡಿ [ಉದಾಹರಣೆಗೆ, ಇದನ್ನು](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). ಮಾದರಿ ಡೇಟಾ ಬಿಂದುಗಳನ್ನು ದೃಶ್ಯೀಕರಿಸಲು ಮತ್ತು ಅವುಗಳ ಸೆಂಟ್ರಾಯ್ಡ್‌ಗಳನ್ನು ನಿರ್ಧರಿಸಲು ಈ ಸಾಧನವನ್ನು ಬಳಸಬಹುದು. ಡೇಟಾದ ಯಾದೃಚ್ಛಿಕತೆ, ಕ್ಲಸ್ಟರ್‌ಗಳ ಸಂಖ್ಯೆ ಮತ್ತು ಸೆಂಟ್ರಾಯ್ಡ್‌ಗಳ ಸಂಖ್ಯೆಯನ್ನು ನೀವು ಸಂಪಾದಿಸಬಹುದು. ಡೇಟಾವನ್ನು ಹೇಗೆ ಗುಂಪು ಮಾಡಬಹುದು ಎಂಬುದರ ಕಲ್ಪನೆಯನ್ನು ಪಡೆಯಲು ಇದು ಸಹಾಯ ಮಾಡುತ್ತದೆಯೇ?

ಅಲ್ಲದೆ, ನೋಡಿ [K-Means ಕುರಿತ ಈ ಕರಪತ್ರವನ್ನು](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) ಸ್ಟ್ಯಾನ್‌ಫೋರ್ಡ್‌ನಿಂದ.

## ನಿಯೋಜನೆ

[ವಿವಿಧ ಕ್ಲಸ್ಟರಿಂಗ್ ವಿಧಾನಗಳನ್ನು ಪ್ರಯತ್ನಿಸಿ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->