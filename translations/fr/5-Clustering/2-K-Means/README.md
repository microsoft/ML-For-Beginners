# Regroupement par K-Means

## [Quiz préalable au cours](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Dans cette leçon, vous apprendrez à créer des clusters à l’aide de Scikit-learn et du jeu de données sur la musique nigériane que vous avez importé précédemment. Nous aborderons les bases du regroupement par K-Means. Gardez à l’esprit que, comme vous l’avez appris dans la leçon précédente, il existe de nombreuses façons de travailler avec les clusters et que la méthode à utiliser dépend de vos données. Nous allons essayer K-Means, car c’est la technique de clustering la plus courante. Commençons!

Termes que vous allez découvrir :

- Score de silhouette
- Méthode du coude
- Inertie
- Variance

## Introduction

[Regroupement par K-Means](https://wikipedia.org/wiki/K-means_clustering) est une méthode issue du domaine du traitement du signal. Elle sert à diviser et à répartir des groupes de données en « k » clusters à l’aide d’une série d’observations. Chaque observation contribue à regrouper un point de données donné avec sa moyenne la plus proche, ou le point central d’un cluster.

Les clusters peuvent être visualisés sous forme de [diagrammes de Voronoï](https://wikipedia.org/wiki/Voronoi_diagram), qui comprennent un point (ou une « graine ») et la région correspondante. 

![diagramme de Voronoï](../../../../translated_images/fr/voronoi.1dc1613fb0439b95.webp)

> infographie de [Jen Looper](https://twitter.com/jenlooper)

Le processus de regroupement par K-Means [se déroule en trois étapes](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. L’algorithme sélectionne k points centraux en échantillonnant le jeu de données. Ensuite, il effectue les étapes suivantes en boucle :
    1. Il affecte chaque échantillon au centroïde le plus proche.
    2. Il crée de nouveaux centroïdes en calculant la moyenne de tous les échantillons affectés aux centroïdes précédents.
    3. Il calcule ensuite la différence entre les nouveaux et les anciens centroïdes, puis répète l’opération jusqu’à ce que les centroïdes soient stabilisés.

L’un des inconvénients de K-Means est qu’il faut définir « k », c’est-à-dire le nombre de centroïdes. Heureusement, la « méthode du coude » permet d’estimer une bonne valeur initiale pour « k ». Vous allez l’essayer dans un instant.

## Prérequis

Dans cette leçon, vous travaillerez dans le [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) fichier qui contient l’importation des données et le nettoyage préliminaire que vous avez effectué lors de la dernière leçon.

## Exercice - préparation

Commencez par examiner à nouveau les données sur les morceaux.

1. Créez un diagramme en boîte en appelant `boxplot()` pour chaque colonne :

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

    Ces données sont un peu bruitées : en observant chaque colonne sous forme de diagramme en boîte, vous pouvez repérer les valeurs aberrantes.

    ![outliers](../../../../translated_images/fr/boxplots.8228c29dabd0f292.webp)

Vous pourriez parcourir le jeu de données et supprimer ces valeurs aberrantes, mais il ne resterait alors que très peu de données.

1. Pour l’instant, choisissez les colonnes que vous utiliserez pour votre exercice de clustering. Sélectionnez celles dont les plages de valeurs sont similaires et encodez la `artist_top_genre` colonne sous forme de données numériques :

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Vous devez maintenant choisir le nombre de clusters visé. Vous savez qu’il y a 3 genres musicaux que nous avons extraits du jeu de données. Essayons donc avec 3 :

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

Un tableau contenant les clusters prédits s’affiche (0, 1 ou 2) pour chaque ligne du dataframe.

1. Utilisez ce tableau pour calculer un « score de silhouette » :

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Score de silhouette

Visez un score de silhouette plus proche de 1. Ce score varie de -1 à 1. S’il est égal à 1, le cluster est dense et bien séparé des autres clusters. Une valeur proche de 0 indique des clusters qui se chevauchent, avec des échantillons très proches de la frontière de décision des clusters voisins. [(Source)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Notre score est de **.53**, ce qui le place en plein milieu. Cela indique que nos données ne se prêtent pas particulièrement bien à ce type de clustering, mais continuons.

### Exercice - construire un modèle

1. Importez `KMeans` et commencez le processus de clustering.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Quelques éléments méritent une explication.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Méthode du coude

Vous avez précédemment supposé que, puisque vous avez ciblé 3 genres musicaux, vous deviez choisir 3 clusters. Mais est-ce bien le cas ?

1. Utilisez la « méthode du coude » pour vous en assurer.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Utilisez la `wcss` variable que vous avez créée à l’étape précédente pour créer un graphique qui montre où se trouve le « coude », ce qui indique le nombre optimal de clusters. Peut-être que c’est **c’est** 3!

    ![elbow method](../../../../translated_images/fr/elbow.72676169eed744ff.webp)

## Exercice - afficher les clusters

1. Répétez le processus, cette fois en définissant trois clusters, puis affichez-les sous forme de nuage de points :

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

1. Vérifiez la précision du modèle :

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    La précision de ce modèle n’est pas très bonne, et la forme des clusters vous donne une indication de la raison. 

    ![clusters](../../../../translated_images/fr/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/fr/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Variance

La variance est définie comme « la moyenne des différences au carré par rapport à la moyenne » [(Source)](https://www.mathsisfun.com/data/standard-deviation.html). Dans le contexte de ce problème de clustering, cela signifie que les valeurs de notre jeu de données ont tendance à trop s’écarter de la moyenne. 

✅ C’est le moment idéal pour réfléchir à toutes les façons de corriger ce problème. Modifier un peu plus les données ? Utiliser d’autres colonnes ? Employer un autre algorithme ? Indice : essayez de [mettre vos données à l’échelle](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) pour les normaliser et tester d’autres colonnes.

> Essayez ce «[calculateur de variance](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)» pour mieux comprendre le concept.

---

## 🚀Défi

Prenez le temps d’explorer ce notebook et de modifier les paramètres. Pouvez-vous améliorer la précision du modèle en nettoyant davantage les données (en supprimant les valeurs aberrantes, par exemple)? Vous pouvez utiliser des pondérations pour accorder plus d’importance à certains échantillons de données. Que pouvez-vous faire d’autre pour créer de meilleurs clusters ?

Indice : essayez de mettre vos données à l’échelle. Le notebook contient du code commenté qui applique une mise à l’échelle standard afin de rapprocher les plages des colonnes de données. Vous constaterez que, tandis que le score de silhouette diminue, le « coude » du graphique s’atténue. En effet, laisser les données sans mise à l’échelle permet aux données présentant moins de variance d’avoir plus de poids. Pour en savoir davantage sur ce problème, lisez [ici](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz après le cours](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Révision et étude personnelle

Jetez un œil à un simulateur K-Means [comme celui-ci](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Vous pouvez utiliser cet outil pour visualiser des points de données d’exemple et déterminer leurs centroïdes. Vous pouvez modifier le caractère aléatoire des données, le nombre de clusters et le nombre de centroïdes. Cela vous aide-t-il à comprendre comment les données peuvent être regroupées ?

Jetez également un œil à [ce document sur K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) de Stanford.

## Devoir

[Essayez différentes méthodes de clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Avertissement** :
Ce document a été traduit à l'aide du service de traduction automatique [Co-op Translator](https://github.com/Azure/co-op-translator). Bien que nous nous efforçions d'assurer l'exactitude, veuillez noter que les traductions automatisées peuvent contenir des erreurs ou des inexactitudes. Le document original dans sa langue native doit être considéré comme la source faisant autorité. Pour les informations critiques, il est recommandé de recourir à une traduction professionnelle réalisée par un humain. Nous ne saurions être tenus responsables des malentendus ou erreurs d'interprétation découlant de l'utilisation de cette traduction.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->