# K-Means-Clustering

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/29)

In dieser Lektion lernst du, wie du mit Scikit-learn und dem zuvor importierten nigerianischen Musikdatensatz Cluster erstellst. Wir behandeln die Grundlagen des K-Means-Clustering. Denk daran: Wie du in der vorherigen Lektion gelernt hast, gibt es viele Möglichkeiten, mit Clustern zu arbeiten, und die passende Methode hängt von deinen Daten ab. Wir probieren K-Means aus, da es die gängigste Clustering-Technik ist. Los geht's!

Begriffe, die du kennenlernen wirst:

- Silhouettenbewertung
- Ellbogenmethode
- Trägheit
- Varianz

## Einführung

[K-Means-Clustering](https://wikipedia.org/wiki/K-means_clustering) ist eine Methode, die aus dem Bereich der Signalverarbeitung stammt. Sie wird dazu verwendet, Datengruppen mithilfe einer Reihe von Beobachtungen in „k“ Cluster aufzuteilen. Jede Beobachtung trägt dazu bei, einen bestimmten Datenpunkt dem nächstgelegenen „Mittelwert“ oder Mittelpunkt eines Clusters zuzuordnen.

Die Cluster lassen sich als [Voronoi-Diagramme](https://wikipedia.org/wiki/Voronoi_diagram)visualisieren. Sie umfassen einen Punkt (oder „Ausgangspunkt“) und den zugehörigen Bereich. 

![Voronoi-Diagramm](../../../../translated_images/de/voronoi.1dc1613fb0439b95.webp)

> Infografik von [Jen Looper](https://twitter.com/jenlooper)

Der K-Means-Clustering-Prozess [läuft in drei Schritten ab](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Der Algorithmus wählt durch Stichprobenziehung aus dem Datensatz k Mittelpunkte aus. Danach durchläuft er folgende Schritte:
    1. Er ordnet jede Stichprobe dem nächstgelegenen Schwerpunkt zu.
    2. Er erstellt neue Schwerpunkte, indem er den Mittelwert aller Stichproben berechnet, die den vorherigen Schwerpunkten zugeordnet wurden.
    3. Anschließend berechnet er die Differenz zwischen den neuen und den alten Schwerpunkten und wiederholt den Vorgang, bis sich die Schwerpunkte stabilisiert haben.

Ein Nachteil von K-Means ist, dass du „k“, also die Anzahl der Schwerpunkte, festlegen musst. Glücklicherweise hilft die „Ellbogenmethode“ dabei, einen guten Ausgangswert für „k“ abzuschätzen. Du probierst sie gleich aus.

## Voraussetzung

In dieser Lektion arbeitest du mit der Datei [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) , die den Datenimport und die vorläufige Bereinigung enthält, die du in der letzten Lektion vorgenommen hast.

## Übung – Vorbereitung

Sieh dir zunächst die Songdaten noch einmal an.

1. Erstelle einen Boxplot mit `boxplot()` für jede Spalte:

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

    Diese Daten sind etwas verrauscht: Wenn du dir jede Spalte als Boxplot ansiehst, erkennst du Ausreißer.

    ![outliers](../../../../translated_images/de/boxplots.8228c29dabd0f292.webp)

Du könntest den Datensatz durchgehen und diese Ausreißer entfernen, aber dadurch würden nur sehr wenige Daten übrig bleiben.

1. Wähle zunächst aus, welche Spalten du für deine Clustering-Übung verwenden möchtest. Nimm Spalten mit ähnlichen Wertebereichen und kodiere die `artist_top_genre` Spalte als numerische Daten:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Jetzt musst du festlegen, wie viele Cluster du anstreben möchtest. Du weißt, dass wir im Datensatz drei Songgenres herausgearbeitet haben. Versuchen wir es also mit 3:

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

Du siehst ein ausgegebenes Array mit den vorhergesagten Clustern (0, 1 oder 2) für jede Zeile des DataFrames.

1. Verwende dieses Array, um einen „Silhouettenwert“ zu berechnen:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhouettenwert

Achte auf einen Silhouettenwert nahe bei 1. Dieser Wert liegt zwischen -1 und 1. Bei einem Wert von 1 ist der Cluster dicht und klar von anderen Clustern getrennt. Ein Wert nahe 0 steht für überlappende Cluster, deren Stichproben sehr nahe an der Entscheidungsgrenze benachbarter Cluster liegen. [(Quelle)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Unser Wert liegt bei **.53**, also genau in der Mitte. Das deutet darauf hin, dass sich unsere Daten für diese Art des Clusterings nicht besonders gut eignen. Machen wir trotzdem weiter.

### Übung – Ein Modell erstellen

1. Importiere `KMeans` und beginne mit dem Clustering.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Hier gibt es einige Teile, die einer Erklärung bedürfen.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Ellbogenmethode

Zuvor hast du angenommen, dass du drei Cluster auswählen solltest, weil du drei Songgenres ins Visier genommen hast. Aber stimmt das?

1. Verwende zur Überprüfung die „Ellbogenmethode“.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Verwende die `wcss` Variable, die du im vorherigen Schritt erstellt hast, um ein Diagramm zu erstellen, das zeigt, wo der „Knick“ im Ellbogen liegt, der die optimale Anzahl an Clustern angibt. Vielleicht **sind es** 3!

    ![elbow method](../../../../translated_images/de/elbow.72676169eed744ff.webp)

## Übung – Cluster anzeigen

1. Wiederhole den Vorgang. Lege diesmal drei Cluster fest und zeige sie als Streudiagramm an:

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

1. Überprüfe die Genauigkeit des Modells:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Die Genauigkeit dieses Modells ist nicht besonders gut, und die Form der Cluster gibt dir einen Hinweis auf den Grund. 

    ![clusters](../../../../translated_images/de/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/de/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varianz

Varianz wird definiert als „der Durchschnitt der quadrierten Abweichungen vom Mittelwert“ [(Quelle)](https://www.mathsisfun.com/data/standard-deviation.html). Im Kontext dieses Clustering-Problems bedeutet das, dass die Zahlen in unserem Datensatz tendenziell zu stark vom Mittelwert abweichen. 

✅ Jetzt ist ein guter Zeitpunkt, um über alle Möglichkeiten nachzudenken, wie du dieses Problem beheben könntest. Die Daten noch etwas anpassen? Andere Spalten verwenden? Einen anderen Algorithmus verwenden? Tipp: Versuche, [deine Daten zu skalieren](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) , um sie zu normalisieren und andere Spalten zu testen.

> Probiere diesen „[Varianzrechner](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)“ aus, um das Konzept besser zu verstehen.

---

## 🚀Herausforderung

Nimm dir etwas Zeit, um mit den Parametern in diesem Notebook zu experimentieren. Kannst du die Genauigkeit des Modells verbessern, indem du die Daten weiter bereinigst (zum Beispiel durch das Entfernen von Ausreißern)? Du kannst Gewichte verwenden, um bestimmten Datenstichproben mehr Gewicht zu geben. Was kannst du sonst noch tun, um bessere Cluster zu erstellen?

Tipp: Versuche, deine Daten zu skalieren. Im Notebook gibt es auskommentierten Code, der eine Standardisierung hinzufügt, damit die Wertebereiche der Datenspalten einander ähnlicher werden. Du wirst feststellen, dass der Silhouettenwert zwar sinkt, der „Knick“ im Ellbogendiagramm jedoch flacher wird. Das liegt daran, dass nicht skalierte Daten dazu führen, dass Daten mit geringerer Varianz stärker ins Gewicht fallen. Lies mehr über dieses Problem [hier](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Wiederholung und Selbststudium

Sieh dir einen K-Means-Simulator an, [zum Beispiel diesen](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Mit diesem Tool kannst du Beispieldatenpunkte visualisieren und ihre Schwerpunkte ermitteln. Du kannst die Zufälligkeit der Daten, die Anzahl der Cluster und die Anzahl der Schwerpunkte ändern. Hilft dir das dabei, besser zu verstehen, wie sich die Daten gruppieren lassen?

Sieh dir außerdem [dieses Handout zu K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) von Stanford an.

## Aufgabe

[Probiere verschiedene Clustering-Methoden aus](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->