# Clustering K-Means

## [Quiz pre-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/29)

In questa lezione imparerai a creare cluster usando Scikit-learn e il dataset musicale nigeriano che hai importato in precedenza. Vedremo le basi del clustering K-Means. Tieni presente che, come hai imparato nella lezione precedente, esistono molti modi per lavorare con i cluster e il metodo da usare dipende dai tuoi dati. Proveremo K-Means perché è la tecnica di clustering più diffusa. Iniziamo!

Termini che imparerai:

- Punteggio silhouette
- Metodo del gomito
- Inerzia
- Varianza

## Introduzione

[Clustering K-Means](https://wikipedia.org/wiki/K-means_clustering) è un metodo derivato dal campo dell'elaborazione dei segnali. Si usa per dividere e partizionare gruppi di dati in cluster «k» usando una serie di osservazioni. Ogni osservazione contribuisce a raggruppare un determinato punto dati con la «media» più vicina, ovvero il punto centrale di un cluster.

I cluster possono essere visualizzati come [diagrammi di Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), che comprendono un punto (o «seme») e la relativa regione. 

![diagramma di Voronoi](../../../../translated_images/it/voronoi.1dc1613fb0439b95.webp)

> infografica di [Jen Looper](https://twitter.com/jenlooper)

Il processo di clustering K-Means [si svolge in tre fasi](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. L'algoritmo seleziona k punti centrali campionando dal dataset. Dopodiché, ripete il ciclo:
    1. Assegna ogni campione al centroide più vicino.
    2. Crea nuovi centroidi calcolando la media dei valori di tutti i campioni assegnati ai centroidi precedenti.
    3. Quindi calcola la differenza tra i centroidi nuovi e quelli precedenti e ripete il processo finché i centroidi non si stabilizzano.

Uno svantaggio di K-Means è che occorre stabilire «k», ovvero il numero di centroidi. Fortunatamente, il «metodo del gomito» aiuta a stimare un buon valore iniziale per «k». Lo proverai tra poco.

## Prerequisito

In questa lezione lavorerai sul file [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) che include l'importazione dei dati e la pulizia preliminare che hai effettuato nella lezione precedente.

## Esercizio: preparazione

Per iniziare, dai un'altra occhiata ai dati dei brani.

1. Crea un boxplot, chiamando `boxplot()` per ogni colonna:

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

    Questi dati sono un po' rumorosi: osservando ogni colonna in un boxplot, puoi vedere i valori anomali.

    ![outliers](../../../../translated_images/it/boxplots.8228c29dabd0f292.webp)

Potresti esaminare il dataset e rimuovere questi valori anomali, ma i dati si ridurrebbero notevolmente.

1. Per ora, scegli quali colonne usare nell'esercizio di clustering. Scegli quelle con intervalli simili e codifica la `artist_top_genre` colonna come dato numerico:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Ora devi scegliere quanti cluster vuoi ottenere. Sai che nel dataset abbiamo individuato 3 generi musicali, quindi proviamo con 3:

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

Viene stampato un array con i cluster previsti (0, 1 o 2) per ogni riga del dataframe.

1. Usa questo array per calcolare un «punteggio silhouette»:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Punteggio silhouette

Cerca un punteggio silhouette più vicino a 1. Il punteggio varia da -1 a 1: se è pari a 1, il cluster è denso e ben separato dagli altri cluster. Un valore vicino a 0 indica cluster sovrapposti, con campioni molto vicini al confine decisionale dei cluster adiacenti. [(Fonte)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Il nostro punteggio è **.53**, quindi proprio a metà. Ciò indica che i nostri dati non sono particolarmente adatti a questo tipo di clustering, ma continuiamo.

### Esercizio: costruire un modello

1. Importa `KMeans` e avvia il processo di clustering.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    È opportuno spiegare alcuni passaggi.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metodo del gomito

In precedenza, hai ipotizzato che, avendo scelto 3 generi musicali, dovresti scegliere 3 cluster. Ma è davvero così?

1. Usa il «metodo del gomito» per verificarlo.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Usa la `wcss` variabile che hai creato nel passaggio precedente per generare un grafico che mostri dove si trova la «curva» del gomito, che indica il numero ottimale di cluster. Forse **lo è** 3!

    ![elbow method](../../../../translated_images/it/elbow.72676169eed744ff.webp)

## Esercizio: visualizzare i cluster

1. Prova di nuovo il processo, questa volta impostando tre cluster, e visualizzali con un grafico a dispersione:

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

1. Verifica l'accuratezza del modello:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    L'accuratezza di questo modello non è molto buona e la forma dei cluster ti dà un indizio sul perché. 

    ![clusters](../../../../translated_images/it/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/it/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varianza

La varianza è definita come «la media delle differenze al quadrato rispetto alla media» [(Fonte)](https://www.mathsisfun.com/data/standard-deviation.html). Nel contesto di questo problema di clustering, si riferisce al fatto che i valori numerici del nostro dataset tendono a discostarsi un po' troppo dalla media. 

✅ È il momento ideale per pensare a tutti i modi in cui potresti correggere questo problema. Modificare ancora un po' i dati? Usare colonne diverse? Usare un algoritmo diverso? Suggerimento: prova a [normalizzare i dati](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) ridimensionandoli e testando altre colonne.

> Prova questo «[calcolatore della varianza](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)» per approfondire un po' il concetto.

---

## 🚀Sfida

Dedica un po' di tempo a questo notebook e modifica i parametri. Riesci a migliorare l'accuratezza del modello pulendo ulteriormente i dati (ad esempio rimuovendo i valori anomali)? Puoi usare i pesi per attribuire maggiore importanza a determinati campioni di dati. Cos'altro puoi fare per creare cluster migliori?

Suggerimento: prova a ridimensionare i dati. Nel notebook trovi del codice commentato che applica una standardizzazione, così da rendere più simili gli intervalli delle colonne dei dati. Noterai che, mentre il punteggio silhouette diminuisce, la «curva» nel grafico del gomito diventa più uniforme. Questo succede perché lasciare i dati non standardizzati dà più peso ai dati con una varianza minore. Approfondisci questo problema [qui](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Ripasso e studio autonomo

Dai un'occhiata a un simulatore K-Means [come questo](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Puoi usare questo strumento per visualizzare punti dati di esempio e determinare i relativi centroidi. Puoi modificare la casualità dei dati, il numero di cluster e il numero di centroidi. Ti aiuta a capire come si possono raggruppare i dati?

Inoltre, dai un'occhiata a [questa dispensa su K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) della Stanford.

## Compito

[Prova diversi metodi di clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->