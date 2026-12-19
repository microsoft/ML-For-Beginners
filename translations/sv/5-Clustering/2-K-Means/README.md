# K-meansklustring

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/29)

I den här lektionen får du lära dig hur du skapar kluster med Scikit-learn och det nigerianska musikdatasetet som du importerade tidigare. Vi går igenom grunderna i K-Means-klustring. Tänk på att det, som du lärde dig i den föregående lektionen, finns många sätt att arbeta med kluster och att vilken metod du använder beror på dina data. Vi provar K-Means eftersom det är den vanligaste klustringstekniken. Då sätter vi igång!

Termer du kommer att lära dig:

- Silhuettpoäng
- Armbågsmetoden
- Inerti
- Varians

## Introduktion

[K-Means-klustring](https://wikipedia.org/wiki/K-means_clustering) är en metod som härstammar från signalbehandling. Den används för att dela upp och partitionera grupper av data i ”k” kluster med hjälp av en serie observationer. Varje observation bidrar till att gruppera en datapunkt med det närmaste ”medelvärdet”, eller klustrets mittpunkt.

Kluster kan visualiseras som [Voronoidiagram](https://wikipedia.org/wiki/Voronoi_diagram), som innehåller en punkt (eller ett ”frö”) och dess motsvarande område. 

![Voronoidiagram](../../../../translated_images/sv/voronoi.1dc1613fb0439b95.webp)

> infografik av [Jen Looper](https://twitter.com/jenlooper)

K-Means-klustringsprocessen [genomförs i tre steg](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmen väljer k antal mittpunkter genom att sampla från datasetet. Därefter upprepar den följande steg:
    1. Den tilldelar varje sampel till närmaste centroid.
    2. Den skapar nya centroid genom att beräkna medelvärdet för alla sampel som tilldelats de tidigare centroiden.
    3. Därefter beräknar den skillnaden mellan de nya och gamla centroiden och upprepar processen tills centroiden stabiliseras.

En nackdel med K-Means är att du måste ange ”k”, det vill säga antalet centroid. Som tur är hjälper ”armbågsmetoden” dig att uppskatta ett bra startvärde för ”k”. Du ska prova den om en liten stund.

## Förkunskaper

I den här lektionen arbetar du i filen [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) som innehåller dataimporten och den grundläggande rensning du gjorde i den förra lektionen.

## Övning – förberedelser

Börja med att ta en titt på låtdata igen.

1. Skapa ett lådagram genom att anropa `boxplot()` för varje kolumn:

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

    Dessa data innehåller en del brus: om du granskar varje kolumn som ett lådagram kan du se avvikande värden.

    ![outliers](../../../../translated_images/sv/boxplots.8228c29dabd0f292.webp)

Du skulle kunna gå igenom datasetet och ta bort dessa avvikande värden, men då skulle det bli ganska sparsamt med data.

1. Välj nu vilka kolumner du ska använda i klustringsövningen. Välj kolumner med liknande intervall och koda om `artist_top_genre` kolumnen till numeriska data:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Nu ska du välja hur många kluster du vill ha. Du vet att vi delade upp datasetet i tre musikgenrer, så vi provar med tre:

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

Du ser en utskriven matris med förutsagda kluster (0, 1 eller 2) för varje rad i dataframe-objektet.

1. Använd den här matrisen för att beräkna en ”silhuettpoäng”:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhuettpoäng

Sikta på en silhuettpoäng närmare 1. Poängen varierar från -1 till 1. Om poängen är 1 är klustret tätt och tydligt åtskilt från andra kluster. Ett värde nära 0 innebär överlappande kluster, där sampel ligger mycket nära beslutsgränsen mot intilliggande kluster. [(Källa)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Vår poäng är **.53**, alltså precis i mitten. Det visar att våra data inte lämpar sig särskilt väl för den här typen av klustring, men vi fortsätter ändå.

### Övning – bygg en modell

1. Importera `KMeans` och påbörja klustringsprocessen.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Det finns några delar här som förtjänar en förklaring.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Armbågsmetoden

Tidigare drog du slutsatsen att du borde välja tre kluster eftersom du har siktat in dig på tre musikgenrer. Men stämmer det?

1. Använd ”armbågsmetoden” för att kontrollera det.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Använd `wcss` variabeln som du skapade i föregående steg för att skapa ett diagram som visar var ”böjen” i armbågen finns, vilket anger det optimala antalet kluster. Kanske **är** 3!

    ![elbow method](../../../../translated_images/sv/elbow.72676169eed744ff.webp)

## Övning – visa klustren

1. Prova processen igen, den här gången med tre kluster, och visa klustren som ett spridningsdiagram:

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

1. Kontrollera modellens noggrannhet:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Modellens noggrannhet är inte särskilt bra, och klustrens form ger dig en ledtråd om varför. 

    ![clusters](../../../../translated_images/sv/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/sv/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varians

Varians definieras som ”medelvärdet av de kvadrerade avvikelserna från medelvärdet” [(Källa)](https://www.mathsisfun.com/data/standard-deviation.html). I det här klustringsproblemet handlar det om att värdena i vårt dataset tenderar att avvika lite för mycket från medelvärdet. 

✅ Nu är det ett utmärkt tillfälle att fundera på alla sätt du skulle kunna åtgärda problemet. Justera data lite till? Använd andra kolumner? Använd en annan algoritm? Tips: Prova att [skala dina data](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) för att normalisera dem och testa andra kolumner.

> Prova den här ”[varianskalkylatorn](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)” för att få en bättre förståelse för begreppet.

---

## 🚀Utmaning

Ägna lite tid åt den här notebook-filen och justera parametrarna. Kan du förbättra modellens noggrannhet genom att rensa data mer (till exempel genom att ta bort avvikande värden)? Du kan använda vikter för att ge vissa datasampel större betydelse. Vad mer kan du göra för att skapa bättre kluster?

Tips: Prova att skala dina data. Det finns kommenterad kod i notebook-filen som lägger till standardisering så att dataområdena i kolumnerna blir mer lika varandra. Du kommer att märka att ”knäcken” i armbågsdiagrammet blir jämnare, även om silhuettpoängen sjunker. Det beror på att oskalade data gör att data med lägre varians får större vikt. Läs lite mer om problemet [här](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Repetition och självstudier

Ta en titt på en K-Means-simulator [som den här](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Med det här verktyget kan du visualisera datapunkter och hitta deras centroid. Du kan ändra hur slumpmässiga data är, antalet kluster och antalet centroid. Hjälper det dig att förstå hur data kan grupperas?

Titta också på [det här kompendiet om K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) från Stanford.

## Uppgift

[Prova olika klustringsmetoder](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->