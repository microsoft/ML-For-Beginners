# K-means-klyngedannelse

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/29)

I denne lektion lærer du, hvordan du opretter klynger ved hjælp af Scikit-learn og det nigerianske musikdatasæt, som du importerede tidligere. Vi gennemgår det grundlæggende i K-means-klyngedannelse. Husk, at der, som du lærte i den forrige lektion, er mange måder at arbejde med klynger på, og at den metode, du bruger, afhænger af dine data. Vi prøver K-means, da det er den mest almindelige klyngeteknik. Lad os komme i gang!

Begreber, du kommer til at lære om:

- Silhuetscore
- Albue-metoden
- Inerti
- Varians

## Introduktion

[K-means-klyngedannelse](https://wikipedia.org/wiki/K-means_clustering) er en metode, der stammer fra signalbehandling. Den bruges til at opdele og inddele grupper af data i 'k' klynger ved hjælp af en række observationer. Hver observation bidrager til at gruppere et givet datapunkt med det nærmeste 'gennemsnit' eller klyngens midtpunkt.

Klyngerne kan visualiseres som [Voronoi-diagrammer](https://wikipedia.org/wiki/Voronoi_diagram), der omfatter et punkt (eller et 'frø') og dets tilsvarende område. 

![Voronoi-diagram](../../../../translated_images/da/voronoi.1dc1613fb0439b95.webp)

> infografik af [Jen Looper](https://twitter.com/jenlooper)

K-means-klyngeprocessen [udføres i tre trin](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmen vælger k centerpunkter ved at udtage stikprøver fra datasættet. Derefter gentages følgende:
    1. Den tildeler hver stikprøve til det nærmeste centroid.
    2. Den opretter nye centroider ved at beregne middelværdien af alle de stikprøver, der blev tildelt de foregående centroider.
    3. Derefter beregner den forskellen mellem de nye og gamle centroider og gentager processen, indtil centroiderne er stabiliseret.

En ulempe ved at bruge K-means er, at du skal fastlægge 'k', dvs. antallet af centroider. Heldigvis hjælper 'albue-metoden' med at estimere en god startværdi for 'k'. Du prøver den om et øjeblik.

## Forudsætning

I denne lektion skal du arbejde i lektionens [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) fil, som indeholder den dataimport og den indledende oprydning, du foretog i den forrige lektion.

## Øvelse – forberedelse

Start med at se på sangdataene igen.

1. Opret et boksplot ved at kalde `boxplot()` for hver kolonne:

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

    Disse data er lidt støjende: Når du betragter hver kolonne som et boksplot, kan du se afvigende værdier.

    ![outliers](../../../../translated_images/da/boxplots.8228c29dabd0f292.webp)

Du kunne gennemgå datasættet og fjerne disse afvigende værdier, men så ville der være meget få data tilbage.

1. Vælg indtil videre, hvilke kolonner du vil bruge til din klyngeøvelse. Vælg kolonner med lignende intervaller, og kod `artist_top_genre` kolonnen som numeriske data:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Nu skal du vælge, hvor mange klynger du vil sigte efter. Du ved, at vi har udskilt tre sanggenrer fra datasættet, så lad os prøve med tre:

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

Du får vist et array med de forudsagte klynger (0, 1 eller 2) for hver række i DataFrame'en.

1. Brug dette array til at beregne en 'silhuetscore':

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhuetscore

Se efter en silhuetscore tættere på 1. Scoren varierer fra -1 til 1, og hvis den er 1, er klyngen tæt og godt adskilt fra andre klynger. En værdi tæt på 0 repræsenterer overlappende klynger med stikprøver, der ligger meget tæt på beslutningsgrænsen mellem naboklyngerne. [(Kilde)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Vores score er **.53**, altså lige i midten. Det tyder på, at vores data ikke egner sig særligt godt til denne type klyngedannelse, men lad os fortsætte.

### Øvelse – byg en model

1. Importér `KMeans` og start klyngeprocessen.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Der er nogle få dele her, som fortjener en forklaring.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Albue-metoden

Tidligere vurderede du, at du burde vælge tre klynger, fordi du har udvalgt tre sanggenrer. Men er det nu også tilfældet?

1. Brug 'albue-metoden' for at være sikker.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Brug `wcss` variablen, du oprettede i det forrige trin, til at lave et diagram, der viser, hvor 'knækket' på albuen er, og dermed angiver det optimale antal klynger. Måske det **er** 3!

    ![elbow method](../../../../translated_images/da/elbow.72676169eed744ff.webp)

## Øvelse – vis klyngerne

1. Prøv processen igen, denne gang med tre klynger, og vis klyngerne som et punktdiagram:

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

1. Kontrollér modellens nøjagtighed:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Modellens nøjagtighed er ikke særlig god, og klyngernes form giver dig et fingerpeg om hvorfor. 

    ![clusters](../../../../translated_images/da/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/da/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varians

Varians defineres som "gennemsnittet af de kvadrerede afvigelser fra gennemsnittet" [(Kilde)](https://www.mathsisfun.com/data/standard-deviation.html). I forbindelse med dette klyngeproblem handler det om, at tallene i vores datasæt har en tendens til at afvige lidt for meget fra gennemsnittet. 

✅ Nu er det et godt tidspunkt at overveje alle de måder, du kan rette op på dette problem. Skal du justere dataene lidt mere? Bruge andre kolonner? Bruge en anden algoritme? Tip: Prøv at [skalere dine data](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) for at normalisere dem, og test andre kolonner.

> Prøv denne '[variansberegner](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' for at få en bedre forståelse af begrebet.

---

## 🚀Udfordring

Brug lidt tid på denne notesbog, og prøv at justere parametrene. Kan du forbedre modellens nøjagtighed ved at rense dataene mere (for eksempel ved at fjerne afvigende værdier)? Du kan bruge vægte til at tillægge bestemte datapunkter større vægt. Hvad kan du ellers gøre for at oprette bedre klynger?

Tip: Prøv at skalere dine data. Der er kommenteret kode i notesbogen, som tilføjer standardskalering, så dataenes kolonner får mere ensartede intervaller. Du vil opdage, at selvom silhuetscoren falder, bliver 'knækket' i albuegrafen mere udjævnet. Det skyldes, at data med mindre varians får større vægt, når dataene ikke skaleres. Læs lidt mere om dette problem [her](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Gennemgang og selvstudium

Prøv en K-means-simulator [som denne](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Du kan bruge dette værktøj til at visualisere datapunkter og finde deres centroider. Du kan ændre dataenes tilfældighed, antallet af klynger og antallet af centroider. Hjælper det dig med at forstå, hvordan dataene kan grupperes?

Se også [dette materiale om K-means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) fra Stanford.

## Opgave

[Prøv forskellige klyngemetoder](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->