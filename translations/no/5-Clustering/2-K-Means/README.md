# K-Means-klynging

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/29)

I denne leksjonen lærer du hvordan du oppretter klynger ved hjelp av Scikit-learn og det nigerianske musikkdatasettet du importerte tidligere. Vi går gjennom det grunnleggende om K-Means-klynging. Husk at det finnes mange måter å arbeide med klynger på, slik du lærte i den forrige leksjonen, og hvilken metode du bruker, avhenger av dataene dine. Vi skal prøve K-Means, siden det er den vanligste klyngeteknikken. La oss sette i gang!

Begreper du skal lære om:

- Silhuettskåring
- Albue-metoden
- Inerti
- Varians

## Innledning

[K-Means-klynging](https://wikipedia.org/wiki/K-means_clustering) er en metode som stammer fra signalbehandling. Den brukes til å dele og gruppere data i «k»-klynger ved hjelp av en rekke observasjoner. Hver observasjon bidrar til å plassere et gitt datapunkt i gruppen til det nærmeste «gjennomsnittet», eller sentrumspunktet til en klynge.

Klyngene kan visualiseres som [Voronoi-diagrammer](https://wikipedia.org/wiki/Voronoi_diagram), som omfatter et punkt (eller en «kjerne») og det tilhørende området. 

![Voronoi-diagram](../../../../translated_images/no/voronoi.1dc1613fb0439b95.webp)

> infografikk av [Jen Looper](https://twitter.com/jenlooper)

K-Means-klyngeprosessen [foregår i tre trinn](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmen velger k sentre ved å trekke utvalg fra datasettet. Deretter gjentar den følgende trinn:
    1. Den tilordner hvert utvalg til det nærmeste tyngdepunktet.
    2. Den oppretter nye tyngdepunkter ved å beregne gjennomsnittsverdien av alle utvalgene som ble tilordnet de forrige tyngdepunktene.
    3. Deretter beregner den forskjellen mellom de nye og de gamle tyngdepunktene, og gjentar prosessen til tyngdepunktene stabiliserer seg.

En ulempe ved K-Means er at du må fastsette «k», altså antallet tyngdepunkter. Heldigvis kan «albue-metoden» hjelpe deg med å anslå en god startverdi for «k». Du skal prøve den om litt.

## Forutsetning

I denne leksjonen skal du arbeide med [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) -filen, som inneholder dataimporten og den innledende rensingen du utførte i forrige leksjon.

## Øvelse – forberedelser

Begynn med å se på sangdataene en gang til.

1. Opprett et boksplott ved å kalle `boxplot()` for hver kolonne:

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

    Disse dataene er litt støyete: Hvis du ser på hver kolonne som et boksplott, kan du se avvikere.

    ![outliers](../../../../translated_images/no/boxplots.8228c29dabd0f292.webp)

Du kan gå gjennom datasettet og fjerne disse avvikerne, men da blir det ganske lite data igjen.

1. Foreløpig velger du hvilke kolonner du vil bruke i klyngeøvelsen. Velg kolonner med lignende verdiområder, og kod `artist_top_genre` kolonnen som numeriske data:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Nå må du velge hvor mange klynger du vil sikte mot. Du vet at vi har hentet ut tre sangsjangre fra datasettet, så la oss prøve med tre:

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

Du ser en matrise med predikerte klynger skrevet ut (0, 1 eller 2) for hver rad i DataFrame-en.

1. Bruk denne matrisen til å beregne en «silhuettskår»:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhuettskår

Se etter en silhuettskår som ligger nærmere 1. Skåren varierer fra -1 til 1. Hvis den er 1, er klyngen tett og godt atskilt fra andre klynger. En verdi nær 0 representerer overlappende klynger, der utvalgene ligger svært nær beslutningsgrensen til naboklyngene. [(Kilde)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Skåren vår er **.53**, altså midt på treet. Det tyder på at dataene våre ikke egner seg spesielt godt for denne typen klyngedannelse, men la oss fortsette.

### Øvelse – bygg en modell

1. Importer `KMeans` og start klyngeprosessen.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Det er noen deler her som fortjener en forklaring.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Albue-metoden

Tidligere antok du at du burde velge tre klynger fordi du siktet mot tre sangsjangre. Men stemmer det?

1. Bruk «albue-metoden» for å være sikker.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Bruk `wcss` variabelen du opprettet i forrige trinn, til å lage et diagram som viser hvor «svingen» i albuen er, og dermed det optimale antallet klynger. Kanskje det **er** 3!

    ![elbow method](../../../../translated_images/no/elbow.72676169eed744ff.webp)

## Øvelse – vis klyngene

1. Prøv prosessen på nytt, denne gangen med tre klynger, og vis klyngene i et spredningsplott:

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

1. Kontroller modellens nøyaktighet:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Denne modellen er ikke særlig nøyaktig, og formen på klyngene gir deg et hint om hvorfor. 

    ![clusters](../../../../translated_images/no/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/no/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varians

Varians defineres som «gjennomsnittet av de kvadrerte avvikene fra gjennomsnittet» [(Kilde)](https://www.mathsisfun.com/data/standard-deviation.html). I denne klyngeoppgaven viser det til at tallene i datasettet vårt har en tendens til å avvike litt for mye fra gjennomsnittet. 

✅ Dette er et godt tidspunkt å tenke på alle måtene du kan løse dette problemet på. Justere dataene litt mer? Bruke andre kolonner? Bruke en annen algoritme? Tips: Prøv å [skalere dataene dine](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) for å normalisere dem, og test andre kolonner.

> Prøv denne «[varianskalkulatoren](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)» for å forstå konseptet litt bedre.

---

## 🚀Utfordring

Bruk litt tid på denne notatboken og juster parametrene. Kan du forbedre modellens nøyaktighet ved å rense dataene mer (for eksempel ved å fjerne avvikere)? Du kan bruke vekter for å gi bestemte datautvalg større betydning. Hva annet kan du gjøre for å lage bedre klynger?

Tips: Prøv å skalere dataene dine. Det finnes kommentert kode i notatboken som legger til standardskalering, slik at verdiområdene til datakolonnene blir mer like. Du vil se at selv om silhuettskåren går ned, blir «knekket» i albuegrafen jevnere. Dette skyldes at uskalering gjør at data med mindre varians får større betydning. Les litt mer om dette problemet [her](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Repetisjon og selvstudium

Ta en titt på en K-Means-simulator [som denne](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Du kan bruke dette verktøyet til å visualisere datapunkter og finne tyngdepunktene deres. Du kan endre hvor tilfeldige dataene er, antallet klynger og antallet tyngdepunkter. Hjelper dette deg med å forstå hvordan dataene kan grupperes?

Ta også en titt på [dette støttearket om K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) fra Stanford.

## Oppgave

[Prøv ulike klyngemetoder](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->