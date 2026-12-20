# K-Means-clustering

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/29)

In deze les leer je hoe je clusters maakt met Scikit-learn en de Nigeriaanse muziekdataset die je eerder hebt geïmporteerd. We behandelen de basisbeginselen van K-Means-clustering. Houd er rekening mee dat er, zoals je in de vorige les hebt geleerd, veel manieren zijn om met clusters te werken en dat de methode die je gebruikt afhangt van je gegevens. We proberen K-Means, omdat dit de meestgebruikte clusteringtechniek is. Laten we beginnen!

Termen waarover je meer leert:

- Silhouetscore
- Elleboogmethode
- Inertie
- Variantie

## Inleiding

[K-Means-clustering](https://wikipedia.org/wiki/K-means_clustering) is een methode die is afgeleid van het domein van signaalverwerking. Deze wordt gebruikt om groepen gegevens met behulp van een reeks waarnemingen in 'k' clusters te verdelen en op te splitsen. Elke waarneming helpt een bepaald datapunt toe te wijzen aan het dichtstbijzijnde 'gemiddelde', ofwel het middelpunt van een cluster.

De clusters kunnen worden weergegeven als [Voronoi-diagrammen](https://wikipedia.org/wiki/Voronoi_diagram), die een punt bevatten (of 'zaadpunt') en het bijbehorende gebied. 

![Voronoi-diagram](../../../../translated_images/nl/voronoi.1dc1613fb0439b95.webp)

> infographic van [Jen Looper](https://twitter.com/jenlooper)

Het K-Means-clusterproces [wordt in drie stappen uitgevoerd](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Het algoritme selecteert k middelpunten door steekproeven uit de dataset te nemen. Daarna doorloopt het de volgende stappen:
    1. Het wijst elke steekproef toe aan het dichtstbijzijnde zwaartepunt.
    2. Het maakt nieuwe zwaartepunten door de gemiddelde waarde te nemen van alle steekproeven die aan de eerdere zwaartepunten zijn toegewezen.
    3. Vervolgens berekent het het verschil tussen de nieuwe en oude zwaartepunten en herhaalt het dit totdat de zwaartepunten zijn gestabiliseerd.

Een nadeel van K-Means is dat je 'k', oftewel het aantal zwaartepunten, moet bepalen. Gelukkig helpt de 'elleboogmethode' om een goede beginwaarde voor 'k' te schatten. Je gaat deze zo meteen proberen.

## Vereiste voorkennis

In deze les werk je met het bestand [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) dat de gegevensimport en de eerste opschoning bevat die je in de vorige les hebt uitgevoerd.

## Oefening - voorbereiding

Bekijk eerst de gegevens over de nummers nog eens.

1. Maak voor elke kolom een boxplot met `boxplot()` :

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

    Deze gegevens zijn enigszins ruiserig: als je elke kolom als boxplot bekijkt, zie je uitschieters.

    ![outliers](../../../../translated_images/nl/boxplots.8228c29dabd0f292.webp)

Je zou de dataset kunnen doorlopen en deze uitschieters verwijderen, maar dan zouden er nog maar erg weinig gegevens overblijven.

1. Kies voorlopig welke kolommen je voor de clusteringsoefening gaat gebruiken. Kies kolommen met vergelijkbare bereiken en codeer de `artist_top_genre` kolom als numerieke gegevens:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Nu moet je kiezen op hoeveel clusters je wilt uitkomen. Je weet dat we drie muziekgenres uit de dataset hebben gehaald, dus laten we het met 3 proberen:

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

Je ziet een array afgedrukt met de voorspelde clusters (0, 1 of 2) voor elke rij van het dataframe.

1. Gebruik deze array om een 'silhouetscore' te berekenen:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhouetscore

Streef naar een silhouetscore dichter bij 1. Deze score varieert van -1 tot 1. Bij een score van 1 is het cluster compact en goed gescheiden van andere clusters. Een waarde dicht bij 0 duidt op overlappende clusters, waarbij steekproeven zeer dicht bij de beslissingsgrens van aangrenzende clusters liggen. [(Bron)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Onze score is **.53**, dus precies in het midden. Dit geeft aan dat onze gegevens niet bijzonder geschikt zijn voor dit type clustering, maar laten we doorgaan.

### Oefening - een model bouwen

1. Importeer `KMeans` en start het clusteringproces.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Een paar onderdelen verdienen hier wat uitleg.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Elleboogmethode

Eerder vermoedde je dat je 3 clusters moest kiezen, omdat je op 3 muziekgenres mikt. Maar klopt dat?

1. Gebruik de 'elleboogmethode' om dit te controleren.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Gebruik de `wcss` variabele die je in de vorige stap hebt gemaakt om een grafiek te maken waarop je kunt zien waar de 'knik' in de elleboog zit. Die geeft het optimale aantal clusters aan. Misschien is het **inderdaad** 3!

    ![elbow method](../../../../translated_images/nl/elbow.72676169eed744ff.webp)

## Oefening - de clusters weergeven

1. Probeer het proces nogmaals, stel dit keer drie clusters in en geef de clusters weer als een spreidingsdiagram:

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

1. Controleer de nauwkeurigheid van het model:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    De nauwkeurigheid van dit model is niet erg goed, en de vorm van de clusters geeft je een aanwijzing waarom. 

    ![clusters](../../../../translated_images/nl/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/nl/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Variantie

Variantie wordt gedefinieerd als "het gemiddelde van de gekwadrateerde verschillen ten opzichte van het gemiddelde" [(Bron)](https://www.mathsisfun.com/data/standard-deviation.html). In de context van dit clusteringprobleem betekent dit dat de waarden in onze dataset nogal sterk afwijken van het gemiddelde. 

✅ Dit is een goed moment om na te denken over alle manieren waarop je dit probleem kunt oplossen. De gegevens nog wat aanpassen? Andere kolommen gebruiken? Een ander algoritme gebruiken? Hint: probeer [je gegevens te schalen](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) om ze te normaliseren en andere kolommen te testen.

> Probeer deze '[variantiecalculator](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)' om het concept wat beter te begrijpen.

---

## 🚀Uitdaging

Neem de tijd om met de parameters van dit notebook te experimenteren. Kun je de nauwkeurigheid van het model verbeteren door de gegevens verder op te schonen (bijvoorbeeld door uitschieters te verwijderen)? Je kunt gewichten gebruiken om bepaalde gegevenssteekproeven zwaarder mee te laten tellen. Wat kun je nog meer doen om betere clusters te maken?

Hint: probeer je gegevens te schalen. In het notebook staat uitgecommentarieerde code die standaardisering toevoegt, zodat de bereiken van de gegevenskolommen meer op elkaar gaan lijken. Je zult merken dat de 'knik' in de ellebooggrafiek minder scherp wordt, terwijl de silhouetscore daalt. Dat komt doordat gegevens die niet zijn geschaald, ervoor zorgen dat gegevens met een kleinere variantie zwaarder meetellen. Lees hier [meer](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz na afloop van de les](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Herhaling en zelfstudie

Bekijk een K-Means-simulator [zoals deze](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Met deze tool kun je voorbeeldgegevenspunten visualiseren en hun zwaartepunten bepalen. Je kunt de willekeurigheid van de gegevens, het aantal clusters en het aantal zwaartepunten aanpassen. Helpt dit je te begrijpen hoe de gegevens kunnen worden gegroepeerd?

Bekijk ook [dit document over K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) van Stanford.

## Opdracht

[Probeer verschillende clusteringmethoden](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->