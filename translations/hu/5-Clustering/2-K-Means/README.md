# K-Means-klaszterezés

## [Előadás előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Ebben a leckében megtanulod, hogyan hozhatsz létre klasztereket a Scikit-learn és a korábban importált nigériai zenei adatkészlet segítségével. Áttekintjük a klaszterezéshez használt K-Means alapjait. Ne feledd, hogy ahogy az előző leckében megtanultad, a klaszterekkel többféleképpen is dolgozhatsz, és az alkalmazott módszer az adataidtól függ. Kipróbáljuk a K-Means módszert, mivel ez a leggyakoribb klaszterezési technika. Vágjunk bele!

A következő fogalmakról tanulsz:

- Sziluettpontszám
- Könyökmódszer
- Inercia
- Variancia

## Bevezetés

[K-Means-klaszterezés](https://wikipedia.org/wiki/K-means_clustering) a jelfeldolgozás területéről származó módszer. Megfigyelések sorozatának segítségével az adatok csoportjait „k” klaszterre osztja és bontja fel. Minden megfigyelés hozzájárul ahhoz, hogy az adott adatpont a hozzá legközelebbi „átlaghoz”, vagyis egy klaszter középpontjához kerüljön.

A klaszterek [Voronoi-diagramokként](https://wikipedia.org/wiki/Voronoi_diagram), amelyek egy pontot (vagy „magot”) és a hozzá tartozó régiót tartalmazzák. 

![Voronoi-diagram](../../../../translated_images/hu/voronoi.1dc1613fb0439b95.webp)

> infografika készítője: [Jen Looper](https://twitter.com/jenlooper)

A K-Means-klaszterezés [három lépésből áll](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Az algoritmus az adatkészletből vett minták alapján kiválaszt k darab középpontot. Ezután ciklust indít:
    1. Minden mintát a legközelebbi centroidhoz rendel.
    2. Új centroidokat hoz létre úgy, hogy kiszámítja az előző centroidokhoz rendelt minták átlagát.
    3. Ezután kiszámítja az új és a régi centroidok közötti különbséget, majd addig ismétli a folyamatot, amíg a centroidok stabilizálódnak.

A K-Means használatának egyik hátránya, hogy meg kell határoznod a „k” értékét, vagyis a centroidok számát. Szerencsére a „könyökmódszer” segít megbecsülni a „k” megfelelő kezdőértékét. Mindjárt ki is próbálod.

## Előfeltétel

Ebben a leckében a [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) fájllal fogsz dolgozni. Ez tartalmazza az adatok importálását és az előző leckében elvégzett előzetes tisztításukat.

## Gyakorlat – előkészítés

Kezdd azzal, hogy újra megnézed a dalok adatait.

1. Készíts dobozdiagramot, és hívd meg `boxplot()` minden oszlophoz:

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

    Az adatok kissé zajosak: ha minden oszlopot dobozdiagramként vizsgálsz, láthatod a kiugró értékeket.

    ![outliers](../../../../translated_images/hu/boxplots.8228c29dabd0f292.webp)

Végigmehetnél az adatkészleten, és eltávolíthatnád ezeket a kiugró értékeket, de így az adatok eléggé lecsökkennének.

1. Egyelőre válaszd ki, mely oszlopokat használod a klaszterezési gyakorlatban. Válassz hasonló tartományúakat, és kódold a `artist_top_genre` oszlopot numerikus adatként:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Most ki kell választanod, hány klasztert szeretnél. Tudod, hogy az adatkészletből 3 zenei műfajt különítettünk el, ezért próbálkozzunk 3-mal:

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

Egy tömböt látsz kiírva, amely az előre jelzett klasztereket tartalmazza (0, 1 vagy 2) az adatkeret minden sorához.

1. A tömb segítségével számítsd ki a „sziluettpontszámot”:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Sziluettpontszám

Olyan sziluettpontszámot keress, amely közelebb van az 1-hez. Ez a pontszám -1 és 1 között változhat; ha 1, akkor a klaszter sűrű, és jól elkülönül a többi klasztertől. A 0-hoz közeli érték egymást átfedő klasztereket jelez, amelyek mintái nagyon közel vannak a szomszédos klaszterek döntési határához. [(Forrás)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

A pontszámunk **.53**, tehát éppen középen van. Ez arra utal, hogy az adataink nem különösebben alkalmasak erre a klaszterezési típusra, de folytassuk.

### Gyakorlat – modellépítés

1. Importáld `KMeans` és indítsd el a klaszterezési folyamatot.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Érdemes néhány dolgot megmagyarázni.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Könyökmódszer

Korábban arra jutottál, hogy mivel 3 zenei műfajt vettél célba, 3 klasztert kell választanod. De vajon tényleg így van?

1. Használd a „könyökmódszert”, hogy megbizonyosodj róla.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Használd az `wcss` előző lépésben létrehozott változót egy olyan diagram készítéséhez, amely megmutatja, hol található a „könyök” hajlata, vagyis a klaszterek optimális száma. Lehet, hogy **pontosan** 3!

    ![elbow method](../../../../translated_images/hu/elbow.72676169eed744ff.webp)

## Gyakorlat – a klaszterek megjelenítése

1. Próbáld meg újra a folyamatot, ezúttal három klasztert beállítva, és jelenítsd meg őket szórásdiagramon:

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

1. Ellenőrizd a modell pontosságát:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    A modell pontossága nem túl jó, és a klaszterek alakja segít megérteni, hogy miért. 

    ![clusters](../../../../translated_images/hu/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/hu/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Variancia

A variancia meghatározása: „az átlagtól vett négyzetes eltérések átlaga” [(Forrás)](https://www.mathsisfun.com/data/standard-deviation.html). Ebben a klaszterezési feladatban ez arra utal, hogy az adatkészletünk számai kissé túlságosan eltérnek az átlagtól. 

✅ Itt az ideje átgondolni, hogyan javíthatnád ezt a problémát. Finomíts még az adatokon? Használj más oszlopokat? Próbálj ki egy másik algoritmust? Tipp: próbáld meg [az adataid skálázását](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) normalizálásukhoz, és tesztelj más oszlopokat.

> Próbáld ki ezt a „[varianciakalkulátort](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)”, hogy jobban megértsd a fogalmat.

---

## 🚀Kihívás

Szánj egy kis időt erre a jegyzetfüzetre, és módosítsd a paramétereket. Javíthatod a modell pontosságát az adatok további tisztításával (például a kiugró értékek eltávolításával)? Súlyokkal nagyobb jelentőséget adhatsz bizonyos adatmintáknak. Mit tehetsz még azért, hogy jobb klasztereket hozz létre?

Tipp: próbáld skálázni az adatokat. A jegyzetfüzetben találsz megjegyzésbe tett kódot, amely standard skálázást alkalmaz, hogy az adatoszlopok tartományai jobban hasonlítsanak egymásra. Azt fogod tapasztalni, hogy bár a sziluettpontszám csökken, a könyökdiagram „törése” kisimul. Ennek az az oka, hogy a skálázatlan adatok esetén a kisebb varianciájú adatok nagyobb súlyt kapnak. Olvass még erről a problémáról [itt](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Áttekintés és önálló tanulás

Nézz meg egy K-Means-szimulátort [például ezt](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Ezzel az eszközzel megjelenítheted a mintapontokat, és meghatározhatod a centroidjaikat. Módosíthatod az adatok véletlenszerűségét, a klaszterek és a centroidok számát. Segít ez megérteni, hogyan csoportosíthatók az adatok?

Nézd meg továbbá [ezt a K-Meansről szóló jegyzetet](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) a Stanfordtól.

## Feladat

[Próbálj ki különböző klaszterezési módszereket](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->