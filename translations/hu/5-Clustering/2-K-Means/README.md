# K-Means klaszterezés

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Ebben a leckében megtanulod, hogyan hozhatsz létre klasztereket a Scikit-learn és a korábban importált nigériai zenei adatkészlet segítségével. Áttekintjük a K-Means klaszterezéshez szükséges alapjait. Ne feledd, hogy ahogy az előző leckében megtanultad, a klaszterek kezelésének számos módja van, és az alkalmazott módszer az adataidtól függ. Kipróbáljuk a K-Means módszert, mivel ez a leggyakoribb klaszterezési technika. Vágjunk bele!

A lecke során megismerkedsz az alábbi fogalmakkal:

- Sziluettpontszám
- Könyök módszer
- Inercia
- Variancia

## Bevezetés

[K-Means klaszterezés](https://wikipedia.org/wiki/K-means_clustering) a jelfeldolgozás területéről származó módszer. Megfigyelések sorozatával az adatok csoportjait „k” klaszterre osztja és particionálja. Minden megfigyelés a megadott adatpontot a hozzá legközelebbi „átlag” vagyis a klaszter középpontja köré csoportosítja.

A klaszterek a következőként jeleníthetők meg: [Voronoi-diagramok](https://wikipedia.org/wiki/Voronoi_diagram), amelyek tartalmaznak egy pontot (vagy „magot”) és a hozzá tartozó régiót. 

![Voronoi-diagram](../../../../translated_images/hu/voronoi.1dc1613fb0439b95.webp)

> infografika, készítette: [Jen Looper](https://twitter.com/jenlooper)

A K-Means klaszterezési folyamat [három lépésből áll](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Az algoritmus az adatkészletből vett minták alapján kiválaszt k darab középpontot. Ezután ciklusba kezd:
    1. Minden mintát a legközelebbi centroidhoz rendel.
    2. Új centroidokat hoz létre az előző centroidokhoz rendelt összes minta átlagának kiszámításával.
    3. Ezután kiszámítja az új és a régi centroidok közötti különbséget, majd addig ismétli a folyamatot, amíg a centroidok stabilizálódnak.

A K-Means egyik hátránya, hogy meg kell határoznod a „k” értékét, vagyis a centroidok számát. Szerencsére a „könyök módszer” segít megbecsülni a „k” megfelelő kiinduló értékét. Mindjárt ki is próbálhatod.

## Előfeltétel

Ebben a leckében a következő fájllal dolgozol: [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) Ez a fájl tartalmazza az adatok importálását és az előzetes tisztítást, amelyet az előző leckében végeztél.

## Gyakorlat – előkészítés

Kezdésként nézd meg újra a dalok adatait.

1. Készíts egy dobozdiagramot, és hívd meg a `boxplot()` függvényt minden oszlophoz:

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

    Ezek az adatok kissé zajosak: ha minden oszlopot dobozdiagramként vizsgálsz meg, láthatod a kiugró értékeket.

    ![outliers](../../../../translated_images/hu/boxplots.8228c29dabd0f292.webp)

Végigmehetnél az adatkészleten, és eltávolíthatnád ezeket a kiugró értékeket, de így az adatok meglehetősen szűkösek lennének.

1. Egyelőre válaszd ki, mely oszlopokat használod majd a klaszterezési gyakorlathoz. Olyanokat válassz, amelyek értéktartománya hasonló, és kódold a `artist_top_genre` oszlopot numerikus adatként:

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

Egy tömb jelenik meg a képernyőn, amely a becsült klasztereket tartalmazza (0, 1 vagy 2) az adatkeret minden sorához.

1. A tömb segítségével számíts ki egy „sziluettpontszámot”:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Sziluettpontszám

Keress 1-hez közeli sziluettpontszámot. Ez a pontszám -1 és 1 között változik; ha 1, akkor a klaszter tömör, és jól elkülönül a többi klasztertől. A 0-hoz közeli érték egymást átfedő klasztereket jelez, amelyek mintái nagyon közel vannak a szomszédos klaszterek döntési határához. [(Forrás)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

A pontszámunk **.53**, tehát éppen középen van. Ez arra utal, hogy az adataink nem különösebben alkalmasak erre a klaszterezési típusra, de folytassuk.

### Gyakorlat – modell létrehozása

1. Importáld a `KMeans` modult, majd kezdd el a klaszterezési folyamatot.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Itt érdemes néhány részletet elmagyarázni.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Könyök módszer

Korábban arra jutottál, hogy mivel 3 zenei műfajt választottál ki, 3 klasztert kell választanod. De valóban így van?

1. A „könyök módszerrel” ellenőrizd.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Használd a `wcss` változót, amelyet az előző lépésben hoztál létre, hogy olyan diagramot készíts, amely megmutatja, hol van a könyök „hajlata”, vagyis a klaszterek optimális száma. Talán **éppen** 3!

    ![elbow method](../../../../translated_images/hu/elbow.72676169eed744ff.webp)

## Gyakorlat – a klaszterek megjelenítése

1. Próbáld meg újra a folyamatot, ezúttal három klasztert beállítva, és jelenítsd meg őket pontdiagramon:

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

    Ennek a modellnek nem túl jó a pontossága, és a klaszterek alakja segít megérteni, miért. 

    ![clusters](../../../../translated_images/hu/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/hu/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Variancia

A variancia meghatározása: „az átlagtól való eltérések négyzetének átlaga” [(Forrás)](https://www.mathsisfun.com/data/standard-deviation.html). A klaszterezési probléma összefüggésében ez arra utal, hogy az adatkészletünk értékei túlságosan eltérnek az átlagtól. 

✅ Remek alkalom arra, hogy végiggondold, milyen módokon orvosolhatnád ezt a problémát. Tisztítsd meg még egy kicsit az adatokat? Használj más oszlopokat? Próbálj ki egy másik algoritmust? Tipp: próbáld meg [skálázni az adataidat](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) normalizálásukhoz, és tesztelj más oszlopokat.

> Próbáld ki ezt a „[varianciakalkulátort](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)”, hogy jobban megértsd a fogalmat.

---

## 🚀Kihívás

Tölts el egy kis időt a jegyzetfüzettel, és módosítgasd a paramétereket. Javíthatod a modell pontosságát az adatok további tisztításával (például a kiugró értékek eltávolításával)? Súlyokat is használhatsz, hogy bizonyos adatminták nagyobb súlyt kapjanak. Mit tehetnél még a jobb klaszterek létrehozásáért?

Tipp: próbáld meg skálázni az adataidat. A jegyzetfüzetben találsz egy megjegyzésbe tett kódot, amely standard skálázást alkalmaz, hogy az adatokat tartalmazó oszlopok értéktartománya jobban hasonlítson egymásra. Azt fogod tapasztalni, hogy miközben a sziluettpontszám csökken, a könyökdiagram „törése” kisimul. Ennek az az oka, hogy a skálázatlan adatoknál a kisebb varianciájú adatok nagyobb súlyt kapnak. Olvass még erről a problémáról [itt](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Ismétlés és önálló tanulás

Nézz meg egy K-Means-szimulátort, [például ezt](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Ezzel az eszközzel megjelenítheted a mintabeli adatpontokat, és meghatározhatod a centroidjaikat. Módosíthatod az adatok véletlenszerűségét, a klaszterek és a centroidok számát. Segít ez megérteni, hogyan csoportosíthatók az adatok?

Nézd meg továbbá [ezt a K-Means-ről szóló segédanyagot](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) a Stanfordtól.

## Feladat

[Próbálj ki különböző klaszterezési módszereket](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->