# K-Meansi klasterdamine

## [Eeltest](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Selles õppetunnis õpid, kuidas luua klastreid Scikit-learni ja varem imporditud Nigeeria muusika andmestiku abil. Käsitleme K-Meansi klasterdamise põhitõdesid. Pea meeles, et nagu eelmises õppetunnis õppisid, on klastritega töötamiseks palju võimalusi ning kasutatav meetod sõltub sinu andmetest. Proovime K-Meansi, sest see on kõige levinum klasterdamistehnika. Alustame!

Õpid tundma järgmisi mõisteid:

- Silhuetiskoor
- Küünarnukimeetod
- Inerts
- Dispersioon

## Sissejuhatus

[K-Meansi klasterdamine](https://wikipedia.org/wiki/K-means_clustering) on signaalitöötluse valdkonnast pärinev meetod. Seda kasutatakse andmerühmade jagamiseks ja osadeks jaotamiseks „k“ klastrisse vaatluste jada põhjal. Iga vaatlus aitab rühmitada antud andmepunkti talle lähima „keskmise“ ehk klastri keskpunkti järgi.

Klastreid saab visualiseerida [Voronoi diagrammidena](https://wikipedia.org/wiki/Voronoi_diagram), mis hõlmavad punkti (ehk „seemet“) ja sellele vastavat piirkonda. 

![Voronoi diagramm](../../../../translated_images/et/voronoi.1dc1613fb0439b95.webp)

> Infograafiku autor: [Jen Looper](https://twitter.com/jenlooper)

K-Meansi klasterdamise protsess [koosneb kolmest sammust](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritm valib andmestikust valimi põhjal k keskpunkti. Seejärel kordab ta järgmisi samme:
    1. See määrab iga valimi lähima tsentroidi juurde.
    2. See loob uued tsentroidid, arvutades kõigi eelmiste tsentroididega seotud valimite keskmise väärtuse.
    3. Seejärel arvutab see uute ja vanade tsentroidide vahelise erinevuse ning kordab protsessi, kuni tsentroidid stabiliseeruvad.

K-Meansi kasutamise üks puudusi on see, et tuleb määrata „k“ ehk tsentroidide arv. Õnneks aitab „küünarnukimeetod“ hinnata „k“ jaoks sobivat algväärtust. Proovid seda kohe.

## Eeldus

Selles õppetunnis töötad failiga [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) mis sisaldab andmete importimist ja esmast puhastamist, mida tegid eelmises õppetunnis.

## Harjutus – ettevalmistus

Alustuseks vaata laulude andmeid uuesti.

1. Loo kastdiagramm, käivitades `boxplot()` iga veeru jaoks:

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

    Need andmed on veidi mürased: kui vaatled iga veergu kastdiagrammina, näed erindeid.

    ![outliers](../../../../translated_images/et/boxplots.8228c29dabd0f292.webp)

Võiksid andmestiku läbi vaadata ja need erindid eemaldada, kuid siis jääks andmeid üsna väheks.

1. Praegu vali, milliseid veerge kasutad klasterdamisharjutuses. Vali sarnaste vahemikega veerud ja kodeeri `artist_top_genre` veerg arvandmetena:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Nüüd tuleb valida klastrite arv. Tead, et andmestikust eraldasime kolm laulužanri, seega proovime kolme klastriga:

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

Näed kuvatud massiivi, milles on ennustatud klastrid (0, 1 või 2) andmeraamistiku iga rea kohta.

1. Kasuta seda massiivi „silhuetiskoori“ arvutamiseks:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhuetiskoor

Püüa saada silhuetiskoor 1-le lähemale. See skoor jääb vahemikku –1 kuni 1. Kui skoor on 1, on klaster tihe ja teistest klastritest hästi eraldatud. Nullilähedane väärtus tähistab kattuvaid klastreid, mille valimid asuvad naaberklastrite otsustuspiirile väga lähedal. [(Allikas)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Meie skoor on **.53**, seega täpselt keskel. See näitab, et meie andmed ei sobi seda tüüpi klasterdamiseks eriti hästi, kuid jätkame siiski.

### Harjutus – loo mudel

1. Impordi `KMeans` ja alusta klasterdamisprotsessi.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Siin on mõned osad, mis vajavad selgitamist.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Küünarnukimeetod

Varem järeldasid, et kuna sihid kolme laulužanri, peaksid valima kolm klastrit. Aga kas see on nii?

1. Kasuta selle kontrollimiseks „küünarnukimeetodit“.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Kasuta `wcss` muutujat, mille lõid eelmises etapis, et koostada diagramm, mis näitab küünarnuki „pööret“ ja klastrite optimaalset arvu. Võib-olla see **ongi** 3!

    ![elbow method](../../../../translated_images/et/elbow.72676169eed744ff.webp)

## Harjutus – kuva klastrid

1. Proovi protsessi uuesti, määrates seekord kolm klastrit, ja kuva klastrid hajuvusdiagrammina:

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

1. Kontrolli mudeli täpsust:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Selle mudeli täpsus pole kuigi hea ning klastrite kuju annab aimu, miks see nii on. 

    ![clusters](../../../../translated_images/et/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/et/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Dispersioon

Dispersiooni määratletakse kui „ruutkeskmist erinevust keskmisest“ [(Allikas)](https://www.mathsisfun.com/data/standard-deviation.html). Selle klasterdamisülesande kontekstis viitab see asjaolule, et meie andmestiku väärtused kalduvad keskmisest veidi liiga palju kõrvale. 

✅ Nüüd on hea hetk mõelda kõigile võimalustele, kuidas seda probleemi lahendada. Töötle andmeid veel veidi? Kasuta teisi veerge? Proovi teist algoritmi? Vihje: proovi [oma andmeid skaleerida](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) nende normaliseerimiseks ja teiste veergude katsetamiseks.

> Proovi seda „[dispersioonikalkulaatorit](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)“, et mõistest veidi paremini aru saada.

---

## 🚀Väljakutse

Uuri seda märkmikku ja muuda parameetreid. Kas saad mudeli täpsust parandada, puhastades andmeid põhjalikumalt (näiteks eemaldades erindid)? Võid kasutada kaale, et anda teatud andmevalimitele suurem kaal. Mida muud saad teha paremate klastrite loomiseks?

Vihje: proovi andmeid skaleerida. Märkmikus on kommenteeritud kood, mis lisab standardiseeriva skaleerimise, et andmeveerud oleksid vahemikelt üksteisele lähemal. Näed, et silhuetiskoor langeb, kuid küünarnukigraafiku „nurk“ muutub sujuvamaks. Põhjus on selles, et skaleerimata andmete puhul saavad väiksema dispersiooniga andmed suurema kaalu. Loe selle probleemi kohta veidi lähemalt [siit](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Järeltest](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Kordamine ja iseseisev õpe

Vaata K-Meansi simulaatorit [näiteks seda](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Selle tööriista abil saad andmepunkte visualiseerida ja nende tsentroidid määrata. Saad muuta andmete juhuslikkust, klastrite arvu ja tsentroidide arvu. Kas see aitab sul mõista, kuidas andmeid rühmitada saab?

Vaata ka [seda K-Meansi jaotusmaterjali](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Stanfordi ülikoolist.

## Ülesanne

[Proovi erinevaid klasterdamismeetodeid](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->