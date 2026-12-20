# Gručenje K-Means

## [Kv iz predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/29)

V tej lekciji se boste naučili ustvarjati gruče s knjižnico Scikit-learn in naborom podatkov o nigerijski glasbi, ki ste ga uvozili prej. Spoznali bomo osnove gručenja K-Means. Upoštevajte, da obstaja veliko načinov dela z gručami, kot ste se naučili v prejšnji lekciji, metoda, ki jo uporabite, pa je odvisna od vaših podatkov. Preizkusili bomo K-Means, saj gre za najpogostejšo tehniko gručenja. Začnimo!

Izrazi, ki jih boste spoznali:

- Vrednotenje silhuete
- Metoda komolca
- Inercija
- Varianca

## Uvod

[Gručenje K-Means](https://wikipedia.org/wiki/K-means_clustering) je metoda, ki izhaja s področja obdelave signalov. Uporablja se za delitev in razvrščanje skupin podatkov v »k« gruč z uporabo niza opazovanj. Vsako opazovanje pomaga združiti dano podatkovno točko z najbližjo »srednjo vrednostjo« oziroma središčno točko gruče.

Gruče si lahko predstavljamo kot [Voronojeve diagrame](https://wikipedia.org/wiki/Voronoi_diagram), ki vključujejo točko (ali »seme«) in njej pripadajoče območje. 

![voronojev diagram](../../../../translated_images/sl/voronoi.1dc1613fb0439b95.webp)

> infografika avtorice [Jen Looper](https://twitter.com/jenlooper)

Postopek gručenja K-Means [poteka v treh korakih](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritem z vzorčenjem iz nabora podatkov izbere k središčnih točk. Nato se ponavlja:
    1. Vsak vzorec dodeli najbližjemu centroidu.
    2. Ustvari nove centroide tako, da izračuna povprečno vrednost vseh vzorcev, dodeljenih prejšnjim centroidom.
    3. Nato izračuna razliko med novimi in starimi centroidi ter postopek ponavlja, dokler se centroidi ne ustalijo.

Ena od pomanjkljivosti uporabe K-Means je, da morate določiti »k«, torej število centroidov. Na srečo metoda komolca pomaga oceniti dobro začetno vrednost za »k«. Kmalu jo boste preizkusili.

## Predpogoj

V tej lekciji boste delali z datoteko [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) , ki vsebuje uvoz podatkov in predhodno čiščenje, ki ste ju opravili v prejšnji lekciji.

## Vaja – priprava

Začnite tako, da si znova ogledate podatke o skladbah.

1. Ustvarite škatlasti diagram s klicem funkcije `boxplot()` za vsak stolpec:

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

    Ti podatki so nekoliko šumni: če si ogledate vsak stolpec kot škatlasti diagram, boste opazili osamelce.

    ![outliers](../../../../translated_images/sl/boxplots.8228c29dabd0f292.webp)

Lahko bi pregledali nabor podatkov in odstranili te osamelce, vendar bi tako ostalo zelo malo podatkov.

1. Za zdaj izberite stolpce, ki jih boste uporabili pri vaji gručenja. Izberite tiste s podobnimi razponi in kodirajte `artist_top_genre` stolpec kot številske podatke:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Zdaj morate izbrati, koliko gruč želite. Veste, da smo iz nabora podatkov izločili 3 glasbene zvrsti, zato poskusimo s 3:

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

Izpiše se polje z napovedanimi gručami (0, 1 ali 2) za vsako vrstico podatkovnega okvira.

1. S tem poljem izračunajte »vrednost silhuete«:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Vrednost silhuete

Prizadevajte si za vrednost silhuete, ki je bližje 1. Ta vrednost se giblje od -1 do 1. Če je enaka 1, je gruča gosta in dobro ločena od drugih gruč. Vrednost blizu 0 pomeni prekrivajoče se gruče, v katerih so vzorci zelo blizu odločitvene meje sosednjih gruč. [(Vir)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Naša vrednost je **.53**, torej natanko na sredini. To kaže, da naši podatki niso posebej primerni za tovrstno gručenje, vendar nadaljujmo.

### Vaja – izdelava modela

1. Uvozite `KMeans` in začnite postopek gručenja.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Nekaj delov kode je vrednih dodatne razlage.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metoda komolca

Prej ste sklepali, da bi morali izbrati 3 gruče, ker ste se odločili za 3 glasbene zvrsti. Toda ali to drži?

1. Preverite to z metodo komolca.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Uporabite `wcss` spremenljivko, ki ste jo ustvarili v prejšnjem koraku, in izdelajte graf, ki pokaže, kje je »pregib« komolca, ki označuje optimalno število gruč. Morda **je** 3!

    ![elbow method](../../../../translated_images/sl/elbow.72676169eed744ff.webp)

## Vaja – prikaz gruč

1. Ponovite postopek, tokrat nastavite tri gruče in jih prikažite kot raztreseni diagram:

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

1. Preverite natančnost modela:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Natančnost tega modela ni najboljša, oblika gruč pa vam namigne, zakaj. 

    ![clusters](../../../../translated_images/sl/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/sl/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varianca

Varianca je opredeljena kot »povprečje kvadratov razlik od povprečja« [(Vir)](https://www.mathsisfun.com/data/standard-deviation.html). V okviru tega problema gručenja se izraz nanaša na podatke, katerih vrednosti v našem naboru podatkov preveč odstopajo od povprečja. 

✅ Zdaj je pravi trenutek, da razmislite o vseh načinih, kako bi lahko odpravili to težavo. Še nekoliko prilagodite podatke? Uporabite druge stolpce? Drug algoritem? Namig: poskusite [skalirati podatke](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) , da jih normalizirate, in preizkusite druge stolpce.

> Za boljše razumevanje pojma preizkusite ta »[kalkulator variance](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)«.

---

## 🚀Izziv

Vzemite si nekaj časa za delo z zvezkom in prilagajajte parametre. Ali lahko izboljšate natančnost modela z dodatnim čiščenjem podatkov (na primer z odstranjevanjem osamelcev)? Z utežmi lahko posameznim vzorcem podatkov pripišete večjo težo. Kaj še lahko naredite za boljše gruče?

Namig: poskusite skalirati podatke. V zvezku je komentirana koda, ki doda standardno skaliranje, da so razponi podatkovnih stolpcev bolj podobni. Opazili boste, da se vrednost silhuete zniža, »pregib« na grafu komolca pa postane bolj gladek. To je zato, ker neskalirani podatki omogočajo, da imajo podatki z manjšo varianco večjo težo. Več o tej težavi lahko preberete [tukaj](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Kv iz predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Ponovitev in samostojno učenje

Oglejte si simulator K-Means, [na primer tega](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). S tem orodjem lahko vizualizirate vzorčne podatkovne točke in določite njihove centroide. Spreminjate lahko naključnost podatkov, število gruč in število centroidov. Vam to pomaga razumeti, kako je mogoče podatke razvrstiti v skupine?

Oglejte si tudi [to gradivo o algoritmu K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) Univerze Stanford.

## Naloga

[Preizkusite različne metode gručenja](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->