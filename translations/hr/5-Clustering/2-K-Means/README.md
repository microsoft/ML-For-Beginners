# Klasterizacija metodom K-Means

## [Kviz prije lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/29)

U ovoj ćete lekciji naučiti kako izraditi klastere pomoću Scikit-learn biblioteke i skupa podataka o nigerijskoj glazbi koji ste ranije uvezli. Obradit ćemo osnove klasterizacije metodom K-Means. Imajte na umu da, kao što ste naučili u prethodnoj lekciji, postoji mnogo načina rada s klasterima, a metoda koju ćete upotrijebiti ovisi o vašim podacima. Isprobat ćemo K-Means jer je to najčešća tehnika klasterizacije. Započnimo!

Pojmovi o kojima ćete učiti:

- Siluetni rezultat
- Metoda lakta
- Inercija
- Varijanca

## Uvod

[Klasterizacija metodom K-Means](https://wikipedia.org/wiki/K-means_clustering) metoda je izvedena iz područja obrade signala. Upotrebljava se za podjelu i razvrstavanje skupina podataka u „k” klastera na temelju niza opažanja. Svako opažanje služi za grupiranje zadane podatkovne točke s njezinom najbližom „srednjom vrijednošću” ili središnjom točkom klastera.

Klasteri se mogu prikazati kao [Voronoijevi dijagrami](https://wikipedia.org/wiki/Voronoi_diagram), koji uključuju točku (ili „sjeme”) i pripadajuće područje. 

![Voronoijev dijagram](../../../../translated_images/hr/voronoi.1dc1613fb0439b95.webp)

> infografika autora [Jen Looper](https://twitter.com/jenlooper)

Postupak klasterizacije metodom K-Means [odvija se u tri koraka](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritam odabire k središnjih točaka uzorkovanjem iz skupa podataka. Nakon toga ponavlja sljedeće korake:
    1. Dodjeljuje svaki uzorak najbližem centroidu.
    2. Stvara nove centroide izračunavanjem srednje vrijednosti svih uzoraka dodijeljenih prethodnim centroidima.
    3. Zatim izračunava razliku između novih i starih centroida te ponavlja postupak dok se centroidi ne stabiliziraju.

Jedan je od nedostataka metode K-Means to što morate odrediti „k”, odnosno broj centroida. Srećom, „metoda lakta” pomaže u procjeni dobre početne vrijednosti za „k”. Isprobat ćete je za koji trenutak.

## Preduvjet

U ovoj ćete lekciji raditi u datoteci [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) koja sadrži uvoz podataka i početno čišćenje koje ste obavili u prethodnoj lekciji.

## Vježba – priprema

Za početak još jednom pogledajte podatke o pjesmama.

1. Izradite okvirni dijagram pozivom funkcije `boxplot()` za svaki stupac:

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

    Podaci su pomalo šumoviti: promatrajući svaki stupac kao okvirni dijagram, možete uočiti odstupajuće vrijednosti.

    ![outliers](../../../../translated_images/hr/boxplots.8228c29dabd0f292.webp)

Mogli biste proći kroz skup podataka i ukloniti te odstupajuće vrijednosti, no tada bi u podacima ostalo vrlo malo vrijednosti.

1. Za sada odaberite stupce koje ćete upotrijebiti u vježbi klasterizacije. Odaberite one sa sličnim rasponima vrijednosti i kodirajte stupac `artist_top_genre` kao brojčane podatke:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Sada trebate odabrati ciljani broj klastera. Znate da smo iz skupa podataka izdvojili 3 glazbena žanra, pa isprobajmo 3:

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

Vidjet ćete ispisan niz s predviđenim klasterima (0, 1 ili 2) za svaki redak podatkovnog okvira.

1. Upotrijebite ovaj niz za izračun „siluetnog rezultata”:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Siluetni rezultat

Ciljajte na siluetni rezultat bliži vrijednosti 1. Taj se rezultat kreće od -1 do 1. Ako iznosi 1, klaster je gust i dobro odvojen od ostalih klastera. Vrijednost blizu 0 označava preklapanje klastera, pri čemu su uzorci vrlo blizu granice odlučivanja susjednih klastera. [(Izvor)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Naš je rezultat **.53**, dakle, točno na sredini. To znači da naši podaci nisu osobito prikladni za ovu vrstu klasterizacije, no nastavimo.

### Vježba – izrada modela

1. Uvezite `KMeans` i započnite postupak klasterizacije.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Nekoliko je dijelova ovdje vrijedno objašnjenja.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metoda lakta

Ranije ste zaključili da biste, s obzirom na to da ste odabrali 3 glazbena žanra, trebali odabrati 3 klastera. No je li to doista tako?

1. Upotrijebite „metodu lakta” da biste to provjerili.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Upotrijebite `wcss` varijablu koju ste izradili u prethodnom koraku da biste stvorili grafikon koji prikazuje gdje se nalazi „pregib” krivulje lakta, što označava optimalan broj klastera. Možda bi **bilo** 3!

    ![elbow method](../../../../translated_images/hr/elbow.72676169eed744ff.webp)

## Vježba – prikaz klastera

1. Ponovite postupak, ali ovaj put postavite tri klastera i prikažite ih kao raspršeni dijagram:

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

1. Provjerite točnost modela:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Točnost ovog modela nije baš dobra, a oblik klastera daje vam naslutiti zašto. 

    ![clusters](../../../../translated_images/hr/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/hr/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varijanca

Varijanca se definira kao „prosjek kvadrata razlika od srednje vrijednosti” [(Izvor)](https://www.mathsisfun.com/data/standard-deviation.html). U kontekstu ovog problema klasterizacije, to se odnosi na podatke čije vrijednosti previše odstupaju od srednje vrijednosti. 

✅ Ovo je odličan trenutak da razmislite o svim načinima na koje biste mogli riješiti taj problem. Dodatno prilagoditi podatke? Upotrijebiti druge stupce? Upotrijebiti drugi algoritam? Savjet: pokušajte [skalirati podatke](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) kako biste ih normalizirali, a zatim isprobajte druge stupce.

> Isprobajte ovaj „[kalkulator varijance](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)” da biste bolje razumjeli taj pojam.

---

## 🚀Izazov

Provedite neko vrijeme radeći u ovoj bilježnici i mijenjajući parametre. Možete li poboljšati točnost modela dodatnim čišćenjem podataka (primjerice, uklanjanjem odstupajućih vrijednosti)? Možete upotrijebiti težine kako biste određenim uzorcima podataka dali veću važnost. Što još možete učiniti da biste dobili bolje klastere?

Savjet: pokušajte skalirati podatke. U bilježnici se nalazi zakomentirani kod koji dodaje standardno skaliranje kako bi rasponi vrijednosti u stupcima bili međusobno sličniji. Vidjet ćete da se „pregib” na grafikonu lakta izravnava, iako se siluetni rezultat smanjuje. To je zato što neskalirani podaci daju veću važnost podacima s manjom varijancom. Pročitajte nešto više o ovom problemu [ovdje](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Kviz nakon lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Ponavljanje i samostalno učenje

Pogledajte K-Means simulator [kao što je ovaj](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Ovim alatom možete vizualizirati uzorke podataka i odrediti njihove centroide. Možete mijenjati nasumičnost podataka, broj klastera i broj centroida. Pomaže li vam to shvatiti kako se podaci mogu grupirati?

Pogledajte i [ovaj priručnik o metodi K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) sa Stanforda.

## Zadatak

[Isprobajte različite metode klasterizacije](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->