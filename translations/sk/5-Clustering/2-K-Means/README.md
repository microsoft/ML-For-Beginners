# Zhlukovanie K-Means

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/29)

V tejto lekcii sa naučíte vytvárať zhluky pomocou nástroja Scikit-learn a súboru údajov o nigérijskej hudbe, ktorý ste importovali v predchádzajúcej lekcii. Preberieme základy zhlukovania pomocou algoritmu K-Means. Majte na pamäti, že ako ste sa dozvedeli v predchádzajúcej lekcii, so zhlukmi sa dá pracovať mnohými spôsobmi a výber metódy závisí od vašich údajov. Vyskúšame K-Means, pretože ide o najbežnejšiu techniku zhlukovania. Pustime sa do toho!

Pojmy, s ktorými sa oboznámite:

- Siluetové skóre
- Metóda lakťa
- Inercia
- Rozptyl

## Úvod

[Zhlukovanie K-Means](https://wikipedia.org/wiki/K-means_clustering) je metóda odvodená z oblasti spracovania signálov. Používa sa na rozdelenie a rozčlenenie skupín údajov do „k“ zhlukov na základe série pozorovaní. Každé pozorovanie priradí daný dátový bod k najbližšiemu „priemeru“, teda stredu zhluku.

Zhluky možno znázorniť ako [Voroného diagramy](https://wikipedia.org/wiki/Voronoi_diagram), ktoré obsahujú bod (alebo „seed“) a jeho zodpovedajúcu oblasť. 

![voroného diagramu](../../../../translated_images/sk/voronoi.1dc1613fb0439b95.webp)

> infografika od [Jen Looper](https://twitter.com/jenlooper)

Proces zhlukovania K-Means [prebieha v troch krokoch](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmus vyberie k stredových bodov náhodným výberom zo súboru údajov. Potom opakuje tieto kroky:
    1. Každú vzorku priradí k najbližšiemu centroidu.
    2. Vytvorí nové centroidy vypočítaním priemernej hodnoty všetkých vzoriek priradených k predchádzajúcim centroidom.
    3. Potom vypočíta rozdiel medzi novými a starými centroidmi a opakuje postup, až kým sa centroidy neustália.

Jednou z nevýhod K-Means je, že musíte určiť hodnotu „k“, teda počet centroidov. Našťastie vám „metóda lakťa“ pomôže odhadnúť vhodnú počiatočnú hodnotu „k“. O chvíľu si ju vyskúšate.

## Predpoklady

V tejto lekcii budete pracovať so súborom [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) obsahujúcim import údajov a predbežné čistenie, ktoré ste vykonali v predchádzajúcej lekcii.

## Cvičenie – príprava

Najprv sa znova pozrite na údaje o skladbách.

1. Vytvorte krabicový graf a zavolajte `boxplot()` pre každý stĺpec:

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

    Tieto údaje sú trochu zašumené: keď sa na každý stĺpec pozriete v krabicovom grafe, uvidíte odľahlé hodnoty.

    ![outliers](../../../../translated_images/sk/boxplots.8228c29dabd0f292.webp)

Mohli by ste prejsť celý súbor údajov a tieto odľahlé hodnoty odstrániť, ale zostalo by vám len veľmi málo údajov.

1. Zatiaľ si vyberte, ktoré stĺpce použijete na cvičenie so zhlukovaním. Vyberte tie s podobným rozsahom hodnôt a zakódujte `artist_top_genre` stĺpec ako číselné údaje:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Teraz si musíte vybrať, na koľko zhlukov sa zamerať. Viete, že sme zo súboru údajov vyčlenili 3 hudobné žánre, takže vyskúšajme 3:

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

Zobrazí sa pole s predpovedanými zhlukmi (0, 1 alebo 2) pre každý riadok dátového rámca.

1. Pomocou tohto poľa vypočítajte „siluetové skóre“:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Siluetové skóre

Hľadajte siluetové skóre bližšie k hodnote 1. Toto skóre sa pohybuje od -1 do 1. Ak je rovné 1, zhluk je hustý a dobre oddelený od ostatných zhlukov. Hodnota blízka 0 označuje prekrývajúce sa zhluky, ktorých vzorky sú veľmi blízko rozhodovacej hranice susedných zhlukov. [(Zdroj)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Naše skóre je **.53**, teda presne uprostred. To naznačuje, že naše údaje nie sú pre tento typ zhlukovania obzvlášť vhodné, ale pokračujme.

### Cvičenie – vytvorenie modelu

1. Importujte `KMeans` a spustite proces zhlukovania.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Niekoľko častí si zaslúži vysvetlenie.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metóda lakťa

Predtým ste usúdili, že keďže sa zameriavate na 3 hudobné žánre, mali by ste zvoliť 3 zhluky. Je to však naozaj tak?

1. Overte si to pomocou „metódy lakťa“.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Použite `wcss` premennú, ktorú ste vytvorili v predchádzajúcom kroku, na zostavenie grafu znázorňujúceho, kde sa nachádza „ohyb“ lakťa, ktorý označuje optimálny počet zhlukov. Možno to **je** 3!

    ![elbow method](../../../../translated_images/sk/elbow.72676169eed744ff.webp)

## Cvičenie – zobrazenie zhlukov

1. Zopakujte postup, tentoraz nastavte tri zhluky a zobrazte ich v bodovom grafe:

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

1. Skontrolujte presnosť modelu:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Presnosť tohto modelu nie je veľmi dobrá a tvar zhlukov napovedá prečo. 

    ![clusters](../../../../translated_images/sk/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/sk/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Rozptyl

Rozptyl sa definuje ako „priemer druhých mocnín rozdielov od priemeru“ [(Zdroj)](https://www.mathsisfun.com/data/standard-deviation.html). V kontexte tohto problému so zhlukovaním to znamená, že hodnoty v našom súbore údajov sa od priemeru odchyľujú o niečo viac, než by mali. 

✅ Toto je skvelá chvíľa zamyslieť sa nad všetkými spôsobmi, ako by ste mohli tento problém vyriešiť. Ešte trochu upraviť údaje? Použiť iné stĺpce? Použiť iný algoritmus? Tip: Skúste [škálovať údaje](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) a normalizovať ich; otestujte aj ďalšie stĺpce.

> Vyskúšajte túto „[kalkulačku rozptylu](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)“, aby ste lepšie porozumeli tomuto pojmu.

---

## 🚀Výzva

Venujte trochu času práci s týmto notebookom a experimentujte s parametrami. Dokážete zlepšiť presnosť modelu dôkladnejším čistením údajov (napríklad odstránením odľahlých hodnôt)? Môžete použiť váhy a priradiť niektorým vzorkám údajov väčšiu váhu. Čo ďalšie môžete urobiť, aby ste vytvorili lepšie zhluky?

Tip: Skúste údaje škálovať. V notebooku je zakomentovaný kód, ktorý pridáva štandardné škálovanie, aby mali stĺpce údajov podobnejší rozsah hodnôt. Zistíte, že hoci sa siluetové skóre zníži, „záhyb“ v grafe lakťa sa vyhladí. Je to preto, že neškálované údaje dávajú väčšiu váhu údajom s menším rozptylom. Viac sa o tomto probléme dočítate [tu](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Opakovanie a samostatné štúdium

Pozrite si simulátor K-Means [napríklad tento](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Pomocou tohto nástroja môžete znázorniť vzorové dátové body a určiť ich centroidy. Môžete upraviť náhodnosť údajov, počet zhlukov aj počet centroidov. Pomáha vám to pochopiť, ako možno údaje zoskupiť?

Pozrite si aj [tento materiál o K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) zo Stanfordu.

## Zadanie

[Vyskúšajte rôzne metódy zhlukovania](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->