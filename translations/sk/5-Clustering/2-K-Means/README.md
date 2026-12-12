# Zhlukovanie pomocou K-Means

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/29)

V tejto lekcii sa naučíte vytvárať zhluky pomocou knižnice Scikit-learn a súboru údajov o nigérijskej hudbe, ktorý ste importovali v predchádzajúcej lekcii. Preberieme základy zhlukovania pomocou algoritmu K-Means. Majte na pamäti, že ako ste sa dozvedeli v predchádzajúcej lekcii, so zhlukmi možno pracovať rôznymi spôsobmi a výber metódy závisí od vašich údajov. Vyskúšame K-Means, pretože ide o najbežnejšiu techniku zhlukovania. Pustime sa do toho!

Pojmy, s ktorými sa oboznámite:

- Silhouette skóre
- Metóda lakťovej krivky
- Inercia
- Variancia

## Úvod

[Zhlukovanie pomocou K-Means](https://wikipedia.org/wiki/K-means_clustering) je metóda odvodená z oblasti spracovania signálov. Používa sa na rozdelenie a zoskupenie dát do „k“ zhlukov na základe série pozorovaní. Každé pozorovanie slúži na priradenie daného dátového bodu k najbližšiemu „priemeru“, čiže k stredovému bodu zhluku.

Zhluky možno znázorniť pomocou [Voroného diagramov](https://wikipedia.org/wiki/Voronoi_diagram), ktoré obsahujú bod (alebo „seed“) a jeho príslušnú oblasť. 

![Voroného diagram](../../../../translated_images/sk/voronoi.1dc1613fb0439b95.webp)

> infografika od [Jen Looper](https://twitter.com/jenlooper)

Proces zhlukovania pomocou K-Means [prebieha v troch krokoch](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmus vyberie k stredových bodov zo vzorky údajov. Potom opakuje nasledujúce kroky:
    1. Každú vzorku priradí k najbližšiemu centroidu.
    2. Vytvorí nové centroidy výpočtom priemernej hodnoty všetkých vzoriek priradených k predchádzajúcim centroidom.
    3. Potom vypočíta rozdiel medzi novými a pôvodnými centroidmi a opakuje postup, kým sa poloha centroidov neustáli.

Jednou z nevýhod K-Means je, že musíte určiť hodnotu „k“, teda počet centroidov. Našťastie vám „metóda lakťovej krivky“ pomôže odhadnúť vhodnú počiatočnú hodnotu „k“. O chvíľu si ju vyskúšate.

## Predpoklady

V tejto lekcii budete pracovať so súborom [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) , ktorý obsahuje import údajov a ich základné čistenie z predchádzajúcej lekcie.

## Cvičenie – príprava

Najprv sa znova pozrite na údaje o skladbách.

1. Vytvorte krabicový graf pomocou volania `boxplot()` pre každý stĺpec:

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

    Tieto údaje sú trochu zašumené: keď sa na každý stĺpec pozriete ako na krabicový graf, uvidíte odľahlé hodnoty.

    ![outliers](../../../../translated_images/sk/boxplots.8228c29dabd0f292.webp)

Mohli by ste prejsť celý súbor údajov a odstrániť tieto odľahlé hodnoty, ale zostalo by vám len veľmi málo údajov.

1. Zatiaľ si vyberte stĺpce, ktoré použijete pri cvičení so zhlukovaním. Vyberte tie, ktoré majú podobné rozsahy, a zakódujte stĺpec `artist_top_genre` ako číselné údaje:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Teraz si musíte vybrať, na koľko zhlukov sa zameriate. Viete, že v súbore údajov sme vyčlenili 3 hudobné žánre, preto skúsme použiť 3:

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

Vypíše sa pole s predpovedanými zhlukmi (0, 1 alebo 2) pre každý riadok dátového rámca.

1. Pomocou tohto poľa vypočítajte „silhouette skóre“:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Silhouette skóre

Hľadajte silhouette skóre čo najbližšie k hodnote 1. Toto skóre sa pohybuje od -1 do 1. Ak je rovné 1, zhluk je kompaktný a dobre oddelený od ostatných zhlukov. Hodnota blízka 0 predstavuje prekrývajúce sa zhluky, ktorých vzorky ležia veľmi blízko rozhodovacej hranice susedných zhlukov. [(Zdroj)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Naše skóre je **.53**, teda presne v strede. Znamená to, že naše údaje nie sú na tento typ zhlukovania obzvlášť vhodné, ale pokračujme.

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

    Niekoľko častí si zaslúži bližšie vysvetlenie.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metóda lakťovej krivky

Predtým ste usúdili, že keďže ste sa zamerali na 3 hudobné žánre, mali by ste vybrať 3 zhluky. Je to však naozaj tak?

1. Overte to pomocou „metódy lakťovej krivky“.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Použite `wcss` premennú, ktorú ste vytvorili v predchádzajúcom kroku, a vytvorte graf, ktorý ukáže, kde sa nachádza „ohyb“ lakťovej krivky, označujúci optimálny počet zhlukov. Možno **je** 3!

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

    Presnosť tohto modelu nie je veľmi dobrá a tvar zhlukov naznačuje, prečo je to tak. 

    ![clusters](../../../../translated_images/sk/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/sk/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Variancia

Variancia sa definuje ako „priemer štvorcov rozdielov od priemeru“ [(Zdroj)](https://www.mathsisfun.com/data/standard-deviation.html). V kontexte tohto problému zhlukovania ide o to, že hodnoty v našom súbore údajov sa od priemeru odchyľujú o niečo viac, než by mali. 

✅ Toto je skvelá chvíľa zamyslieť sa nad tým, ako by ste mohli problém vyriešiť. Ešte trochu upraviť údaje? Použiť iné stĺpce? Iný algoritmus? Pomôcka: skúste [škálovať údaje](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) a normalizovať ich, potom otestujte ďalšie stĺpce.

> Vyskúšajte túto „[kalkulačku variancie](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)“, aby ste tomuto pojmu lepšie porozumeli.

---

## 🚀 Výzva

Venujte nejaký čas práci s týmto notebookom a upravujte parametre. Dokážete zlepšiť presnosť modelu dôkladnejším čistením údajov (napríklad odstránením odľahlých hodnôt)? Môžete použiť váhy, aby ste niektorým vzorkám údajov prisúdili väčšiu váhu. Čo ďalšie môžete urobiť, aby ste vytvorili lepšie zhluky?

Pomôcka: skúste škálovať údaje. V notebooku je zakomentovaný kód, ktorý pridáva štandardné škálovanie, aby sa rozsahy stĺpcov s údajmi viac podobali. Zistíte, že hoci silhouette skóre klesne, „zlom“ v grafe lakťovej krivky sa vyhladí. Je to preto, že pri neškálovaných údajoch majú údaje s menšou varianciou väčšiu váhu. Viac o tomto probléme si môžete prečítať [tu](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Opakovanie a samoštúdium

Pozrite si simulátor K-Means [napríklad tento](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Tento nástroj vám umožní vizualizovať ukážkové dátové body a určiť ich centroidy. Môžete upravovať náhodnosť údajov, počet zhlukov aj počet centroidov. Pomôže vám to pochopiť, ako možno údaje zoskupovať?

Pozrite si aj [tento materiál o K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) zo Stanfordu.

## Zadanie

[Vyskúšajte rôzne metódy zhlukovania](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->