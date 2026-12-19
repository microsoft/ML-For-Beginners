# Shlukování pomocí K-Means

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/29)

V této lekci se naučíte vytvářet shluky pomocí knihovny Scikit-learn a datové sady nigerijské hudby, kterou jste importovali dříve. Probereme základy shlukování pomocí algoritmu K-Means. Mějte na paměti, že jak jste se dozvěděli v předchozí lekci, se shluky lze pracovat mnoha způsoby a použitá metoda závisí na vašich datech. Vyzkoušíme K-Means, protože jde o nejběžnější techniku shlukování. Pusťme se do toho!

Pojmy, které se naučíte:

- Siluetové skóre
- Metoda lokte
- Inercie
- Rozptyl

## Úvod

[Shlukování pomocí K-Means](https://wikipedia.org/wiki/K-means_clustering) je metoda odvozená z oblasti zpracování signálů. Používá se k rozdělení a seskupení dat do „k“ shluků na základě řady pozorování. Každé pozorování pomáhá přiřadit daný datový bod k nejbližšímu „průměru“, tedy ke středovému bodu shluku.

Shluky lze znázornit jako [Voroného diagramy](https://wikipedia.org/wiki/Voronoi_diagram), které obsahují bod (neboli „počáteční bod“) a oblast, která mu odpovídá. 

![voroného diagram](../../../../translated_images/cs/voronoi.1dc1613fb0439b95.webp)

> infografika od [Jen Looper](https://twitter.com/jenlooper)

Proces shlukování pomocí K-Means [probíhá ve třech krocích](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmus vybere ze sady dat náhodným vzorkováním k středových bodů. Poté opakuje následující kroky:
    1. Přiřadí každý vzorek k nejbližšímu centroidu.
    2. Vytvoří nové centroidy výpočtem průměrné hodnoty všech vzorků přiřazených k předchozím centroidům.
    3. Poté vypočítá rozdíl mezi novými a původními centroidy a postup opakuje, dokud se poloha centroidů neustálí.

Jednou z nevýhod použití K-Means je, že musíte určit hodnotu „k“, tedy počet centroidů. Naštěstí vám „metoda lokte“ pomůže odhadnout vhodnou počáteční hodnotu „k“. Za chvíli si ji vyzkoušíte.

## Předpoklady

V této lekci budete pracovat se souborem [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) který obsahuje import dat a jejich předběžné čištění z předchozí lekce.

## Cvičení – příprava

Nejprve se znovu podívejte na data o skladbách.

1. Vytvořte krabicový graf voláním `boxplot()` pro každý sloupec:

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

    Tato data jsou trochu zašuměná: když si jednotlivé sloupce zobrazíte jako krabicové grafy, uvidíte odlehlé hodnoty.

    ![outliers](../../../../translated_images/cs/boxplots.8228c29dabd0f292.webp)

Mohli byste projít datovou sadu a tyto odlehlé hodnoty odstranit, ale tím by se data značně zredukovala.

1. Prozatím vyberte, které sloupce použijete při cvičení se shlukováním. Zvolte sloupce s podobnými rozsahy a zakódujte `artist_top_genre` sloupec jako číselná data:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Teď musíte určit, na kolik shluků se zaměříte. Víte, že jsme v datové sadě vyčlenili 3 hudební žánry, takže vyzkoušejme 3:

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

Zobrazí se pole s předpovězenými shluky (0, 1 nebo 2) pro každý řádek datového rámce.

1. Pomocí tohoto pole vypočítejte „siluetové skóre“:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Siluetové skóre

Hledejte siluetové skóre blížící se hodnotě 1. Skóre se pohybuje od -1 do 1. Pokud je rovno 1, shluk je hustý a dobře oddělený od ostatních shluků. Hodnota blízká 0 představuje překrývající se shluky, jejichž vzorky leží velmi blízko rozhodovací hranice sousedních shluků. [(Zdroj)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Naše skóre je **.53**, tedy přesně uprostřed. To naznačuje, že naše data se pro tento typ shlukování příliš nehodí, ale pokračujme.

### Cvičení – vytvoření modelu

1. Importujte `KMeans` a spusťte proces shlukování.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Několik částí si zaslouží vysvětlení.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metoda lokte

Předpokládali jste, že byste měli zvolit 3 shluky, protože jste se zaměřili na 3 hudební žánry. Je tomu ale skutečně tak?

1. Ověřte to pomocí „metody lokte“.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Pomocí `wcss` proměnné, kterou jste vytvořili v předchozím kroku, vytvořte graf zobrazující, kde se nachází „zlom“ křivky lokte, který ukazuje optimální počet shluků. Možná jich **je** 3!

    ![elbow method](../../../../translated_images/cs/elbow.72676169eed744ff.webp)

## Cvičení – zobrazení shluků

1. Zopakujte postup, tentokrát nastavte tři shluky a zobrazte je jako bodový graf:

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

1. Ověřte přesnost modelu:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Přesnost tohoto modelu není příliš dobrá a tvar shluků napovídá proč. 

    ![clusters](../../../../translated_images/cs/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/cs/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Rozptyl

Rozptyl je definován jako „průměr druhých mocnin rozdílů od průměru“ [(Zdroj)](https://www.mathsisfun.com/data/standard-deviation.html). V kontextu tohoto problému shlukování označuje skutečnost, že se hodnoty v naší datové sadě mají tendenci příliš vzdalovat od průměru. 

✅ Teď je skvělá chvíle zamyslet se nad všemi způsoby, jak byste mohli tento problém vyřešit. Ještě trochu upravit data? Použít jiné sloupce? Zvolit jiný algoritmus? Nápověda: zkuste [škálovat data](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) , abyste je normalizovali, a otestujte jiné sloupce.

> Vyzkoušejte tuto „[kalkulačku rozptylu](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)“, abyste lépe pochopili tento pojem.

---

## 🚀Výzva

Věnujte nějaký čas zkoumání tohoto notebooku a úpravám parametrů. Dokážete zlepšit přesnost modelu důkladnějším vyčištěním dat (například odstraněním odlehlých hodnot)? Můžete pomocí vah přikládat některým vzorkům dat větší důležitost. Co dalšího můžete udělat, abyste vytvořili lepší shluky?

Nápověda: zkuste data škálovat. V notebooku najdete zakomentovaný kód, který přidává standardní škálování, aby se rozsahy hodnot v jednotlivých sloupcích více podobaly. Zjistíte, že siluetové skóre sice klesne, ale „zlom“ v grafu lokte se vyhladí. Je to proto, že neoškálovaná data dávají větší váhu údajům s menším rozptylem. Přečtěte si o tomto problému více [zde](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Opakování a samostudium

Podívejte se na simulátor K-Means [například tento](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Pomocí tohoto nástroje můžete vizualizovat vzorové datové body a určit jejich centroidy. Můžete upravovat náhodnost dat, počet shluků i počet centroidů. Pomůže vám to pochopit, jak lze data seskupovat?

Podívejte se také na [tento materiál o K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) ze Stanfordovy univerzity.

## Úkol

[Vyzkoušejte různé metody shlukování](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->