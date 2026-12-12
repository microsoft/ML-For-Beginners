# Shlukování K-Means

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/29)

V této lekci se naučíte vytvářet shluky pomocí knihovny Scikit-learn a datové sady nigerijské hudby, kterou jste importovali dříve. Seznámíme se se základy shlukování metodou K-Means. Mějte na paměti, že jak jste se dozvěděli v předchozí lekci, existuje mnoho způsobů práce se shluky a zvolená metoda závisí na vašich datech. Vyzkoušíme K-Means, protože jde o nejběžnější techniku shlukování. Pusťme se do toho!

Seznámíte se s těmito pojmy:

- Skóre siluety
- Metoda lokte
- Setrvačnost
- Rozptyl

## Úvod

[Shlukování metodou K-Means](https://wikipedia.org/wiki/K-means_clustering) je metoda odvozená z oblasti zpracování signálů. Používá se k rozdělení a seskupení dat do „k“ shluků na základě řady pozorování. Každé pozorování pomáhá zařadit daný datový bod do shluku s nejbližším „průměrem“, tedy středovým bodem shluku.

Shluky lze znázornit jako [Voroného diagramy](https://wikipedia.org/wiki/Voronoi_diagram), které obsahují bod (neboli „semeno“) a oblast, která mu odpovídá. 

![Voroného diagram](../../../../translated_images/cs/voronoi.1dc1613fb0439b95.webp)

> infografika od [Jen Looper](https://twitter.com/jenlooper)

Proces shlukování K-Means [probíhá ve třech krocích](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmus vybere ze sady dat k středových bodů. Poté cyklicky opakuje následující kroky:
    1. Přiřadí každý vzorek k nejbližšímu centroidu.
    2. Vytvoří nové centroidy tak, že vypočítá průměrnou hodnotu všech vzorků přiřazených k předchozím centroidům.
    3. Poté vypočítá rozdíl mezi novými a starými centroidy a opakuje postup, dokud se centroidy neustálí.

Jednou z nevýhod metody K-Means je, že musíte určit hodnotu „k“, tedy počet centroidů. Naštěstí lze pomocí „metody lokte“ odhadnout vhodnou výchozí hodnotu „k“. Za chvíli si ji vyzkoušíte.

## Předpoklady

V této lekci budete pracovat se souborem [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) , který obsahuje import dat a jejich předběžné vyčištění z předchozí lekce.

## Cvičení – příprava

Nejprve se znovu podívejte na data o skladbách.

1. Vytvořte krabicový graf a zavolejte `boxplot()` pro každý sloupec:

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

    V těchto datech je trochu šumu: když se na jednotlivé sloupce podíváte v podobě krabicového grafu, uvidíte odlehlé hodnoty.

    ![outliers](../../../../translated_images/cs/boxplots.8228c29dabd0f292.webp)

Mohli byste projít datovou sadu a tyto odlehlé hodnoty odstranit, ale dat by pak zbylo poměrně málo.

1. Prozatím vyberte sloupce, které použijete pro cvičení se shlukováním. Zvolte sloupce s podobným rozsahem hodnot a zakódujte `artist_top_genre` sloupec jako číselná data:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Teď je potřeba vybrat, na kolik shluků se zaměříte. Víte, že jsme z datové sady vyčlenili 3 žánry skladeb, takže zkusme 3:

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

1. Pomocí tohoto pole vypočítejte „skóre siluety“:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Skóre siluety

Snažte se dosáhnout skóre siluety co nejbližšího hodnotě 1. Skóre se pohybuje od -1 do 1. Pokud je rovno 1, je shluk hustý a dobře oddělený od ostatních shluků. Hodnota blízká 0 představuje překrývající se shluky, jejichž vzorky leží velmi blízko rozhodovací hranice sousedních shluků. [(Zdroj)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Naše skóre je **.53**, , tedy přesně uprostřed. To naznačuje, že naše data nejsou pro tento typ shlukování příliš vhodná, ale pokračujme.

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

    Několik částí kódu si zaslouží vysvětlení.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metoda lokte

Dříve jste usoudili, že vzhledem k tomu, že se zaměřujete na 3 žánry skladeb, měli byste zvolit 3 shluky. Je to ale skutečně tak?

1. Ověřte to pomocí „metody lokte“.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Použijte `wcss` proměnnou, kterou jste vytvořili v předchozím kroku, a vytvořte graf ukazující, kde se nachází „ohyb“ lokte, který označuje optimální počet shluků. Možná **je** 3!

    ![elbow method](../../../../translated_images/cs/elbow.72676169eed744ff.webp)

## Cvičení – zobrazení shluků

1. Zkuste postup zopakovat, tentokrát nastavte tři shluky a zobrazte je v bodovém grafu:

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

Rozptyl je definován jako „průměr druhých mocnin odchylek od průměru“ [(Zdroj)](https://www.mathsisfun.com/data/standard-deviation.html). V souvislosti s tímto problémem shlukování jde o to, že hodnoty v naší datové sadě mají sklon příliš se odchylovat od průměru. 

✅ Teď je skvělá chvíle zamyslet se nad způsoby, jak byste tento problém mohli napravit. Ještě trochu upravit data? Použít jiné sloupce? Použít jiný algoritmus? Nápověda: zkuste [škálovat svá data](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) a normalizovat je a otestovat jiné sloupce.

> Vyzkoušejte tuto „[kalkulačku rozptylu](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)“, abyste tomuto pojmu lépe porozuměli.

---

## 🚀 Výzva

Věnujte chvíli práci s tímto notebookem a upravujte parametry. Dokážete zvýšit přesnost modelu důkladnějším vyčištěním dat (například odstraněním odlehlých hodnot)? K přiřazení větší váhy určitým vzorkům dat můžete použít váhy. Co dalšího můžete udělat pro vytvoření lepších shluků?

Nápověda: zkuste data škálovat. V notebooku je zakomentovaný kód, který přidá standardní škálování a více sjednotí rozsahy hodnot ve sloupcích dat. Zjistíte, že zatímco skóre siluety klesne, „ohyb“ v grafu lokte se vyhladí. Důvodem je, že při ponechání dat bez škálování mají data s menším rozptylem větší váhu. Přečtěte si o tomto problému více [zde](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Opakování a samostudium

Podívejte se na simulátor K-Means [třeba tento](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Pomocí tohoto nástroje můžete vizualizovat vzorové datové body a určit jejich centroidy. Můžete upravovat náhodnost dat, počet shluků i počet centroidů. Pomůže vám to získat představu o tom, jak lze data seskupit?

Podívejte se také na [tento materiál o metodě K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) ze Stanfordu.

## Úkol

[Vyzkoušejte různé metody shlukování](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->