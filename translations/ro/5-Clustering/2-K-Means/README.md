# Gruparea K-Means

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/29)

În această lecție, vei învăța cum să creezi clustere folosind Scikit-learn și setul de date despre muzica nigeriană pe care l-ai importat mai devreme. Vom trece în revistă elementele de bază ale grupării K-Means. Reține că, după cum ai învățat în lecția anterioară, există multe moduri de a lucra cu clustere, iar metoda pe care o folosești depinde de datele tale. Vom încerca K-Means, fiindcă este cea mai comună tehnică de grupare. Să începem!

Termeni despre care vei învăța:

- Scorul Silhouette
- Metoda cotului
- Inerție
- Varianță

## Introducere

[Gruparea K-Means](https://wikipedia.org/wiki/K-means_clustering) este o metodă derivată din domeniul procesării semnalelor. Este folosită pentru a împărți și a repartiza grupuri de date în „k” clustere, folosind o serie de observații. Fiecare observație contribuie la gruparea unui anumit punct de date cu cea mai apropiată „medie” sau cu punctul central al unui cluster.

Clusterele pot fi vizualizate ca [diagrame Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), care includ un punct (sau „sămânță”) și regiunea corespunzătoare acestuia. 

![diagramă Voronoi](../../../../translated_images/ro/voronoi.1dc1613fb0439b95.webp)

> infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

Procesul de grupare K-Means [se desfășoară în trei pași](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmul selectează k puncte centrale prin eșantionare din setul de date. Apoi, repetă următorii pași:
    1. Atribuie fiecare eșantion celui mai apropiat centroid.
    2. Creează centroizi noi calculând media valorilor tuturor eșantioanelor atribuite centroidului anterior.
    3. Apoi, calculează diferența dintre centroizii noi și cei vechi și repetă procesul până când centroizii se stabilizează.

Un dezavantaj al utilizării K-Means este că trebuie să stabilești „k”, adică numărul de centroizi. Din fericire, „metoda cotului” ajută la estimarea unei valori inițiale potrivite pentru „k”. O vei încerca în curând.

## Cerință preliminară

În această lecție vei lucra în fișierul [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) care include importul datelor și curățarea preliminară pe care le-ai făcut în lecția anterioară.

## Exercițiu – pregătire

Începe prin a revedea datele despre melodii.

1. Creează o diagramă boxplot, apelând `boxplot()` pentru fiecare coloană:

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

    Aceste date sunt puțin zgomotoase: observând fiecare coloană sub forma unei diagrame boxplot, poți vedea valorile aberante.

    ![outliers](../../../../translated_images/ro/boxplots.8228c29dabd0f292.webp)

Ai putea parcurge setul de date și elimina aceste valori aberante, dar astfel datele ar deveni destul de limitate.

1. Deocamdată, alege coloanele pe care le vei folosi în exercițiul de grupare. Alege coloane cu intervale similare și codifică `artist_top_genre` coloana ca date numerice:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Acum trebuie să alegi numărul de clustere vizat. Știi că am extras din setul de date 3 genuri muzicale, așa că hai să încercăm cu 3:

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

Vezi un tablou de valori afișat, cu clusterele prezise (0, 1 sau 2) pentru fiecare rând al dataframe-ului.

1. Folosește acest tablou pentru a calcula un „scor Silhouette”:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Scorul Silhouette

Urmărește un scor Silhouette cât mai apropiat de 1. Acest scor variază de la -1 la 1, iar dacă este 1, clusterul este dens și bine separat de celelalte clustere. O valoare apropiată de 0 indică clustere suprapuse, cu eșantioane foarte aproape de limita de decizie a clusterelor învecinate. [(Sursă)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Scorul nostru este **.53**, așadar, chiar la mijloc. Asta indică faptul că datele noastre nu sunt deosebit de potrivite pentru acest tip de grupare, dar să continuăm.

### Exercițiu – construiește un model

1. Importă `KMeans` și începe procesul de grupare.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Câteva aspecte de aici merită explicate.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metoda cotului

Mai devreme, ai presupus că, deoarece ai vizat 3 genuri muzicale, ar trebui să alegi 3 clustere. Dar oare așa stau lucrurile?

1. Folosește „metoda cotului” pentru a te asigura.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Folosește `wcss` variabila pe care ai creat-o la pasul anterior pentru a genera o diagramă care arată unde se află „îndoirea” cotului, indicând numărul optim de clustere. Poate că **este** 3!

    ![elbow method](../../../../translated_images/ro/elbow.72676169eed744ff.webp)

## Exercițiu – afișează clusterele

1. Încearcă din nou procesul, de data aceasta setând trei clustere, și afișează-le într-o diagramă de dispersie:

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

1. Verifică acuratețea modelului:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Acuratețea acestui model nu este prea bună, iar forma clusterelor îți oferă un indiciu despre motiv. 

    ![clusters](../../../../translated_images/ro/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/ro/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Varianță

Varianța este definită ca „media diferențelor pătratice față de medie” [(Sursă)](https://www.mathsisfun.com/data/standard-deviation.html). În contextul acestei probleme de grupare, se referă la faptul că valorile din setul nostru de date tind să se abată puțin prea mult de la medie. 

✅ Este un moment potrivit să te gândești la toate modalitățile prin care ai putea corecta această problemă. Ajustează puțin mai mult datele? Folosește alte coloane? Folosește un alt algoritm? Indiciu: încearcă [să scalezi datele](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) pentru a le normaliza și testează alte coloane.

> Încearcă acest „[calculator de varianță](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)” pentru a înțelege mai bine conceptul.

---

## 🚀Provocare

Petrece ceva timp cu acest notebook și ajustează parametrii. Poți îmbunătăți acuratețea modelului curățând mai mult datele (de exemplu, eliminând valorile aberante)? Poți folosi ponderi pentru a acorda o importanță mai mare anumitor eșantioane de date. Ce altceva poți face pentru a crea clustere mai bune?

Indiciu: încearcă să scalezi datele. În notebook există cod comentat care adaugă scalarea standard, pentru ca intervalele valorilor din coloane să fie mai apropiate. Vei observa că, deși scorul Silhouette scade, „cotul” din grafic se netezește. Asta se întâmplă deoarece, dacă datele nu sunt scalate, datele cu varianță mai mică au o pondere mai mare. Citește mai multe despre această problemă [aici](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Recapitulare și studiu individual

Aruncă o privire la un simulator K-Means [precum acesta](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Poți folosi acest instrument pentru a vizualiza puncte de date eșantion și pentru a le determina centroizii. Poți modifica caracterul aleatoriu al datelor, numărul de clustere și numărul de centroizi. Te ajută să înțelegi cum pot fi grupate datele?

De asemenea, aruncă o privire la [acest material despre K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) de la Stanford.

## Temă

[Încearcă diferite metode de grupare](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->