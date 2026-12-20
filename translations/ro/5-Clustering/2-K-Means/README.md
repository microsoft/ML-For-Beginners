# gruparea K-Means

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/29)

În această lecție, vei învăța cum să creezi clustere folosind Scikit-learn și setul de date despre muzica nigeriană pe care l-ai importat mai devreme. Vom aborda noțiunile de bază ale grupării K-Means. Reține că, așa cum ai învățat în lecția anterioară, există multe moduri de a lucra cu clustere, iar metoda pe care o folosești depinde de datele tale. Vom încerca K-Means, deoarece este cea mai răspândită tehnică de grupare. Să începem!

Termeni pe care îi vei învăța:

- Scorul silhouette
- Metoda cotului
- Inerția
- Varianța

## Introducere

[Gruparea K-Means](https://wikipedia.org/wiki/K-means_clustering) este o metodă provenită din domeniul procesării semnalelor. Este folosită pentru a împărți și repartiza grupuri de date în „k” clustere, folosind o serie de observații. Fiecare observație contribuie la gruparea unui anumit punct de date în jurul celei mai apropiate „medii”, adică punctul central al unui cluster.

Clusterele pot fi vizualizate sub forma unor [diagrame Voronoi](https://wikipedia.org/wiki/Voronoi_diagram), care includ un punct (sau o „sămânță”) și regiunea corespunzătoare acesteia. 

![diagramă Voronoi](../../../../translated_images/ro/voronoi.1dc1613fb0439b95.webp)

> infografic realizat de [Jen Looper](https://twitter.com/jenlooper)

Procesul de grupare K-Means [se desfășoară în trei pași](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algoritmul selectează k puncte centrale prin eșantionare din setul de date. Apoi, repetă următorii pași:
    1. Atribuie fiecare eșantion celui mai apropiat centroid.
    2. Creează centrioli noi calculând media tuturor eșantioanelor atribuite centroidilor anteriori.
    3. Apoi calculează diferența dintre centriolozii noi și cei vechi și repetă procesul până când centriolozii se stabilizează.

Unul dintre dezavantajele utilizării K-Means este că trebuie să stabilești „k”, adică numărul de centrioli. Din fericire, „metoda cotului” te ajută să estimezi o valoare inițială potrivită pentru „k”. O vei încerca în curând.

## Cerință preliminară

În această lecție, vei lucra în fișierul [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) care include importul datelor și curățarea preliminară pe care le-ai făcut în lecția trecută.

## Exercițiu - pregătire

Începe prin a arunca din nou o privire asupra datelor despre melodii.

1. Creează un boxplot, apelând `boxplot()` pentru fiecare coloană:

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

    Aceste date sunt puțin zgomotoase: dacă observi fiecare coloană sub forma unui boxplot, poți vedea valorile aberante.

    ![outliers](../../../../translated_images/ro/boxplots.8228c29dabd0f292.webp)

Ai putea parcurge setul de date și elimina aceste valori aberante, dar astfel ai obține un set de date destul de redus.

1. Deocamdată, alege coloanele pe care le vei folosi în exercițiul de grupare. Alege coloane cu intervale similare și codifică `artist_top_genre` coloana ca date numerice:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Acum trebuie să alegi câte clustere urmărești. Știi că am separat 3 genuri muzicale din setul de date, așa că hai să încercăm cu 3:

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

Vei vedea afișată o matrice cu clusterele prezise (0, 1 sau 2) pentru fiecare rând al dataframe-ului.

1. Folosește această matrice pentru a calcula un „scor silhouette”:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Scor silhouette

Urmărește un scor silhouette cât mai apropiat de 1. Scorul variază între -1 și 1; dacă este 1, clusterul este dens și bine separat de celelalte clustere. O valoare apropiată de 0 indică suprapunerea clusterelor, cu eșantioane foarte aproape de limita de decizie a clusterelor învecinate. [(Sursă)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Scorul nostru este **.53**, așadar, chiar la mijloc. Acest lucru indică faptul că datele noastre nu sunt deosebit de potrivite pentru acest tip de grupare, dar să continuăm.

### Exercițiu - construirea unui model

1. Importă `KMeans` și începe procesul de grupare.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Există câteva aspecte care merită explicate.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metoda cotului

Anterior, ai dedus că, deoarece ai vizat 3 genuri muzicale, ar trebui să alegi 3 clustere. Dar chiar așa stau lucrurile?

1. Folosește „metoda cotului” pentru a te asigura.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Folosește variabila `wcss` pe care ai creat-o la pasul anterior pentru a genera un grafic care arată unde se află „cotul”, indicând numărul optim de clustere. Poate că **este** 3!

    ![elbow method](../../../../translated_images/ro/elbow.72676169eed744ff.webp)

## Exercițiu - afișarea clusterelor

1. Repetă procesul, de data aceasta setând trei clustere, și afișează clusterele într-o diagramă de dispersie:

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

## Varianța

Varianța este definită ca „media diferențelor pătratice față de medie” [(Sursă)](https://www.mathsisfun.com/data/standard-deviation.html). În contextul acestei probleme de grupare, se referă la faptul că valorile din setul nostru de date tind să se abată puțin prea mult de la medie. 

✅ Acesta este un moment excelent să te gândești la toate modurile în care ai putea corecta această problemă. Ajustează puțin mai mult datele? Folosește alte coloane? Încearcă un alt algoritm? Indiciu: încearcă [să scalezi datele](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) pentru a le normaliza și a testa alte coloane.

> Încearcă acest „[calculator de varianță](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)” pentru a înțelege mai bine conceptul.

---

## 🚀Provocare

Petrece ceva timp în acest notebook, modificând parametrii. Poți îmbunătăți acuratețea modelului curățând mai mult datele (eliminând, de exemplu, valorile aberante)? Poți folosi ponderi pentru a acorda o importanță mai mare anumitor eșantioane de date. Ce altceva poți face pentru a crea clustere mai bune?

Indiciu: încearcă să scalezi datele. În notebook există cod comentat care adaugă scalarea standard, astfel încât intervalele coloanelor de date să fie mai asemănătoare. Vei observa că, deși scorul silhouette scade, „cotul” din grafic se atenuează. Asta se întâmplă deoarece, dacă lași datele fără scalare, datele cu varianță mai mică au o pondere mai mare. Citește mai multe despre această problemă [aici](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Recapitulare și studiu individual

Aruncă o privire asupra unui simulator K-Means [cum ar fi acesta](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Poți folosi acest instrument pentru a vizualiza punctele de date de exemplu și pentru a le determina centroizii. Poți modifica aleatorietatea datelor, numărul de clustere și numărul de centroizi. Te ajută acest lucru să-ți faci o idee despre cum pot fi grupate datele?

De asemenea, aruncă o privire asupra [acestui material despre K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) de la Stanford.

## Temă

[Încearcă diferite metode de grupare](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->