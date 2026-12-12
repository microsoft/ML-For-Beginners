# Klasteryzacja K-Means

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/29)

W tej lekcji dowiesz się, jak tworzyć klastry za pomocą Scikit-learn i zbioru danych o nigeryjskiej muzyce, który został zaimportowany wcześniej. Omówimy podstawy klasteryzacji metodą K-Means. Pamiętaj, że jak dowiedziałeś się w poprzedniej lekcji, istnieje wiele sposobów pracy z klastrami, a wybór metody zależy od danych. Spróbujemy użyć K-Means, ponieważ jest to najpopularniejsza technika klasteryzacji. Zaczynajmy!

Poznasz następujące pojęcia:

- Wynik silhouette
- Metoda łokcia
- Bezwładność
- Wariancja

## Wprowadzenie

[Klasteryzacja K-Means](https://wikipedia.org/wiki/K-means_clustering) to metoda wywodząca się z przetwarzania sygnałów. Służy do podziału danych na grupy i wyodrębniania „k” klastrów na podstawie serii obserwacji. Każda obserwacja pomaga przypisać dany punkt danych do najbliższej „średniej”, czyli punktu centralnego klastra.

Klastry można przedstawić jako [diagramy Woronoja](https://wikipedia.org/wiki/Voronoi_diagram), które obejmują punkt (lub „ziarno”) oraz odpowiadający mu obszar. 

![diagram Woronoja](../../../../translated_images/pl/voronoi.1dc1613fb0439b95.webp)

> infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

Proces klasteryzacji K-Means [przebiega w trzech etapach](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algorytm wybiera k punktów centralnych, losując je ze zbioru danych. Następnie wykonuje pętlę:
    1. Przypisuje każdą próbkę do najbliższego centroidu.
    2. Wyznacza nowe centroidy, obliczając średnią wartość wszystkich próbek przypisanych do poprzednich centroidów.
    3. Następnie oblicza różnicę między nowymi i poprzednimi centroidami i powtarza ten proces aż do ustabilizowania centroidów.

Jedną z wad K-Means jest to, że trzeba ustalić wartość „k”, czyli liczbę centroidów. Na szczęście „metoda łokcia” pomaga oszacować dobrą początkową wartość „k”. Za chwilę ją wypróbujesz.

## Wymagania wstępne

W tej lekcji będziesz pracować z plikiem [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) zawierającym import danych i wstępne czyszczenie, które wykonano w poprzedniej lekcji.

## Ćwiczenie — przygotowanie

Na początek przyjrzyj się ponownie danym dotyczącym utworów.

1. Utwórz wykres pudełkowy, wywołując `boxplot()` dla każdej kolumny:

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

    Te dane są nieco zaszumione: jeśli przyjrzysz się każdej kolumnie na wykresie pudełkowym, zobaczysz wartości odstające.

    ![outliers](../../../../translated_images/pl/boxplots.8228c29dabd0f292.webp)

Możesz przejrzeć zbiór danych i usunąć te wartości odstające, ale wtedy danych zostałoby bardzo niewiele.

1. Na razie wybierz kolumny, których użyjesz w ćwiczeniu z klasteryzacji. Wybierz te o podobnych zakresach wartości i zakoduj kolumnę `artist_top_genre` jako dane numeryczne:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Teraz musisz zdecydować, ile klastrów chcesz utworzyć. Wiadomo, że w zbiorze danych wyodrębniono 3 gatunki utworów, więc spróbujmy użyć 3 klastrów:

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

Zobaczysz wydrukowaną tablicę zawierającą przewidywane klastry (0, 1 lub 2) dla każdego wiersza ramki danych.

1. Użyj tej tablicy, aby obliczyć „wynik silhouette”:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Wynik silhouette

Wynik silhouette powinien być jak najbliższy 1. Przyjmuje wartości od -1 do 1. Wartość 1 oznacza, że klaster jest zwarty i dobrze odseparowany od pozostałych klastrów. Wartość bliska 0 oznacza nakładające się klastry, których próbki znajdują się bardzo blisko granicy decyzyjnej sąsiednich klastrów. [(Źródło)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Nasz wynik to **.53**, czyli wartość pośrodku. Oznacza to, że nasze dane nie nadają się szczególnie dobrze do tego rodzaju klasteryzacji, ale kontynuujmy.

### Ćwiczenie — budowanie modelu

1. Zaimportuj `KMeans` i rozpocznij proces klasteryzacji.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Warto wyjaśnić kilka elementów.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metoda łokcia

Wcześniej założono, że skoro wyodrębniono 3 gatunki utworów, należy wybrać 3 klastry. Ale czy tak jest?

1. Użyj „metody łokcia”, aby się upewnić.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Użyj `wcss` zmiennej utworzonej w poprzednim kroku, aby utworzyć wykres pokazujący, gdzie znajduje się „załamanie” krzywej łokciowej, wskazujące optymalną liczbę klastrów. Może **to** 3!

    ![elbow method](../../../../translated_images/pl/elbow.72676169eed744ff.webp)

## Ćwiczenie — wyświetlanie klastrów

1. Powtórz proces, tym razem ustawiając trzy klastry, i wyświetl je na wykresie punktowym:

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

1. Sprawdź dokładność modelu:

    ```python
    labels = kmeans.labels_
    
    correct_labels = sum(y == labels)
    
    print("Result: %d out of %d samples were correctly labeled." % (correct_labels, y.size))
    
    print('Accuracy score: {0:0.2f}'. format(correct_labels/float(y.size)))
    ```

    Dokładność tego modelu nie jest zbyt dobra, a kształt klastrów podpowiada dlaczego. 

    ![clusters](../../../../translated_images/pl/clusters.b635354640d8e4fd.webp)

    This data is too imbalanced, too little correlated and there is too much variance between the column values to cluster well. In fact, the clusters that form are probably heavily influenced or skewed by the three genre categories we defined above. That was a learning process!

    In Scikit-learn's documentation, you can see that a model like this one, with clusters not very well demarcated, has a 'variance' problem:

    ![problem models](../../../../translated_images/pl/problems.f7fb539ccd80608e.webp)
    > Infographic from Scikit-learn

## Wariancja

Wariancję definiuje się jako „średnią kwadratów różnic od średniej” [(Źródło)](https://www.mathsisfun.com/data/standard-deviation.html). W kontekście tego problemu klasteryzacji oznacza to, że wartości w naszym zbiorze danych są zbyt mocno rozproszone względem średniej. 

✅ To świetny moment, aby zastanowić się nad wszystkimi sposobami rozwiązania tego problemu. Nieco zmienić dane? Użyć innych kolumn? Zastosować inny algorytm? Wskazówka: spróbuj [skalować dane](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) , aby je znormalizować, i przetestuj inne kolumny.

> Wypróbuj ten „[kalkulator wariancji](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)”, aby lepiej zrozumieć to pojęcie.

---

## 🚀Wyzwanie

Poświęć trochę czasu temu notatnikowi i eksperymentuj z parametrami. Czy możesz poprawić dokładność modelu, dokładniej czyszcząc dane ((na przykład usuwając wartości odstające))? Możesz używać wag, aby przypisywać większą wagę wybranym próbkom danych. Co jeszcze możesz zrobić, aby uzyskać lepsze klastry?

Wskazówka: spróbuj przeskalować dane. W notatniku znajduje się zakomentowany kod, który dodaje skalowanie standardowe, aby zakresy wartości w kolumnach danych były do siebie bardziej zbliżone. Zauważysz, że wynik silhouette spada, ale „załamanie” na wykresie łokciowym staje się łagodniejsze. Dzieje się tak, ponieważ pozostawienie danych bez skalowania sprawia, że dane o mniejszej wariancji mają większy wpływ. Przeczytaj więcej o tym problemie [tutaj](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Powtórka i samodzielna nauka

Przyjrzyj się symulatorowi K-Means [na przykład temu](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Możesz użyć tego narzędzia do wizualizacji przykładowych punktów danych i wyznaczania ich centroidów. Możesz zmienić losowość danych, liczbę klastrów i liczbę centroidów. Czy pomaga ci to zrozumieć, jak można grupować dane?

Zajrzyj też do [tego materiału o K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) przygotowanego przez Stanford.

## Zadanie

[Wypróbuj różne metody klasteryzacji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->