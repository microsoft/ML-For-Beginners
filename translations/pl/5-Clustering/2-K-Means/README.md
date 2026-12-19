# Grupowanie metodą K-Means

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/29)

Podczas tej lekcji dowiesz się, jak tworzyć klastry za pomocą Scikit-learn i zaimportowanego wcześniej zbioru danych dotyczącego nigeryjskiej muzyki. Omówimy podstawy grupowania metodą K-Means. Pamiętaj, że jak dowiedziałeś się na poprzedniej lekcji, istnieje wiele sposobów pracy z klastrami, a wybór metody zależy od danych. Wypróbujemy K-Means, ponieważ jest to najpopularniejsza technika grupowania. Zaczynajmy!

Poznasz następujące pojęcia:

- Ocena sylwetkowa
- Metoda łokcia
- Inercja
- Wariancja

## Wprowadzenie

[Grupowanie metodą K-Means](https://wikipedia.org/wiki/K-means_clustering) to metoda wywodząca się z przetwarzania sygnałów. Służy do dzielenia i grupowania zbiorów danych w „k” klastrów na podstawie serii obserwacji. Każda obserwacja pomaga przypisać dany punkt danych do najbliższej „średniej”, czyli punktu centralnego klastra.

Klastry można przedstawić na [diagramach Woronoja](https://wikipedia.org/wiki/Voronoi_diagram), które obejmują punkt (lub „ziarno”) oraz odpowiadający mu obszar. 

![diagram Woronoja](../../../../translated_images/pl/voronoi.1dc1613fb0439b95.webp)

> infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

Proces grupowania metodą K-Means [przebiega w trzech etapach](https://scikit-learn.org/stable/modules/clustering.html#k-means):

1. Algorytm wybiera k punktów centralnych, losując je ze zbioru danych. Następnie wykonuje pętlę:
    1. Przypisuje każdą próbkę do najbliższego centroidu.
    2. Tworzy nowe centroidy, obliczając średnią wartość wszystkich próbek przypisanych do poprzednich centroidów.
    3. Następnie oblicza różnicę między nowymi i starymi centroidami i powtarza proces, aż centroidy się ustabilizują.

Jedną z wad metody K-Means jest konieczność określenia wartości „k”, czyli liczby centroidów. Na szczęście „metoda łokcia” pomaga oszacować dobrą początkową wartość „k”. Za chwilę ją wypróbujesz.

## Wymagania wstępne

Podczas tej lekcji będziesz pracować z plikiem [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/2-K-Means/notebook.ipynb) zawierającym import danych i wstępne czyszczenie, które wykonałeś na poprzedniej lekcji.

## Ćwiczenie — przygotowanie

Zacznij od ponownego przyjrzenia się danym dotyczącym utworów.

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

    Dane są nieco zaszumione: obserwując każdą kolumnę na wykresie pudełkowym, możesz dostrzec wartości odstające.

    ![outliers](../../../../translated_images/pl/boxplots.8228c29dabd0f292.webp)

Możesz przejrzeć zbiór danych i usunąć te wartości odstające, ale wtedy pozostałoby niewiele danych.

1. Na razie wybierz kolumny, których użyjesz w ćwiczeniu z grupowania. Wybierz te o podobnych zakresach i zakoduj `artist_top_genre` kolumnę jako dane numeryczne:

    ```python
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    
    X = df.loc[:, ('artist_top_genre','popularity','danceability','acousticness','loudness','energy')]
    
    y = df['artist_top_genre']
    
    X['artist_top_genre'] = le.fit_transform(X['artist_top_genre'])
    
    y = le.transform(y)
    ```

1. Teraz musisz zdecydować, ile klastrów chcesz utworzyć. Wiesz, że w zbiorze danych wyodrębniliśmy 3 gatunki utworów, więc spróbujmy użyć 3 klastrów:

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

1. Użyj tej tablicy, aby obliczyć „wynik sylwetkowy”:

    ```python
    from sklearn import metrics
    score = metrics.silhouette_score(X, y_cluster_kmeans)
    score
    ```

## Wynik sylwetkowy

Szukaj wyniku sylwetkowego bliższego 1. Wynik ten mieści się w zakresie od -1 do 1. Jeśli wynosi 1, klaster jest zwarty i dobrze oddzielony od pozostałych klastrów. Wartość bliska 0 oznacza nakładające się klastry, których próbki znajdują się bardzo blisko granicy decyzyjnej sąsiednich klastrów. [(Źródło)](https://dzone.com/articles/kmeans-silhouette-score-explained-with-python-exam)

Nasz wynik to **.53**, czyli wartość ze środka zakresu. Oznacza to, że nasze dane nie są szczególnie dobrze przystosowane do tego rodzaju grupowania, ale kontynuujmy.

### Ćwiczenie — zbuduj model

1. Zaimportuj `KMeans` i rozpocznij proces grupowania.

    ```python
    from sklearn.cluster import KMeans
    wcss = []
    
    for i in range(1, 11):
        kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    ```

    Kilka elementów wymaga wyjaśnienia.

    > 🎓 range: These are the iterations of the clustering process

    > 🎓 random_state: "Determines random number generation for centroid initialization." [Source](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html#sklearn.cluster.KMeans)

    > 🎓 WCSS: "within-cluster sums of squares" measures the squared average distance of all the points within a cluster to the cluster centroid. [Source](https://medium.com/@ODSC/unsupervised-learning-evaluating-clusters-bd47eed175ce). 

    > 🎓 Inertia: K-Means algorithms attempt to choose centroids to minimize 'inertia', "a measure of how internally coherent clusters are." [Source](https://scikit-learn.org/stable/modules/clustering.html). The value is appended to the wcss variable on each iteration.

    > 🎓 k-means++: In [Scikit-learn](https://scikit-learn.org/stable/modules/clustering.html#k-means) you can use the 'k-means++' optimization, which "initializes the centroids to be (generally) distant from each other, leading to probably better results than random initialization.

### Metoda łokcia

Wcześniej założyłeś, że skoro wyodrębniłeś 3 gatunki utworów, należy wybrać 3 klastry. Ale czy tak jest w rzeczywistości?

1. Użyj „metody łokcia”, aby się upewnić.

    ```python
    plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1, 11), y=wcss, marker='o', color='red')
    plt.title('Elbow')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.show()
    ```

    Użyj `wcss` zmiennej utworzonej w poprzednim kroku, aby utworzyć wykres pokazujący, gdzie znajduje się „zagięcie” łokcia, wskazujące optymalną liczbę klastrów. Może **wynosić** 3!

    ![elbow method](../../../../translated_images/pl/elbow.72676169eed744ff.webp)

## Ćwiczenie — wyświetl klastry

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

Wariancję definiuje się jako „średnią kwadratów różnic od średniej” [(Źródło)](https://www.mathsisfun.com/data/standard-deviation.html). W kontekście tego problemu grupowania oznacza ona, że wartości w naszym zbiorze danych mają tendencję do zbytniego odbiegania od średniej. 

✅ To świetny moment, by zastanowić się, jak można rozwiązać ten problem. Nieco bardziej oczyścić dane? Użyć innych kolumn? Zastosować inny algorytm? Wskazówka: spróbuj [przeskalować dane](https://www.mygreatlearning.com/blog/learning-data-science-with-k-means-clustering/) , aby je znormalizować, i przetestuj inne kolumny.

> Wypróbuj ten „[kalkulator wariancji](https://www.calculatorsoup.com/calculators/statistics/variance-calculator.php)”, aby lepiej zrozumieć to pojęcie.

---

## 🚀Wyzwanie

Poświęć trochę czasu na pracę z tym notatnikiem i dostosowywanie parametrów. Czy możesz poprawić dokładność modelu, dokładniej czyszcząc dane, (na przykład usuwając wartości odstające)? Możesz użyć wag, aby nadać większe znaczenie wybranym próbkom danych. Co jeszcze możesz zrobić, aby uzyskać lepsze klastry?

Wskazówka: spróbuj przeskalować dane. W notatniku znajdziesz zakomentowany kod, który dodaje skalowanie standardowe, aby zakresy kolumn danych były do siebie bardziej zbliżone. Zauważysz, że wynik sylwetkowy spada, ale „załamanie” na wykresie łokciowym staje się łagodniejsze. Dzieje się tak dlatego, że pozostawienie danych bez skalowania sprawia, iż dane o mniejszej wariancji mają większy wpływ. Przeczytaj więcej o tym problemie [tutaj](https://stats.stackexchange.com/questions/21222/are-mean-normalization-and-feature-scaling-needed-for-k-means-clustering/21226#21226).

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/30)

## Powtórka i samodzielna nauka

Przyjrzyj się symulatorowi K-Means [na przykład temu](https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/). Możesz użyć tego narzędzia do wizualizacji przykładowych punktów danych i określenia ich centroidów. Możesz zmieniać losowość danych, liczbę klastrów i liczbę centroidów. Czy pomaga ci to zrozumieć, jak można grupować dane?

Zajrzyj także do [tego materiału o K-Means](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html) ze Stanforda.

## Zadanie

[Wypróbuj różne metody grupowania](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->