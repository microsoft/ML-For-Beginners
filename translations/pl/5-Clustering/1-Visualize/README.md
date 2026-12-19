# Wprowadzenie do klasteryzacji

Klasteryzacja to rodzaj [uczenia nienadzorowanego](https://wikipedia.org/wiki/Unsupervised_learning) które zakłada, że zbiór danych jest nieoznaczony lub że jego dane wejściowe nie są powiązane ze zdefiniowanymi wcześniej wynikami. Wykorzystuje różne algorytmy do przeszukiwania nieoznaczonych danych i grupowania ich na podstawie wzorców dostrzeżonych w danych. 

[![No One Like You zespołu PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Kliknij obraz powyżej, aby obejrzeć film. Podczas nauki uczenia maszynowego z wykorzystaniem klasteryzacji posłuchaj nigeryjskich utworów dancehall — to wysoko oceniana piosenka zespołu PSquare z 2014 roku.

## [Test przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Wprowadzenie

[Klasteryzacja](https://doi.org/10.1007/978-0-387-30164-8_124) jest bardzo przydatna podczas eksploracji danych. Zobaczmy, czy pomoże odkryć trendy i wzorce w sposobie, w jaki nigeryjscy odbiorcy słuchają muzyki.

✅ Poświęć chwilę na zastanowienie się nad zastosowaniami klasteryzacji. W prawdziwym życiu klasteryzacja zachodzi za każdym razem, gdy masz stertę prania i musisz posegregować ubrania członków rodziny 🧦👕👖🩲. W nauce o danych klasteryzację stosuje się podczas analizy preferencji użytkownika lub określania cech dowolnego nieoznaczonego zbioru danych. Klasteryzacja pomaga w pewnym sensie uporządkować chaos, niczym szufladę ze skarpetkami.

[![Wprowadzenie do uczenia maszynowego](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Kliknij obraz powyżej, aby obejrzeć film: John Guttag z MIT przedstawia klasteryzację

W środowisku zawodowym klasteryzację można wykorzystać na przykład do segmentacji rynku i określenia, jakie produkty kupują poszczególne grupy wiekowe. Innym zastosowaniem jest wykrywanie anomalii, na przykład oszustw w zbiorze danych zawierającym transakcje kartą kredytową. Można też użyć klasteryzacji do wykrywania guzów w serii skanów medycznych. 

✅ Zastanów się przez chwilę, gdzie możesz spotkać klasteryzację „w praktyce” — w bankowości, handlu elektronicznym lub biznesie.

> 🎓 Co ciekawe, analiza skupień wywodzi się z antropologii i psychologii, gdzie pojawiła się w latach 30. XX wieku. Jak myślisz, do czego mogła być wykorzystywana?

Można jej też użyć do grupowania wyników wyszukiwania, na przykład według linków do sklepów, obrazów lub recenzji. Klasteryzacja jest przydatna w przypadku dużego zbioru danych, który chcesz zredukować i poddać bardziej szczegółowej analizie. Technikę tę można więc wykorzystać do poznania danych, zanim zostaną utworzone inne modele.

✅ Gdy uporządkujesz dane w klastry, przypisujesz im identyfikator klastra. Ta technika może być przydatna do ochrony prywatności zbioru danych: zamiast bardziej ujawniających danych identyfikacyjnych możesz odwoływać się do punktu danych za pomocą identyfikatora klastra. Czy przychodzą Ci do głowy inne powody, dla których można odwoływać się do identyfikatora klastra zamiast do innych elementów klastra?

Pogłęb swoją wiedzę o technikach klasteryzacji w tym [module szkoleniowym](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Pierwsze kroki z klasteryzacją

[Scikit-learn oferuje szeroki wybór](https://scikit-learn.org/stable/modules/clustering.html) metod klasteryzacji. Wybór odpowiedniej zależy od Twojego zastosowania. Zgodnie z dokumentacją każda metoda ma różne zalety. Oto uproszczona tabela metod obsługiwanych przez Scikit-learn i ich odpowiednich zastosowań:

| Nazwa metody                  | Zastosowanie                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | ogólnego zastosowania, indukcyjna                                             |
| Propagacja przynależności         | liczne, nierówne klastry, indukcyjna                                       |
| Przesunięcie średniej                   | liczne, nierówne klastry, indukcyjna                                       |
| Klasteryzacja spektralna          | nieliczne, równomierne klastry, transdukcyjna                                       |
| Hierarchiczna klasteryzacja Warda | liczne, ograniczone klastry, transdukcyjna                               |
| Klasteryzacja aglomeracyjna     | liczne, ograniczone klastry, odległości nieeuklidesowe, transdukcyjna               |
| DBSCAN                       | geometria niepłaska, nierówne klastry, transdukcyjna                       |
| OPTICS                       | geometria niepłaska, nierówne klastry o zmiennej gęstości, transdukcyjna |
| Mieszaniny rozkładów Gaussa            | geometria płaska, indukcyjna                                               |
| BIRCH                        | duży zbiór danych z wartościami odstającymi, indukcyjna                                 |

> 🎓 Sposób tworzenia klastrów ma wiele wspólnego z tym, jak łączymy punkty danych w grupy. Wyjaśnijmy kilka pojęć:
>
> 🎓 [„Transdukcyjne” a „indukcyjne”](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Wnioskowanie transdukcyjne wynika z zaobserwowanych przypadków treningowych, które odwzorowują konkretne przypadki testowe. Wnioskowanie indukcyjne wynika z przypadków treningowych, na podstawie których tworzy się ogólne reguły stosowane dopiero później do przypadków testowych. 
> 
> Przykład: Wyobraź sobie, że masz częściowo oznaczony zbiór danych. Niektóre elementy to „płyty winylowe”, inne to „płyty CD”, a część nie ma etykiety. Twoim zadaniem jest przypisanie etykiet elementom bez etykiety. Jeśli wybierzesz podejście indukcyjne, wytrenujesz model rozpoznający „płyty winylowe” i „płyty CD”, a następnie zastosujesz te etykiety do nieoznaczonych danych. Takie podejście będzie miało trudności z klasyfikacją elementów, które są w rzeczywistości „kasetami”. Podejście transdukcyjne skuteczniej radzi sobie z takimi nieznanymi danymi: grupuje podobne elementy, a następnie przypisuje etykietę grupie. W tym przypadku klastry mogą odzwierciedlać „okrągłe przedmioty związane z muzyką” i „kwadratowe przedmioty związane z muzyką”. 
> 
> 🎓 [Geometria „niepłaska” a „płaska”](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Pojęcia wywodzące się z terminologii matematycznej — geometria niepłaska i płaska — odnoszą się do sposobu mierzenia odległości między punktami za pomocą geometrii „płaskiej” ([euklidesowej](https://wikipedia.org/wiki/Euclidean_geometry)) lub „niepłaskiej” (nieeuklidesowej) metody geometryczne. 
>
>„Płaska” geometria w tym kontekście oznacza geometrię euklidesową (której niektóre elementy są nauczane jako geometria „płaszczyzny”), a geometria niepłaska oznacza geometrię nieeuklidesową. Co geometria ma wspólnego z uczeniem maszynowym? Obie dziedziny mają matematyczne podstawy, więc musi istnieć wspólny sposób mierzenia odległości między punktami w klastrach. Można to robić na sposób „płaski” lub „niepłaski”, zależnie od charakteru danych. [Odległości euklidesowe](https://wikipedia.org/wiki/Euclidean_distance) mierzy się jako długość odcinka łączącego dwa punkty. [Odległości nieeuklidesowe](https://wikipedia.org/wiki/Non-Euclidean_geometry) mierzy się wzdłuż krzywej. Jeśli zwizualizowane dane nie wydają się leżeć na płaszczyźnie, może być potrzebny specjalistyczny algorytm, który sobie z nimi poradzi.
>
![Infografika przedstawiająca geometrię płaską i niepłaską](../../../../translated_images/pl/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Odległości”](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Klastry definiuje ich macierz odległości, czyli odległości między punktami. Można je mierzyć na kilka sposobów. Klastry euklidesowe definiuje się na podstawie średniej wartości punktów i zawierają one „centroid”, czyli punkt centralny. Odległości mierzy się więc względem tego centroidu. W przypadku odległości nieeuklidesowych używa się pojęcia „klustroidów” — punktów położonych najbliżej pozostałych punktów. Klustroidy można z kolei definiować na różne sposoby.
> 
> 🎓 [„Ograniczenia”](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Klasteryzacja z ograniczeniami](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) wprowadza uczenie „częściowo nadzorowane” do tej metody nienadzorowanej. Relacje między punktami oznacza się jako „nie łącz” lub „połącz”, narzucając tym samym zbiorowi danych pewne reguły.
>
>Przykład: Jeśli algorytm dostanie do analizy nieoznaczone lub częściowo oznaczone dane bez żadnych ograniczeń, utworzone przez niego klastry mogą być słabej jakości. W powyższym przykładzie klastry mogą grupować „okrągłe przedmioty związane z muzyką”, „kwadratowe przedmioty związane z muzyką”, „przedmioty trójkątne” i „ciastka”. Jeśli podamy pewne ograniczenia lub reguły („przedmiot musi być wykonany z plastiku”, „przedmiot musi być w stanie odtwarzać muzykę”) mogą one pomóc „ograniczyć” algorytm, tak aby podejmował lepsze decyzje.
> 
> 🎓 „Gęstość”
> 
> Dane „zaszumione” uważa się za „gęste”. Po zbadaniu może się okazać, że odległości między punktami w poszczególnych klastrach są mniej lub bardziej gęste, czyli „stłoczone”. Dlatego takie dane trzeba analizować za pomocą odpowiedniej metody klasteryzacji. [Ten artykuł](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) pokazuje różnicę między użyciem algorytmu klasteryzacji K-Means a HDBSCAN do eksploracji zaszumionego zbioru danych o nierównej gęstości klastrów.

## Algorytmy klasteryzacji

Istnieje ponad 100 algorytmów klasteryzacji, a ich zastosowanie zależy od charakteru analizowanych danych. Omówmy kilka najważniejszych:

- **Klasteryzacja hierarchiczna**. Jeśli obiekt klasyfikuje się na podstawie bliskości do pobliskiego obiektu, a nie do bardziej odległego, klastry powstają na podstawie odległości między ich elementami a pozostałymi obiektami. Aglomeracyjna klasteryzacja w Scikit-learn jest metodą hierarchiczną.

   ![Infografika przedstawiająca klasteryzację hierarchiczną](../../../../translated_images/pl/hierarchical.bf59403aa43c8c47.webp)
   > Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Klasteryzacja centroidowa**. Ten popularny algorytm wymaga wybrania wartości „k”, czyli liczby klastrów, które mają powstać. Następnie algorytm wyznacza punkt centralny klastra i gromadzi wokół niego dane. [Klasteryzacja K-means](https://wikipedia.org/wiki/K-means_clustering) to popularna odmiana klasteryzacji centroidowej. Środek wyznacza się na podstawie najbliższej średniej — stąd nazwa. Minimalizowana jest kwadratowa odległość od klastra.

   ![Infografika przedstawiająca klasteryzację centroidową](../../../../translated_images/pl/centroid.097fde836cf6c918.webp)
   > Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Klasteryzacja oparta na rozkładzie**. Klasteryzacja oparta na rozkładzie, bazująca na modelowaniu statystycznym, polega na określeniu prawdopodobieństwa, że punkt danych należy do danego klastra, i przypisaniu go do niego. Metody mieszanin Gaussa należą do tego typu klasteryzacji.

- **Klasteryzacja oparta na gęstości**. Punkty danych przypisuje się do klastrów na podstawie ich gęstości, czyli tego, jak skupiają się wokół siebie. Punkty danych oddalone od grupy uznaje się za wartości odstające lub szum. DBSCAN, Mean-shift i OPTICS należą do tego typu klasteryzacji.

- **Klasteryzacja oparta na siatce**. W przypadku wielowymiarowych zbiorów danych tworzy się siatkę, a dane dzieli między jej komórki, tworząc w ten sposób klastry.

## Ćwiczenie — klasteryzacja danych

Klasteryzację jako technikę znacznie ułatwia odpowiednia wizualizacja, dlatego zacznijmy od zwizualizowania naszych danych muzycznych. Ćwiczenie pomoże nam zdecydować, które metody klasteryzacji najlepiej sprawdzą się w przypadku tych danych.

1. Otwórz plik [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) w tym folderze.

1. Zaimportuj pakiet `Seaborn` do dobrej wizualizacji danych.

    ```python
    !pip install seaborn
    ```

1. Dołącz dane o utworach z pliku [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Załaduj ramkę danych zawierającą informacje o utworach. Przygotuj się do eksploracji tych danych, importując biblioteki i wyświetlając dane:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Sprawdź kilka pierwszych wierszy danych:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Uzyskaj informacje o ramce danych, wywołując `info()`:

    ```python
    df.info()
    ```

   Wynik wygląda następująco:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 530 entries, 0 to 529
    Data columns (total 16 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   name              530 non-null    object 
     1   album             530 non-null    object 
     2   artist            530 non-null    object 
     3   artist_top_genre  530 non-null    object 
     4   release_date      530 non-null    int64  
     5   length            530 non-null    int64  
     6   popularity        530 non-null    int64  
     7   danceability      530 non-null    float64
     8   acousticness      530 non-null    float64
     9   energy            530 non-null    float64
     10  instrumentalness  530 non-null    float64
     11  liveness          530 non-null    float64
     12  loudness          530 non-null    float64
     13  speechiness       530 non-null    float64
     14  tempo             530 non-null    float64
     15  time_signature    530 non-null    int64  
    dtypes: float64(8), int64(4), object(4)
    memory usage: 66.4+ KB
    ```

1. Sprawdź ponownie, czy nie ma wartości null, wywołując `isnull()` i upewniając się, że suma wynosi 0:

    ```python
    df.isnull().sum()
    ```

    Wygląda dobrze:

    ```output
    name                0
    album               0
    artist              0
    artist_top_genre    0
    release_date        0
    length              0
    popularity          0
    danceability        0
    acousticness        0
    energy              0
    instrumentalness    0
    liveness            0
    loudness            0
    speechiness         0
    tempo               0
    time_signature      0
    dtype: int64
    ```

1. Opisz dane:

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | count | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | mean  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | std   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Jeśli pracujemy z grupowaniem, metodą nienadzorowaną, która nie wymaga oznakowanych danych, dlaczego pokazujemy te dane z etykietami? Przydają się one na etapie eksploracji danych, ale algorytmy grupowania nie potrzebują ich do działania. Można równie dobrze usunąć nagłówki kolumn i odwoływać się do danych według numerów kolumn. 

Przyjrzyj się ogólnym wartościom danych. Zwróć uwagę, że popularność może wynosić „0”, co oznacza utwory bez rankingu. Za chwilę je usuniemy.

1. Użyj wykresu słupkowego, aby znaleźć najpopularniejsze gatunki:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![najpopularniejsze](../../../../translated_images/pl/popular.9c48d84b3386705f.webp)

✅ Jeśli chcesz zobaczyć więcej najwyższych wartości, zmień parametr `[:5]` na większą wartość albo usuń go, aby zobaczyć wszystkie.

Pamiętaj, że gdy jako najpopularniejszy gatunek widnieje „Missing”, oznacza to, że Spotify go nie sklasyfikowało. Usuńmy więc takie dane.

1. Usuń brakujące dane, odfiltrowując je

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Teraz ponownie sprawdź gatunki:

    ![most popular](../../../../translated_images/pl/all-genres.1d56ef06cefbfcd6.webp)

1. Trzy najpopularniejsze gatunki zdecydowanie dominują w tym zbiorze danych. Skupmy się na `afro dancehall`, `afropop`, oraz `nigerian pop`, a dodatkowo odfiltrujmy zbiór danych, usuwając pozycje o wartości popularności równej 0 (co oznacza, że nie przypisano im wartości popularności w zbiorze danych i na potrzeby naszej analizy można je uznać za szum):

    ```python
    # value_counts() lists genres from most to least common; keep the names of the top three
    top_genres = df['artist_top_genre'].value_counts().index[:3]
    # Keep rows in one of those genres (isin) that also have a popularity above 0
    df = df[df['artist_top_genre'].isin(top_genres) & (df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Wykonaj szybki test, aby sprawdzić, czy dane wykazują szczególnie silne korelacje:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelacje](../../../../translated_images/pl/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Czy w tym zbiorze danych widać zbieżność między postrzeganą popularnością utworu a jego tanecznością? Wykres FacetGrid pokazuje koncentryczne okręgi, które układają się w ten sam sposób niezależnie od gatunku. Czy to możliwe, że preferencje słuchaczy z Nigerii zbiegają się przy określonym poziomie taneczności w tym gatunku?  

✅ Wypróbuj różne punkty danych (energy, loudness, speechiness) oraz więcej lub inne gatunki muzyczne. Co uda Ci się odkryć? Spójrz na `df.describe()` tabelę, aby zobaczyć ogólny rozkład punktów danych.

### Ćwiczenie — rozkład danych

Czy te trzy gatunki znacząco różnią się pod względem postrzeganej taneczności w zależności od popularności?

1. Przeanalizuj rozkład popularności i taneczności dla trzech najpopularniejszych gatunków, przedstawiając te wartości na osiach x i y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Możesz dostrzec koncentryczne okręgi wokół ogólnego punktu zbieżności, pokazujące rozkład punktów.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/pl/distribution.9be11df42356ca95.webp)

1. Utwórz wykres punktowy:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Wykres punktowy z tymi samymi osiami pokazuje podobny wzorzec zbieżności

    ![Facetgrid](../../../../translated_images/pl/facetgrid.9b2e65ce707eba1f.webp)

Ogólnie rzecz biorąc, do przedstawiania skupień danych można używać wykresów punktowych, dlatego warto opanować ten typ wizualizacji. W następnej lekcji wykorzystamy ten odfiltrowany zbiór danych i zastosujemy grupowanie k-średnich, aby znaleźć grupy danych, które zdają się w interesujący sposób nakładać na siebie.

---

## 🚀Wyzwanie

Przygotowując się do następnej lekcji, opracuj wykres przedstawiający różne algorytmy grupowania, które możesz znaleźć i wykorzystać w środowisku produkcyjnym. Jakie problemy ma rozwiązywać grupowanie?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Powtórka i samodzielna nauka

Jak już wiemy, przed zastosowaniem algorytmów grupowania warto poznać charakterystykę zbioru danych. Więcej na ten temat przeczytasz [tutaj](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Ten pomocny artykuł](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) wyjaśnia, jak zachowują się różne algorytmy grupowania w zależności od kształtu danych.

## Zadanie

[Poznaj inne metody wizualizacji grupowania](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->