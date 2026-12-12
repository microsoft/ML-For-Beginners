# Wprowadzenie do grupowania

Grupowanie to rodzaj [uczenia nienadzorowanego](https://wikipedia.org/wiki/Unsupervised_learning) zakładający, że zbiór danych nie ma etykiet lub że jego dane wejściowe nie są powiązane ze zdefiniowanymi wcześniej wynikami. Wykorzystuje różne algorytmy do przeglądania nieoznaczonych danych i grupowania ich na podstawie dostrzeżonych w nich wzorców. 

[![No One Like You zespołu PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film. Podczas nauki uczenia maszynowego z wykorzystaniem grupowania posłuchaj nigeryjskich utworów dancehall — to wysoko oceniana piosenka zespołu PSquare z 2014 roku.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Wprowadzenie

[Grupowanie](https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124) jest bardzo przydatne podczas eksploracji danych. Zobaczmy, czy pomoże nam odkryć trendy i wzorce w sposobie, w jaki nigeryjscy odbiorcy słuchają muzyki.

✅ Poświęć chwilę na zastanowienie się nad zastosowaniami grupowania. W życiu codziennym grupowanie ma miejsce za każdym razem, gdy masz stos prania i musisz posegregować ubrania członków rodziny 🧦👕👖🩲. W nauce o danych grupowanie stosuje się podczas analizy preferencji użytkownika lub określania cech dowolnego nieoznaczonego zbioru danych. Grupowanie pomaga w pewnym sensie zaprowadzić porządek w chaosie — jak w szufladzie ze skarpetkami.

[![Wprowadzenie do uczenia maszynowego](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: John Guttag z MIT przedstawia grupowanie

W środowisku zawodowym grupowanie można wykorzystać do określania na przykład segmentów rynku i tego, jakie grupy wiekowe kupują poszczególne produkty. Innym zastosowaniem jest wykrywanie anomalii, na przykład oszustw na podstawie zbioru danych o transakcjach kartami kredytowymi. Możesz też użyć grupowania do wykrywania guzów w serii skanów medycznych. 

✅ Pomyśl przez chwilę, gdzie możesz zetknąć się z grupowaniem „w praktyce” — w bankowości, handlu elektronicznym lub biznesie.

> 🎓 Co ciekawe, analiza skupień powstała w latach 30. XX wieku w dziedzinach antropologii i psychologii. Jak sądzisz, do czego mogła służyć?

Możesz też wykorzystać tę metodę do grupowania wyników wyszukiwania — na przykład według odnośników do sklepów, obrazów lub recenzji. Grupowanie jest przydatne, gdy masz duży zbiór danych, który chcesz zredukować i poddać bardziej szczegółowej analizie. Można więc wykorzystać tę technikę do poznania danych, zanim zostaną utworzone inne modele.

✅ Po uporządkowaniu danych w skupienia przypisujesz im identyfikator skupienia. Ta technika może przydać się do ochrony prywatności zbioru danych: zamiast bardziej ujawniających informacji identyfikujących możesz odwoływać się do punktu danych za pomocą identyfikatora jego skupienia. Czy przychodzą Ci do głowy inne powody, dla których można wskazać skupienie zamiast innych jego elementów?

Pogłęb swoją wiedzę o technikach grupowania w tym [module edukacyjnym](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Pierwsze kroki z grupowaniem

[Scikit-learn oferuje szeroki wybór](https://scikit-learn.org/stable/modules/clustering.html) metod grupowania. Wybór odpowiedniej zależy od konkretnego zastosowania. Zgodnie z dokumentacją każda metoda ma różne zalety. Oto uproszczona tabela metod obsługiwanych przez Scikit-learn i odpowiednich dla nich zastosowań:

| Nazwa metody                  | Zastosowanie                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-średnich                      | ogólnego zastosowania, indukcyjne                                             |
| Propagacja powinowactwa         | wiele skupień o różnej wielkości, indukcyjne                                       |
| Przesunięcie średniej                   | wiele skupień o różnej wielkości, indukcyjne                                       |
| Grupowanie spektralne          | nieliczne skupienia o podobnej wielkości, transdukcyjne                                       |
| Hierarchiczne grupowanie metodą Warda | wiele ograniczonych skupień, transdukcyjne                               |
| Grupowanie aglomeracyjne     | wiele ograniczeń, odległości nieeuklidesowe, transdukcyjne               |
| DBSCAN                       | geometria niepłaska, skupienia o różnej wielkości, transdukcyjne                       |
| OPTICS                       | geometria niepłaska, skupienia o różnej wielkości i zmiennej gęstości, transdukcyjne |
| Mieszaniny Gaussa            | geometria płaska, indukcyjne                                               |
| BIRCH                        | duży zbiór danych z wartościami odstającymi, indukcyjne                                 |

> 🎓 Sposób tworzenia skupień ma wiele wspólnego z tym, jak zbieramy punkty danych w grupy. Wyjaśnijmy kilka pojęć:
>
> 🎓 [„Transdukcyjne” a „indukcyjne”](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Wnioskowanie transdukcyjne wyprowadza się z zaobserwowanych przypadków treningowych, które mapuje się na konkretne przypadki testowe. Wnioskowanie indukcyjne wyprowadza się z przypadków treningowych, z których tworzy się ogólne reguły, a dopiero potem stosuje je do przypadków testowych. 
> 
> Przykład: wyobraź sobie, że masz częściowo oznaczony zbiór danych. Niektóre elementy to „płyty winylowe”, inne to „płyty CD”, a część nie ma etykiety. Twoim zadaniem jest uzupełnić brakujące etykiety. Jeśli wybierzesz podejście indukcyjne, wytrenujesz model rozpoznający „płyty winylowe” i „płyty CD”, a następnie zastosujesz te etykiety do nieoznaczonych danych. Takie podejście będzie mieć trudności z klasyfikowaniem przedmiotów, które w rzeczywistości są „kasetami”. Podejście transdukcyjne skuteczniej radzi sobie z nieznanymi danymi: grupuje podobne elementy, a następnie przypisuje etykietę grupie. W tym przypadku skupienia mogą odpowiadać „okrągłym przedmiotom muzycznym” i „kwadratowym przedmiotom muzycznym”. 
> 
> 🎓 [Geometria „niepłaska” a „płaska”](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Terminy matematyczne „geometria niepłaska” i „geometria płaska” odnoszą się do mierzenia odległości między punktami za pomocą metod ([euklidesowych](https://wikipedia.org/wiki/Euclidean_geometry)) lub „nie (euklidesowych) ”. 
>
>„Płaska” geometria w tym kontekście oznacza geometrię euklidesową (której część poznaje się jako geometrię „na płaszczyźnie”), a geometria niepłaska oznacza geometrię nieeuklidesową. Co geometria ma wspólnego z uczeniem maszynowym? Obie dziedziny mają matematyczne podstawy, więc musi istnieć wspólny sposób mierzenia odległości między punktami w skupieniach. Można to robić w sposób „płaski” lub „niepłaski”, zależnie od charakteru danych. [Odległości euklidesowe](https://wikipedia.org/wiki/Euclidean_distance) mierzy się jako długość odcinka łączącego dwa punkty. [Odległości nieeuklidesowe](https://wikipedia.org/wiki/Non-Euclidean_geometry) mierzy się wzdłuż krzywej. Jeśli wizualizacja danych sugeruje, że nie leżą one na płaszczyźnie, może być potrzebny specjalistyczny algorytm, który sobie z nimi poradzi.
>
![Infografika przedstawiająca geometrię płaską i niepłaską](../../../../translated_images/pl/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Odległości”](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Skupienia definiuje się na podstawie macierzy odległości, czyli odległości między punktami. Odległość można mierzyć na kilka sposobów. Skupienia euklidesowe definiuje się na podstawie średniej wartości punktów i zawierają one „centroid”, czyli punkt centralny. Odległości mierzy się więc względem tego centroidu. W przypadku odległości nieeuklidesowych używa się pojęcia „klustroidów” — punktów położonych najbliżej innych punktów. Klustroidy można z kolei definiować na różne sposoby.
> 
> 🎓 [„Ograniczenia”](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Grupowanie z ograniczeniami](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) wprowadza uczenie „półnadzorowane” do tej metody nienadzorowanej. Relacje między punktami oznacza się jako „nie mogą być połączone” lub „muszą być połączone”, narzucając w ten sposób zbiorowi danych pewne reguły.
>
>Przykład: jeśli algorytm swobodnie przetwarza partię nieoznaczonych lub częściowo oznaczonych danych, utworzone skupienia mogą być niskiej jakości. W powyższym przykładzie skupienia mogą obejmować „okrągłe przedmioty muzyczne”, „kwadratowe przedmioty muzyczne”, „przedmioty trójkątne” i „ciastka”. Jeśli wprowadzimy ograniczenia lub reguły („przedmiot musi być wykonany z plastiku”, „przedmiot musi móc odtwarzać muzykę”) może to pomóc „ograniczyć” algorytm i skłonić go do podejmowania lepszych decyzji.
> 
> 🎓 „Gęstość”
> 
> Dane „zaszumione” uznaje się za „gęste”. Po sprawdzeniu może się okazać, że odległości między punktami w poszczególnych skupieniach są mniej lub bardziej gęste, czyli „stłoczone”. Dlatego takie dane należy analizować odpowiednią metodą grupowania. [Ten artykuł](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) pokazuje różnicę między użyciem algorytmu K-Means a HDBSCAN do badania zaszumionego zbioru danych o skupieniach o nierównej gęstości.

## Algorytmy grupowania

Istnieje ponad 100 algorytmów grupowania, a ich zastosowanie zależy od charakteru analizowanych danych. Omówmy kilka najważniejszych:

- **Grupowanie hierarchiczne**. Jeśli obiekt klasyfikuje się na podstawie bliskości innego obiektu, zamiast obiektu położonego dalej, skupienia tworzy się na podstawie odległości między ich elementami a innymi obiektami. Aglomeracyjne grupowanie w Scikit-learn jest hierarchiczne.

   ![Infografika przedstawiająca grupowanie hierarchiczne](../../../../translated_images/pl/hierarchical.bf59403aa43c8c47.webp)
   > Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Grupowanie centroidowe**. Ten popularny algorytm wymaga wybrania wartości „k”, czyli liczby skupień do utworzenia. Następnie wyznacza środek skupienia i gromadzi wokół niego dane. [Grupowanie metodą K-means](https://wikipedia.org/wiki/K-means_clustering) to popularna odmiana grupowania centroidowego. Środek wyznacza się na podstawie najbliższej średniej — stąd nazwa. Minimalizowana jest suma kwadratów odległości od skupienia.

   ![Infografika przedstawiająca grupowanie centroidowe](../../../../translated_images/pl/centroid.097fde836cf6c918.webp)
   > Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Grupowanie oparte na rozkładzie**. Grupowanie oparte na rozkładzie, zakorzenione w modelowaniu statystycznym, polega na określaniu prawdopodobieństwa, że dany punkt danych należy do skupienia, i przypisywaniu go do niego. Do tej kategorii należą metody mieszanin Gaussa.

- **Grupowanie oparte na gęstości**. Punkty danych przypisuje się do skupień na podstawie ich gęstości, czyli tego, jak grupują się wokół siebie. Punkty danych położone daleko od grupy uznaje się za wartości odstające lub szum. Do tego rodzaju grupowania należą DBSCAN, Mean-shift i OPTICS.

- **Grupowanie oparte na siatce**. W przypadku wielowymiarowych zbiorów danych tworzy się siatkę, a dane rozdziela między jej komórki, tworząc w ten sposób skupienia.

## Ćwiczenie — grupowanie danych

Grupowanie jako technikę znacznie ułatwia odpowiednia wizualizacja, zacznijmy więc od wizualizacji naszych danych muzycznych. To ćwiczenie pomoże nam zdecydować, które metody grupowania najlepiej sprawdzą się w przypadku tych danych.

1. Otwórz plik [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) znajdujący się w tym folderze.

1. Zaimportuj `Seaborn` pakiet do zaawansowanej wizualizacji danych.

    ```python
    !pip install seaborn
    ```

1. Dołącz dane o utworach z pliku [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Wczytaj do ramki danych informacje o utworach. Przygotuj się do eksploracji tych danych, importując biblioteki i wyświetlając dane:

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

> 🤔 Jeśli pracujemy z klasteryzacją, czyli metodą nienadzorowaną, która nie wymaga oznaczonych danych, dlaczego pokazujemy te dane z etykietami? Na etapie eksploracji danych są przydatne, ale algorytmy klasteryzacji nie potrzebują ich do działania. Równie dobrze można usunąć nagłówki kolumn i odwoływać się do danych za pomocą numerów kolumn. 

Przyjrzyj się ogólnym wartościom danych. Zwróć uwagę, że wartość popularity może wynosić „0”, co wskazuje na utwory bez rankingu. Za chwilę je usuniemy.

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

✅ Jeśli chcesz zobaczyć więcej najwyższych wartości, zwiększ wartość `[:5]` albo usuń ten parametr, aby zobaczyć wszystkie.

Uwaga: jeśli jako najpopularniejszy gatunek opisano „Missing”, oznacza to, że Spotify go nie sklasyfikowało. Usuńmy więc te dane.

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

1. Trzy najpopularniejsze gatunki zdecydowanie dominują w tym zbiorze danych. Skupmy się na `afro dancehall`, `afropop`, oraz `nigerian pop`, a także odfiltrujmy zbiór danych, usuwając wszystkie pozycje z wartością popularity równą 0 (czyli takie, którym nie przypisano wartości popularity w zbiorze danych i które na potrzeby naszej analizy można uznać za szum):

    ```python
    df = df[(df['artist_top_genre'] == 'afro dancehall') | (df['artist_top_genre'] == 'afropop') | (df['artist_top_genre'] == 'nigerian pop')]
    df = df[(df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Wykonaj szybki test, aby sprawdzić, czy dane wykazują jakąś szczególnie silną korelację:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelacje](../../../../translated_images/pl/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Czy w tym zbiorze danych widać zbieżność między postrzeganą popularnością utworu a jego tanecznością? Wykres FacetGrid pokazuje koncentryczne okręgi, które układają się w podobny sposób niezależnie od gatunku. Czy to możliwe, że gusta w Nigerii zbiegają się wokół określonego poziomu taneczności w tym gatunku?  

✅ Wypróbuj różne punkty danych (energy, loudness, speechiness) oraz inne lub różne gatunki muzyczne. Co uda Ci się odkryć? Zajrzyj do `df.describe()` tabeli, aby zobaczyć ogólny rozkład punktów danych.

### Ćwiczenie — rozkład danych

Czy te trzy gatunki istotnie różnią się pod względem postrzeganej taneczności w zależności od popularności?

1. Przeanalizuj rozkład popularności i taneczności dla naszych trzech najpopularniejszych gatunków na wybranych osiach x i y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Możesz dostrzec koncentryczne okręgi wokół wspólnego punktu zbieżności, ukazujące rozkład punktów.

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

Ogólnie rzecz biorąc, w klasteryzacji można używać wykresów punktowych do przedstawiania skupień danych, dlatego opanowanie tego rodzaju wizualizacji jest bardzo przydatne. Na następnej lekcji użyjemy tych odfiltrowanych danych i klasteryzacji k-średnich, aby odkryć grupy, które w interesujący sposób się nakładają.

---

## 🚀 Wyzwanie

W ramach przygotowań do następnej lekcji przygotuj wykres przedstawiający różne algorytmy klasteryzacji, które możesz poznać i wykorzystać w środowisku produkcyjnym. Jakie problemy ma rozwiązywać klasteryzacja?

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Powtórka i samodzielna nauka

Jak się przekonaliśmy, przed zastosowaniem algorytmów klasteryzacji warto poznać charakterystykę zbioru danych. Więcej na ten temat przeczytasz [tutaj](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Ten przydatny artykuł](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) omawia różne sposoby działania poszczególnych algorytmów klasteryzacji w zależności od kształtu danych.

## Zadanie

[Poszukaj innych wizualizacji klasteryzacji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->