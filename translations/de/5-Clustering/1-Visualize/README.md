# Einführung in Clustering

Clustering ist eine Art des [Unüberwachten Lernens](https://wikipedia.org/wiki/Unsupervised_learning) , bei der davon ausgegangen wird, dass ein Datensatz nicht beschriftet ist oder seine Eingaben keinen vordefinierten Ausgaben zugeordnet sind. Dabei werden verschiedene Algorithmen verwendet, um nicht beschriftete Daten zu sortieren und anhand der darin erkannten Muster zu gruppieren. 

[![No One Like You von PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Klicke auf das Bild oben, um ein Video anzusehen. Während du dich mit maschinellem Lernen und Clustering beschäftigst, kannst du nigerianische Dancehall-Musik genießen – dieser Song von PSquare aus dem Jahr 2014 wurde hoch bewertet.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Einführung

[Clustering](https://doi.org/10.1007/978-0-387-30164-8_124) ist für die Datenexploration sehr nützlich. Schauen wir, ob es dabei helfen kann, Trends und Muster darin zu entdecken, wie das nigerianische Publikum Musik konsumiert.

✅ Nimm dir eine Minute Zeit und überlege, wozu Clustering eingesetzt werden kann. Im Alltag begegnet dir Clustering, wenn du einen Wäscheberg hast und die Kleidungsstücke deiner Familienmitglieder sortieren musst 🧦👕👖🩲. In der Data Science kommt Clustering zum Einsatz, wenn man die Vorlieben einer Person analysiert oder die Merkmale eines nicht beschrifteten Datensatzes ermitteln möchte. Clustering hilft gewissermaßen, Ordnung ins Chaos zu bringen – wie bei einer Sockenschublade.

[![Einführung in ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Klicke auf das Bild oben, um ein Video anzusehen: John Guttag vom MIT stellt Clustering vor

Im beruflichen Umfeld kann Clustering beispielsweise dazu dienen, Marktsegmente zu bestimmen oder herauszufinden, welche Altersgruppen welche Produkte kaufen. Eine weitere Anwendung ist die Anomalieerkennung, etwa um anhand eines Datensatzes mit Kreditkartentransaktionen Betrug aufzudecken. Oder du könntest Clustering verwenden, um Tumore in einer Reihe medizinischer Scans zu erkennen. 

✅ Überlege kurz, wo dir Clustering schon einmal „in der Praxis“ begegnet sein könnte, etwa im Bankwesen, im E-Commerce oder im geschäftlichen Umfeld.

> 🎓 Interessanterweise hat die Clusteranalyse ihren Ursprung in den 1930er-Jahren in der Anthropologie und Psychologie. Kannst du dir vorstellen, wozu sie damals eingesetzt worden sein könnte?

Alternativ könntest du damit Suchergebnisse gruppieren, zum Beispiel nach Shopping-Links, Bildern oder Rezensionen. Clustering ist nützlich, wenn du einen großen Datensatz verkleinern und anschließend detaillierter analysieren möchtest. Mit dieser Technik kannst du Daten untersuchen, bevor weitere Modelle erstellt werden.

✅ Sobald deine Daten in Clustern organisiert sind, weist du ihnen eine Cluster-ID zu. Diese Technik kann nützlich sein, um die Privatsphäre eines Datensatzes zu schützen: Du kannst dich auf einen Datenpunkt anhand seiner Cluster-ID beziehen, statt auf stärker identifizierende Daten. Fallen dir weitere Gründe ein, warum man zur Identifizierung eine Cluster-ID statt anderer Elemente des Clusters verwenden könnte?

Vertiefe dein Verständnis von Clustering-Techniken in diesem [Lernmodul](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Erste Schritte mit Clustering

[Scikit-learn bietet eine große Auswahl](https://scikit-learn.org/stable/modules/clustering.html) an Methoden für Clustering. Welche Methode du wählst, hängt von deinem Anwendungsfall ab. Laut Dokumentation hat jede Methode unterschiedliche Vorteile. Hier findest du eine vereinfachte Tabelle der von Scikit-learn unterstützten Methoden und ihrer passenden Anwendungsfälle:

| Methodenname                  | Anwendungsfall                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | universell einsetzbar, induktiv                                             |
| Affinitätspropagation         | viele ungleichmäßige Cluster, induktiv                                       |
| Mean-Shift                   | viele ungleichmäßige Cluster, induktiv                                       |
| Spektrales Clustering          | wenige gleichmäßige Cluster, transduktiv                                       |
| Hierarchisches Ward-Clustering | viele eingeschränkte Cluster, transduktiv                               |
| Agglomeratives Clustering     | viele eingeschränkte Cluster, nicht-euklidische Distanzen, transduktiv               |
| DBSCAN                       | nicht-flache Geometrie, ungleichmäßige Cluster, transduktiv                       |
| OPTICS                       | nicht-flache Geometrie, ungleichmäßige Cluster mit variabler Dichte, transduktiv |
| Gaußsche Mischmodelle            | flache Geometrie, induktiv                                               |
| BIRCH                        | großer Datensatz mit Ausreißern, induktiv                                 |

> 🎓 Die Art, wie wir Cluster bilden, hängt stark davon ab, wie wir Datenpunkte zu Gruppen zusammenfassen. Sehen wir uns einige Begriffe an:
>
> 🎓 [„Transduktiv“ vs. „induktiv“](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktive Inferenz leitet sich aus beobachteten Trainingsfällen ab, die bestimmten Testfällen zugeordnet werden. Induktive Inferenz leitet sich aus Trainingsfällen ab, aus denen allgemeine Regeln abgeleitet werden, die erst anschließend auf Testfälle angewendet werden. 
> 
> Ein Beispiel: Stell dir vor, du hast einen Datensatz, der nur teilweise beschriftet ist. Einige Elemente sind „Schallplatten“, andere „CDs“, und einige sind unbeschriftet. Deine Aufgabe ist es, die unbeschrifteten Elemente zu kennzeichnen. Bei einem induktiven Ansatz würdest du ein Modell trainieren, das nach „Schallplatten“ und „CDs“ sucht, und diese Beschriftungen auf deine unbeschrifteten Daten anwenden. Dieser Ansatz hätte Schwierigkeiten, Dinge zu klassifizieren, die eigentlich „Kassetten“ sind. Ein transduktiver Ansatz kommt dagegen mit diesen unbekannten Daten besser zurecht, weil er ähnliche Elemente zu Gruppen zusammenfasst und dann einer Gruppe eine Beschriftung zuweist. In diesem Fall könnten die Cluster „runde Musikdinge“ und „eckige Musikdinge“ abbilden. 
> 
> 🎓 [„Nicht-flache“ vs. „flache“ Geometrie](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Aus der mathematischen Terminologie abgeleitet, bezeichnet nicht-flache bzw. flache Geometrie die Messung von Abständen zwischen Punkten mithilfe von „flachen“ ([euklidischen](https://wikipedia.org/wiki/Euclidean_geometry)) oder „nicht-flachen“ (nichteuklidischen) geometrischen Methoden. 
>
>„Flach“ bezieht sich in diesem Zusammenhang auf die euklidische Geometrie (deren Teile als „ebene“ Geometrie gelehrt werden), und nicht-flach bezieht sich auf die nichteuklidische Geometrie. Was hat Geometrie mit maschinellem Lernen zu tun? Nun, da beide Fachgebiete in der Mathematik verwurzelt sind, muss es eine gemeinsame Möglichkeit geben, Abstände zwischen Punkten in Clustern zu messen. Je nach Art der Daten kann dies auf „flache“ oder „nicht-flache“ Weise geschehen. [Euklidische Distanzen](https://wikipedia.org/wiki/Euclidean_distance) werden als Länge der Strecke zwischen zwei Punkten gemessen. [Nichteuklidische Distanzen](https://wikipedia.org/wiki/Non-Euclidean_geometry) werden entlang einer Kurve gemessen. Wenn deine Daten in einer Visualisierung offenbar nicht auf einer Ebene liegen, brauchst du möglicherweise einen speziellen Algorithmus, um damit umzugehen.
>
![Infografik zu flacher und nicht-flacher Geometrie](../../../../translated_images/de/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografik von [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Distanzen“](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Cluster werden durch ihre Distanzmatrix definiert, zum Beispiel durch die Abstände zwischen den Punkten. Diese Abstände lassen sich auf verschiedene Weise messen. Euklidische Cluster werden über den Mittelwert der Punktwerte definiert und enthalten einen „Zentroid“ oder Mittelpunkt. Die Abstände werden daher anhand der Entfernung zu diesem Zentroid gemessen. Bei nichteuklidischen Distanzen spricht man von „Clustroiden“ – dem Punkt, der den anderen Punkten am nächsten liegt. Clustroide lassen sich wiederum auf verschiedene Weise definieren.
> 
> 🎓 [„Eingeschränkt“](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Eingeschränktes Clustering](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) führt „teilüberwachtes“ Lernen in diese unüberwachte Methode ein. Die Beziehungen zwischen Punkten werden als „darf nicht verknüpft werden“ oder „muss verknüpft werden“ gekennzeichnet, sodass dem Datensatz bestimmte Regeln auferlegt werden.
>
>Ein Beispiel: Wenn ein Algorithmus auf einen Satz unbeschrifteter oder teilweise beschrifteter Daten losgelassen wird, können die erzeugten Cluster von schlechter Qualität sein. Im obigen Beispiel könnten die Cluster „runde Musikdinge“, „eckige Musikdinge“, „dreieckige Dinge“ und „Kekse“ umfassen. Wenn du bestimmte Einschränkungen oder Regeln vorgibst, die eingehalten werden müssen, („der Gegenstand muss aus Kunststoff bestehen“, „der Gegenstand muss Musik wiedergeben können“) kann das den Algorithmus dabei unterstützen, bessere Entscheidungen zu treffen.
> 
> 🎓 „Dichte“
> 
> Daten mit „Rauschen“ gelten als „dicht“. Bei näherer Betrachtung können die Abstände zwischen den Punkten in den einzelnen Clustern mehr oder weniger dicht beziehungsweise „gedrängt“ sein. Daher müssen diese Daten mit einer geeigneten Clustering-Methode analysiert werden. [Dieser Artikel](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) zeigt den Unterschied zwischen der Verwendung von K-Means-Clustering und HDBSCAN-Algorithmen zur Untersuchung eines verrauschten Datensatzes mit unterschiedlich dichten Clustern.

## Clustering-Algorithmen

Es gibt über 100 Clustering-Algorithmen. Welche davon eingesetzt werden, hängt von der Beschaffenheit der vorliegenden Daten ab. Sehen wir uns einige der wichtigsten an:

- **Hierarchisches Clustering**. Wird ein Objekt anhand seiner Nähe zu einem benachbarten Objekt klassifiziert und nicht anhand seiner Nähe zu einem weiter entfernten Objekt, entstehen Cluster, die auf den Abständen ihrer Elemente zu anderen Objekten basieren. Das agglomerative Clustering von Scikit-learn ist hierarchisch.

   ![Infografik zum hierarchischen Clustering](../../../../translated_images/de/hierarchical.bf59403aa43c8c47.webp)
   > Infografik von [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Zentroid-Clustering**. Bei diesem beliebten Algorithmus muss zunächst „k“ gewählt werden, also die Anzahl der zu bildenden Cluster. Anschließend ermittelt der Algorithmus den Mittelpunkt eines Clusters und ordnet Daten in seiner Umgebung zusammen. [K-Means-Clustering](https://wikipedia.org/wiki/K-means_clustering) ist eine beliebte Variante des Zentroid-Clusterings. Der Mittelpunkt wird anhand des nächstgelegenen Mittelwerts bestimmt – daher der Name. Die quadrierte Distanz zum Cluster wird minimiert.

   ![Infografik zum Zentroid-Clustering](../../../../translated_images/de/centroid.097fde836cf6c918.webp)
   > Infografik von [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Verteilungsbasiertes Clustering**. Das auf statistischer Modellierung basierende verteilungsbasierte Clustering ermittelt die Wahrscheinlichkeit, dass ein Datenpunkt zu einem Cluster gehört, und ordnet ihn entsprechend zu. Gaußsche Mischmodelle gehören zu diesem Typ.

- **Dichtebasiertes Clustering**. Datenpunkte werden anhand ihrer Dichte oder ihrer Gruppierung mit anderen Punkten Clustern zugeordnet. Datenpunkte, die weit von der Gruppe entfernt sind, gelten als Ausreißer oder Rauschen. DBSCAN, Mean-Shift und OPTICS gehören zu diesem Clustering-Typ.

- **Rasterbasiertes Clustering**. Bei mehrdimensionalen Datensätzen wird ein Raster erstellt und die Daten werden auf dessen Zellen verteilt, wodurch Cluster entstehen.

## Übung – Clustere deine Daten

Clustering als Technik profitiert stark von einer geeigneten Visualisierung. Beginnen wir also mit der Visualisierung unserer Musikdaten. Diese Übung hilft uns dabei, zu entscheiden, welche Clustering-Methode sich am besten für die Beschaffenheit dieser Daten eignet.

1. Öffne die [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) Datei in diesem Ordner.

1. Importiere das `Seaborn` Paket für eine gute Datenvisualisierung.

    ```python
    !pip install seaborn
    ```

1. Füge die Songdaten aus [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Lade einen DataFrame mit einigen Daten zu den Songs. Bereite dich darauf vor, diese Daten zu untersuchen, indem du die Bibliotheken importierst und die Daten ausgibst:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Sieh dir die ersten Zeilen der Daten an:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Rufen Sie die folgende Funktion auf, um Informationen über den DataFrame zu erhalten: `info()`:

    ```python
    df.info()
    ```

   Die Ausgabe sieht folgendermaßen aus:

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

1. Überprüfen Sie, ob Nullwerte vorhanden sind, indem Sie `isnull()` aufrufen und sicherstellen, dass die Summe 0 beträgt:

    ```python
    df.isnull().sum()
    ```

    Sieht gut aus:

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

1. Beschreiben Sie die Daten:

    ```python
    df.describe()
    ```

    |       | release_date | Länge      | Beliebtheit | Tanzbarkeit | Akustik | Energie   | Instrumentalität | Livehaftigkeit | Lautheit  | Sprachanteil | Tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | Anzahl | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | Mittelwert  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | Standardabweichung   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | Minimum   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | Maximum   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Wenn wir mit Clustering arbeiten, einer unüberwachten Methode, für die keine gekennzeichneten Daten erforderlich sind, warum zeigen wir diese Daten dann mit Kennzeichnungen? In der Phase der Datenexploration sind sie hilfreich, aber für die Clustering-Algorithmen nicht erforderlich. Sie könnten genauso gut die Spaltenüberschriften entfernen und auf die Daten anhand der Spaltennummer verweisen. 

Sehen Sie sich die allgemeinen Werte der Daten an. Beachten Sie, dass die Beliebtheit den Wert „0“ haben kann. Das betrifft Songs, die keine Bewertung haben. Diese entfernen wir gleich.

1. Verwenden Sie ein Balkendiagramm, um die beliebtesten Genres zu ermitteln:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![beliebteste](../../../../translated_images/de/popular.9c48d84b3386705f.webp)

✅ Wenn Sie weitere Spitzenwerte sehen möchten, ändern Sie den Wert von top `[:5]` auf einen höheren Wert oder entfernen Sie ihn, um alle Werte zu sehen.

Wenn das Genre als „Missing“ angegeben wird, bedeutet das, dass Spotify es nicht klassifiziert hat. Entfernen wir es also.

1. Entfernen Sie fehlende Daten, indem Sie sie herausfiltern

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Überprüfen Sie nun erneut die Genres:

    ![most popular](../../../../translated_images/de/all-genres.1d56ef06cefbfcd6.webp)

1. Mit großem Abstand dominieren die drei beliebtesten Genres diesen Datensatz. Konzentrieren wir uns auf `afro dancehall`, `afropop`, und `nigerian pop`, und filtern wir zusätzlich alle Einträge mit einem Beliebtheitswert von 0 heraus (das heißt, sie wurden im Datensatz nicht nach Beliebtheit eingestuft und können für unsere Zwecke als Rauschen betrachtet werden):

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

1. Führen Sie einen kurzen Test durch, um festzustellen, ob die Daten auf besonders starke Weise miteinander korrelieren:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![Korrelationen](../../../../translated_images/de/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Gibt es in diesem Datensatz eine Konvergenz hinsichtlich der wahrgenommenen Beliebtheit und Tanzbarkeit eines Songs? Ein FacetGrid zeigt konzentrische Kreise, die unabhängig vom Genre aufeinander ausgerichtet sind. Könnte es sein, dass sich der Musikgeschmack in Nigeria bei diesem Genre auf ein bestimmtes Maß an Tanzbarkeit einpendelt?  

✅ Probieren Sie verschiedene Datenpunkte aus (Energie, Lautheit, Sprachanteil) sowie weitere oder andere Musikgenres. Was können Sie entdecken? Sehen Sie sich die `df.describe()` Tabelle an, um die allgemeine Verteilung der Datenpunkte zu sehen.

### Übung – Datenverteilung

Unterscheiden sich diese drei Genres hinsichtlich der wahrgenommenen Tanzbarkeit, basierend auf ihrer Beliebtheit, signifikant?

1. Untersuchen Sie die Datenverteilung der drei beliebtesten Genres in Bezug auf Beliebtheit und Tanzbarkeit entlang einer x- und einer y-Achse.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Sie können konzentrische Kreise um einen allgemeinen Konvergenzpunkt erkennen, die die Verteilung der Punkte zeigen.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/de/distribution.9be11df42356ca95.webp)

1. Erstellen Sie ein Streudiagramm:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Ein Streudiagramm mit denselben Achsen zeigt ein ähnliches Konvergenzmuster.

    ![Facetgrid](../../../../translated_images/de/facetgrid.9b2e65ce707eba1f.webp)

Im Allgemeinen können Sie beim Clustering Streudiagramme verwenden, um Datencluster darzustellen. Daher ist es sehr nützlich, diese Art der Visualisierung zu beherrschen. In der nächsten Lektion verwenden wir diese gefilterten Daten und das k-Means-Clustering, um Gruppen in den Daten zu ermitteln, die sich auf interessante Weise zu überschneiden scheinen.

---

## 🚀Herausforderung

Erstellen Sie zur Vorbereitung auf die nächste Lektion ein Diagramm zu den verschiedenen Clustering-Algorithmen, die Sie möglicherweise entdecken und in einer Produktionsumgebung verwenden. Welche Probleme soll das Clustering lösen?

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Wiederholung und Selbststudium

Wie wir gelernt haben, ist es eine gute Idee, sich mit den Eigenschaften Ihres Datensatzes vertraut zu machen, bevor Sie Clustering-Algorithmen anwenden. Lesen Sie mehr zu diesem Thema [hier](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Dieser hilfreiche Artikel](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) führt Sie durch die verschiedenen Verhaltensweisen unterschiedlicher Clustering-Algorithmen bei verschiedenen Datenformen.

## Aufgabe

[Recherchieren Sie weitere Visualisierungen für Clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->