# Inleiding tot clustering

Clustering is een type [unsupervised learning](https://wikipedia.org/wiki/Unsupervised_learning) waarbij ervan wordt uitgegaan dat een dataset niet gelabeld is, of dat de invoer niet overeenkomt met vooraf bepaalde uitvoer. Er worden verschillende algoritmen gebruikt om ongelabelde gegevens te doorzoeken en in groepen in te delen op basis van patronen die in de gegevens worden herkend. 

[![No One Like You van PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Klik op de afbeelding hierboven voor een video. Luister tijdens je studie van machine learning met clustering naar Nigeriaanse dancehallmuziek — dit is een hoog gewaardeerd nummer uit 2014 van PSquare.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Inleiding

[Clustering](https://doi.org/10.1007/978-0-387-30164-8_124) is erg nuttig om gegevens te verkennen. Laten we kijken of het kan helpen trends en patronen te ontdekken in de manier waarop Nigeriaanse luisteraars muziek consumeren.

✅ Neem even de tijd om na te denken over de toepassingen van clustering. In het dagelijks leven gebruik je clustering wanneer je een stapel was hebt en de kleding van je gezinsleden moet sorteren 🧦👕👖🩲. In de datawetenschap gebruik je clustering wanneer je de voorkeuren van een gebruiker probeert te analyseren of de kenmerken van een ongelabelde dataset wilt vaststellen. Clustering helpt op een bepaalde manier chaos begrijpelijk te maken, net als een sokkenla.

[![Inleiding tot ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Klik op de afbeelding hierboven voor een video: John Guttag van MIT geeft een inleiding tot clustering

In een professionele omgeving kan clustering worden gebruikt om bijvoorbeeld marktsegmenten te bepalen en vast te stellen welke leeftijdsgroepen welke artikelen kopen. Een andere toepassing is anomaliedetectie, bijvoorbeeld om fraude op te sporen in een dataset met creditcardtransacties. Je kunt clustering ook gebruiken om tumoren op te sporen in een reeks medische scans. 

✅ Neem even de tijd om na te denken over hoe je clustering misschien bent tegengekomen in de praktijk, bijvoorbeeld in een bank-, e-commerce- of zakelijke omgeving.

> 🎓 Interessant genoeg ontstond clusteranalyse in de jaren 30 van de vorige eeuw in de antropologie en psychologie. Kun je je voorstellen waarvoor het gebruikt kan zijn?

Je kunt het ook gebruiken om zoekresultaten te groeperen, bijvoorbeeld op basis van winkellinks, afbeeldingen of recensies. Clustering is nuttig wanneer je een grote dataset wilt verkleinen en gedetailleerder wilt analyseren. De techniek kan dus worden gebruikt om gegevens te leren kennen voordat andere modellen worden gebouwd.

✅ Zodra je gegevens in clusters zijn ingedeeld, ken je er een cluster-ID aan toe. Deze techniek kan nuttig zijn om de privacy van een dataset te beschermen: je kunt dan naar een datapunt verwijzen met het ID van de cluster, in plaats van met meer onthullende, identificerende gegevens. Kun je andere redenen bedenken om een cluster-ID te gebruiken in plaats van andere elementen van de cluster?

Verdiep je kennis van clusteringstechnieken met deze [leermodule](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Aan de slag met clustering

[Scikit-learn biedt een groot aantal](https://scikit-learn.org/stable/modules/clustering.html) methoden om clustering uit te voeren. Welke methode je kiest, hangt af van je toepassing. Volgens de documentatie heeft elke methode verschillende voordelen. Hieronder staat een vereenvoudigde tabel met de methoden die Scikit-learn ondersteunt en de toepassingen waarvoor ze geschikt zijn:

| Methodenaam                  | Toepassing                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | algemeen gebruik, inductief                                             |
| Affiniteitspropagatie         | veel clusters van ongelijke grootte, inductief                                       |
| Mean-shift                   | veel clusters van ongelijke grootte, inductief                                       |
| Spectrale clustering          | weinig clusters van gelijke grootte, transductief                                       |
| Hiërarchische clustering van Ward | veel beperkte clusters, transductief                               |
| Agglomeratieve clustering     | veel clusters met beperkingen, niet-Euclidische afstanden, transductief               |
| DBSCAN                       | niet-vlakke geometrie, clusters van ongelijke grootte, transductief                       |
| OPTICS                       | niet-vlakke geometrie, clusters van ongelijke grootte met variabele dichtheid, transductief |
| Gaussische mengmodellen            | vlakke geometrie, inductief                                               |
| BIRCH                        | grote dataset met uitschieters, inductief                                 |

> 🎓 De manier waarop we clusters maken, hangt sterk samen met hoe we de datapunten in groepen onderbrengen. Laten we een paar begrippen verduidelijken:
>
> 🎓 ['Transductief' versus 'inductief'](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transductieve gevolgtrekking is afgeleid van waargenomen trainingsgevallen die aan specifieke testgevallen worden gekoppeld. Inductieve gevolgtrekking is afgeleid van trainingsgevallen die leiden tot algemene regels, die pas daarna op testgevallen worden toegepast. 
> 
> Een voorbeeld: stel dat je een dataset hebt die slechts gedeeltelijk is gelabeld. Sommige items zijn 'platen', andere 'cd's' en sommige hebben geen label. Jouw taak is om de lege labels in te vullen. Kies je voor een inductieve aanpak, dan train je een model om 'platen' en 'cd's' te herkennen en pas je die labels toe op de ongelabelde gegevens. Deze aanpak heeft moeite met het classificeren van items die eigenlijk 'cassettes' zijn. Een transductieve aanpak kan daarentegen onbekende gegevens effectiever verwerken, omdat deze vergelijkbare items bij elkaar groepeert en vervolgens een label aan een groep toekent. In dit geval kunnen de clusters bijvoorbeeld 'ronde muziekdingen' en 'vierkante muziekdingen' voorstellen. 
> 
> 🎓 ['Niet-vlakke' versus 'vlakke' geometrie](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Afkomstig uit de wiskundige terminologie verwijst niet-vlakke versus vlakke geometrie naar de manier waarop afstanden tussen punten worden gemeten: met ([Euclidische](https://wikipedia.org/wiki/Euclidean_geometry)) of met 'niet-vlakke' (niet-Euclidische) meetkundige methoden. 
>
>'Vlak' verwijst in deze context naar de Euclidische meetkunde (waarvan onderdelen worden onderwezen als 'vlaktemeetkunde'), en niet-vlak verwijst naar de niet-Euclidische meetkunde. Wat heeft meetkunde te maken met machine learning? Omdat beide vakgebieden hun wortels in de wiskunde hebben, moet er een gemeenschappelijke manier zijn om afstanden tussen punten in clusters te meten. Dat kan op een 'vlakke' of 'niet-vlakke' manier, afhankelijk van de aard van de gegevens. [Euclidische afstanden](https://wikipedia.org/wiki/Euclidean_distance) worden gemeten als de lengte van een lijnstuk tussen twee punten. [Niet-Euclidische afstanden](https://wikipedia.org/wiki/Non-Euclidean_geometry) worden langs een kromme gemeten. Als je gegevens, wanneer je ze visualiseert, niet op een vlak lijken te liggen, heb je mogelijk een gespecialiseerd algoritme nodig om ermee om te gaan.
>
![Infographic over vlakke en niet-vlakke geometrie](../../../../translated_images/nl/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infographic van [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 ['Afstanden'](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Clusters worden bepaald door hun afstandsmatrix, bijvoorbeeld de afstanden tussen punten. Deze afstand kan op een paar manieren worden gemeten. Euclidische clusters worden bepaald door het gemiddelde van de puntwaarden en bevatten een 'centroïde' of middelpunt. Afstanden worden dus gemeten ten opzichte van die centroïde. Bij niet-Euclidische afstanden gaat het om 'clustroïden': het punt dat het dichtst bij de andere punten ligt. Clustroïden kunnen op hun beurt op verschillende manieren worden gedefinieerd.
> 
> 🎓 ['Met beperkingen'](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Clustering met beperkingen](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) voegt 'semi-supervised learning' toe aan deze unsupervised methode. Relaties tussen punten worden gemarkeerd als 'mogen niet worden gekoppeld' of 'moeten worden gekoppeld', zodat bepaalde regels aan de dataset worden opgelegd.
>
>Een voorbeeld: als een algoritme vrij wordt toegepast op een reeks ongelabelde of gedeeltelijk gelabelde gegevens, kunnen de clusters die het oplevert van slechte kwaliteit zijn. In het bovenstaande voorbeeld zouden de clusters bijvoorbeeld 'ronde muziekdingen', 'vierkante muziekdingen', 'driehoekige dingen' en 'koekjes' kunnen groeperen. Als je bepaalde beperkingen of regels oplegt ("het item moet van plastic zijn", "het item moet muziek kunnen maken") kan dat het algoritme helpen betere keuzes te maken door het te beperken.
> 
> 🎓 'Dichtheid'
> 
> Gegevens met veel 'ruis' worden als 'dicht' beschouwd. Bij nader onderzoek kunnen de afstanden tussen punten in de clusters meer of minder dicht, oftewel 'opeengepakt', blijken te zijn. Daarom moeten deze gegevens met een geschikte clusteringmethode worden geanalyseerd. [Dit artikel](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) laat het verschil zien tussen het gebruik van K-Means-clustering en HDBSCAN-algoritmen om een dataset met ruis en clusters met ongelijke dichtheid te verkennen.

## Clusteringalgoritmen

Er zijn meer dan 100 clusteringalgoritmen. Welk algoritme je gebruikt, hangt af van de aard van de gegevens. Laten we enkele belangrijke algoritmen bespreken:

- **Hiërarchische clustering**. Als een object wordt geclassificeerd op basis van de nabijheid van een nabijgelegen object, in plaats van een verder weg gelegen object, worden clusters gevormd op basis van de afstanden tussen hun leden en andere objecten. De agglomeratieve clustering van Scikit-learn is hiërarchisch.

   ![Infographic over hiërarchische clustering](../../../../translated_images/nl/hierarchical.bf59403aa43c8c47.webp)
   > Infographic van [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Centroïdeclustering**. Voor dit populaire algoritme moet je eerst 'k' kiezen, oftewel het aantal clusters dat je wilt vormen. Daarna bepaalt het algoritme het middelpunt van een cluster en groepeert het gegevens rond dat punt. [K-means-clustering](https://wikipedia.org/wiki/K-means_clustering) is een populaire vorm van centroïdeclustering. Het middelpunt wordt bepaald door het dichtstbijzijnde gemiddelde; daar komt de naam vandaan. De gekwadrateerde afstand tot het cluster wordt geminimaliseerd.

   ![Infographic over centroïdeclustering](../../../../translated_images/nl/centroid.097fde836cf6c918.webp)
   > Infographic van [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Distributiegebaseerde clustering**. Distributiegebaseerde clustering is gebaseerd op statistische modellering en richt zich op het bepalen van de waarschijnlijkheid dat een datapunt tot een cluster behoort. Op basis daarvan wordt het punt aan een cluster toegewezen. Gaussische mengmodellen behoren tot dit type.

- **Dichtheidsgebaseerde clustering**. Datapunten worden aan clusters toegewezen op basis van hun dichtheid, ofwel de mate waarin ze bij elkaar zijn gegroepeerd. Datapunten die ver van de groep liggen, worden beschouwd als uitschieters of ruis. DBSCAN, Mean-shift en OPTICS behoren tot dit type clustering.

- **Rastergebaseerde clustering**. Voor multidimensionale datasets wordt een raster gemaakt en worden de gegevens over de cellen van het raster verdeeld. Zo ontstaan clusters.

## Oefening — cluster je gegevens

Clustering als techniek werkt veel beter met goede visualisaties. Laten we daarom beginnen met het visualiseren van onze muziekgegevens. Deze oefening helpt ons bepalen welke clusteringmethoden het meest geschikt zijn voor de aard van deze gegevens.

1. Open het [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) bestand in deze map.

1. Importeer het `Seaborn` pakket voor goede datavisualisatie.

    ```python
    !pip install seaborn
    ```

1. Voeg de liedgegevens uit [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Laad een dataframe met enkele gegevens over de liedjes. Bereid je voor om deze gegevens te verkennen door de bibliotheken te importeren en de gegevens weer te geven:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Bekijk de eerste paar regels met gegevens:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Verkrijg informatie over het dataframe met `info()`:

    ```python
    df.info()
    ```

   De uitvoer ziet er als volgt uit:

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

1. Controleer nogmaals op nullwaarden met `isnull()` en controleer of de som 0 is:

    ```python
    df.isnull().sum()
    ```

    Ziet er goed uit:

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

1. Beschrijf de gegevens:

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

> 🤔 Als we met clustering werken, een ongesuperviseerde methode waarvoor geen gelabelde gegevens nodig zijn, waarom tonen we deze gegevens dan met labels? Tijdens de verkennende gegevensanalyse zijn ze handig, maar voor de clusteringalgoritmen zijn ze niet nodig. Je kunt de kolomkoppen net zo goed verwijderen en naar de gegevens verwijzen aan de hand van kolomnummers. 

Bekijk de algemene waarden van de gegevens. Merk op dat popularity '0' kan zijn; dat betekent dat nummers geen rangschikking hebben. Laten we die straks verwijderen.

1. Gebruik een staafdiagram om de populairste genres te vinden:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![populairste](../../../../translated_images/nl/popular.9c48d84b3386705f.webp)

✅ Als je meer van de hoogste waarden wilt zien, wijzig dan de waarde van top `[:5]` in een hogere waarde, of verwijder deze om alles te zien.

Let op: als het topgenre wordt aangeduid als 'Missing', betekent dat dat Spotify het niet heeft geclassificeerd. Laten we het dus verwijderen.

1. Verwijder ontbrekende gegevens door ze eruit te filteren

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Controleer nu de genres opnieuw:

    ![most popular](../../../../translated_images/nl/all-genres.1d56ef06cefbfcd6.webp)

1. De drie populairste genres domineren veruit deze dataset. Laten we ons richten op `afro dancehall`, `afropop`, en `nigerian pop`filter daarnaast de dataset zodat alles met een popularity-waarde van 0 wordt verwijderd (wat betekent dat het geen popularity-classificatie in de dataset heeft gekregen en voor onze doeleinden als ruis kan worden beschouwd):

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

1. Voer een snelle test uit om te zien of de gegevens op een bijzonder sterke manier correleren:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![correlaties](../../../../translated_images/nl/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Is er in deze dataset sprake van convergentie tussen de waargenomen populariteit en danceability van een nummer? Een FacetGrid laat zien dat er concentrische cirkels zijn die op één lijn liggen, ongeacht het genre. Zou het kunnen dat de Nigeriaanse muzieksmaak voor dit genre samenkomt op een bepaald niveau van danceability?  

✅ Probeer verschillende datapunten (energy, loudness, speechiness) en meer of andere muziekgenres. Wat kun je ontdekken? Bekijk de `df.describe()` tabel om de algemene spreiding van de datapunten te zien.

### Oefening - gegevensverdeling

Verschillen deze drie genres wezenlijk in de waargenomen danceability, op basis van hun populariteit?

1. Bekijk de verdeling van populariteit en danceability voor onze drie populairste genres langs een gegeven x- en y-as.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Je kunt concentrische cirkels rond een algemeen convergentiepunt ontdekken, die de verdeling van de punten laten zien.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/nl/distribution.9be11df42356ca95.webp)

1. Maak een spreidingsdiagram:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Een spreidingsdiagram met dezelfde assen vertoont een vergelijkbaar convergentiepatroon

    ![Facetgrid](../../../../translated_images/nl/facetgrid.9b2e65ce707eba1f.webp)

Over het algemeen kun je spreidingsdiagrammen gebruiken om clusters van gegevens weer te geven. Daarom is het erg nuttig om dit type visualisatie goed te beheersen. In de volgende les gebruiken we deze gefilterde gegevens voor k-means-clustering om groepen in de gegevens te ontdekken die op interessante manieren lijken te overlappen.

---

## 🚀 Uitdaging

Maak ter voorbereiding op de volgende les een overzicht van de verschillende clusteringalgoritmen die je zou kunnen tegenkomen en gebruiken in een productieomgeving. Welke problemen probeert clustering op te lossen?

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Herhaling en zelfstudie

Voordat je clusteringalgoritmen toepast, is het zoals we hebben geleerd een goed idee om de aard van je dataset te begrijpen. Lees hier meer over [hier](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Dit nuttige artikel](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) leidt je langs de verschillende manieren waarop uiteenlopende clusteringalgoritmen zich gedragen bij verschillende gegevensvormen.

## Opdracht

[Onderzoek andere visualisaties voor clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->