# Introduktion til klyngedannelse

Klyngedannelse er en type [ikke-overvåget læring](https://wikipedia.org/wiki/Unsupervised_learning) som forudsætter, at et datasæt er umærket, eller at dets input ikke er knyttet til foruddefinerede output. Den bruger forskellige algoritmer til at gennemgå umærkede data og gruppere dem ud fra mønstre, som den finder i dataene. 

[![No One Like You af PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Klik på billedet ovenfor for at se en video. Mens du lærer om maskinlæring med klyngedannelse, kan du nyde nogle nigerianske dancehall-numre – dette er en højt bedømt sang fra 2014 af PSquare.

## [Quiz før forelæsningen](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Introduktion

[Klyngedannelse](https://doi.org/10.1007/978-0-387-30164-8_124) er meget nyttig til udforskning af data. Lad os se, om den kan hjælpe med at finde tendenser og mønstre i den måde, det nigerianske publikum lytter til musik på.

✅ Brug et øjeblik på at tænke over, hvad klyngedannelse kan bruges til. I virkeligheden sker klyngedannelse, når du har en bunke vasketøj og skal sortere familiemedlemmernes tøj 🧦👕👖🩲. Inden for datavidenskab bruges klyngedannelse, når man forsøger at analysere en brugers præferencer eller bestemme karakteristikaene for et umærket datasæt. Klyngedannelse hjælper på en måde med at skabe orden i kaos, ligesom i en sokkeskuffe.

[![Introduktion til maskinlæring](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Klik på billedet ovenfor for at se en video: John Guttag fra MIT introducerer klyngedannelse

I en professionel sammenhæng kan klyngedannelse bruges til at bestemme ting som markedssegmentering, for eksempel hvilke aldersgrupper der køber hvilke varer. En anden anvendelse er anomalidetektion, måske til at finde svindel i et datasæt med kreditkorttransaktioner. Du kan også bruge klyngedannelse til at finde tumorer i en samling medicinske scanninger. 

✅ Tænk et øjeblik over, hvordan du måske er stødt på klyngedannelse »i virkeligheden« i forbindelse med bankvirksomhed, e-handel eller forretning.

> 🎓 Interessant nok opstod klyngeanalyse inden for antropologi og psykologi i 1930'erne. Kan du forestille dig, hvordan den kan være blevet brugt?

Du kan også bruge den til at gruppere søgeresultater – for eksempel efter shoppinglinks, billeder eller anmeldelser. Klyngedannelse er nyttig, når du har et stort datasæt, som du vil reducere og foretage en mere detaljeret analyse af. Teknikken kan derfor bruges til at lære dataene at kende, før andre modeller konstrueres.

✅ Når dine data er organiseret i klynger, tildeler du dem et klynge-id. Denne teknik kan være nyttig, når et datasæts privatliv skal beskyttes; du kan i stedet henvise til et datapunkt via dets klynge-id frem for mere afslørende identificerende data. Kan du komme i tanke om andre grunde til at henvise til et klynge-id i stedet for andre elementer i klyngen, når du skal identificere den?

Få en dybere forståelse af klyngedannelsesteknikker i dette [læringsmodul](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Kom godt i gang med klyngedannelse

[Scikit-learn tilbyder et stort udvalg](https://scikit-learn.org/stable/modules/clustering.html) af metoder til klyngedannelse. Hvilken type du vælger, afhænger af dit anvendelsesområde. Ifølge dokumentationen har hver metode forskellige fordele. Her er en forenklet tabel over de metoder, Scikit-learn understøtter, og deres relevante anvendelsesområder:

| Metodenavn                  | Anvendelsesområde                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | generelt formål, induktiv                                             |
| Affinitetsudbredelse         | mange, ujævne klynger, induktiv                                       |
| Mean-shift                   | mange, ujævne klynger, induktiv                                       |
| Spektral klyngedannelse          | få, jævne klynger, transduktiv                                       |
| Hierarkisk Ward-klyngedannelse | mange, begrænsede klynger, transduktiv                               |
| Agglomerativ klyngedannelse     | mange, begrænsede klynger, ikke-euklidiske afstande, transduktiv               |
| DBSCAN                       | ikke-flad geometri, ujævne klynger, transduktiv                       |
| OPTICS                       | ikke-flad geometri, ujævne klynger med varierende tæthed, transduktiv |
| Gaussiske blandinger            | flad geometri, induktiv                                               |
| BIRCH                        | stort datasæt med afvigere, induktiv                                 |

> 🎓 Hvordan vi opretter klynger, hænger i høj grad sammen med, hvordan vi samler datapunkter i grupper. Lad os gennemgå nogle fagudtryk:
>
> 🎓 [»Transduktiv« vs. »induktiv«](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktiv inferens udledes af observerede træningstilfælde, der knyttes til specifikke testtilfælde. Induktiv inferens udledes af træningstilfælde, der knyttes til generelle regler, som først derefter anvendes på testtilfælde. 
> 
> Et eksempel: Forestil dig, at du har et datasæt, hvor kun nogle af dataene er mærkede. Nogle elementer er »plader«, nogle er »cd'er«, og nogle er tomme. Din opgave er at tildele de tomme elementer mærkater. Hvis du vælger en induktiv tilgang, træner du en model til at finde »plader« og »cd'er« og anvender disse mærkater på dine umærkede data. Denne tilgang vil have svært ved at klassificere ting, der faktisk er »kassettebånd«. En transduktiv tilgang håndterer derimod disse ukendte data mere effektivt, fordi den grupperer lignende elementer og derefter tildeler gruppen en mærkat. I dette tilfælde kan klyngerne afspejle »runde musikgenstande« og »firkantede musikgenstande«. 
> 
> 🎓 [»Ikke-flad« vs. »flad« geometri](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Begreberne ikke-flad og flad geometri stammer fra matematisk terminologi og henviser til, hvordan afstanden mellem punkter måles ved hjælp af enten »flade« ([euklidiske](https://wikipedia.org/wiki/Euclidean_geometry)) eller »ikke-flade« (ikke-euklidiske) geometriske metoder. 
>
>»Flad« henviser i denne sammenhæng til euklidisk geometri (hvoraf dele undervises som »plangeometri«), mens ikke-flad henviser til ikke-euklidisk geometri. Hvad har geometri med maskinlæring at gøre? Jo, da begge felter har rødder i matematikken, må der være en fælles måde at måle afstande mellem punkter i klynger på. Det kan gøres på en »flad« eller »ikke-flad« måde, afhængigt af dataenes beskaffenhed. [Euklidiske afstande](https://wikipedia.org/wiki/Euclidean_distance) måles som længden af et linjestykke mellem to punkter. [Ikke-euklidiske afstande](https://wikipedia.org/wiki/Non-Euclidean_geometry) måles langs en kurve. Hvis dine visualiserede data ikke ser ud til at ligge på et plan, skal du muligvis bruge en specialiseret algoritme til at håndtere dem.
>
![Infografik om flad vs. ikke-flad geometri](../../../../translated_images/da/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografik af [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [»Afstande«](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Klynger defineres ud fra deres afstandsmatrix, dvs. afstandene mellem punkterne. Denne afstand kan måles på flere måder. Euklidiske klynger defineres ud fra gennemsnittet af punktværdierne og indeholder et »centroid« eller midtpunkt. Afstande måles derfor som afstanden til dette centroid. Ikke-euklidiske afstande henviser til »clustroider«, det punkt, der ligger tættest på de øvrige punkter. Clustroider kan igen defineres på forskellige måder.
> 
> 🎓 [»Begrænset«](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Begrænset klyngedannelse](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) indfører »semiovervåget« læring i denne ikke-overvågede metode. Relationerne mellem punkterne markeres som »må ikke forbindes« eller »skal forbindes«, så datasættet underlægges visse regler.
>
>Et eksempel: Hvis en algoritme slippes løs på en samling umærkede eller delvist mærkede data, kan de klynger, den danner, være af ringe kvalitet. I eksemplet ovenfor kan klyngerne gruppere »runde musikgenstande«, »firkantede musikgenstande«, »trekantede genstande« og »småkager«. Hvis algoritmen får nogle begrænsninger eller regler at følge (»genstanden skal være lavet af plastik«, »genstanden skal kunne frembringe musik«) kan det hjælpe med at »begrænse« algoritmen, så den træffer bedre valg.
> 
> 🎓 »Tæthed«
> 
> Data med »støj« anses for at være »tætte«. Ved nærmere undersøgelse kan afstandene mellem punkterne i hver af deres klynger vise sig at være mere eller mindre tætte eller »sammenpressede«, og derfor skal disse data analyseres med en passende klyngedannelsesmetode. [Denne artikel](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) viser forskellen på at bruge K-Means-klyngedannelse og HDBSCAN-algoritmer til at udforske et støjfyldt datasæt med ujævn klyngetæthed.

## Klyngedannelsesalgoritmer

Der findes over 100 klyngedannelsesalgoritmer, og deres anvendelse afhænger af de foreliggende datas beskaffenhed. Lad os gennemgå nogle af de vigtigste:

- **Hierarkisk klyngedannelse**. Hvis et objekt klassificeres ud fra sin nærhed til et objekt i nærheden frem for et, der er længere væk, dannes klynger ud fra afstanden mellem medlemmerne og de øvrige objekter. Scikit-learns agglomerative klyngedannelse er hierarkisk.

   ![Infografik om hierarkisk klyngedannelse](../../../../translated_images/da/hierarchical.bf59403aa43c8c47.webp)
   > Infografik af [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Centroid-klyngedannelse**. Denne populære algoritme kræver, at man vælger »k«, altså antallet af klynger, der skal dannes. Derefter finder algoritmen klyngens midtpunkt og samler data omkring dette punkt. [K-means-klyngedannelse](https://wikipedia.org/wiki/K-means_clustering) er en populær variant af centroid-klyngedannelse. Midtpunktet bestemmes af det nærmeste gennemsnit, deraf navnet. Den kvadrerede afstand fra klyngen minimeres.

   ![Infografik om centroid-klyngedannelse](../../../../translated_images/da/centroid.097fde836cf6c918.webp)
   > Infografik af [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Distributionsbaseret klyngedannelse**. Distributionsbaseret klyngedannelse bygger på statistisk modellering og fokuserer på at bestemme sandsynligheden for, at et datapunkt tilhører en klynge, og tildele det derefter. Gaussiske blandingsmetoder hører til denne type.

- **Tæthedsbaseret klyngedannelse**. Datapunkter tildeles klynger ud fra deres tæthed eller deres gruppering omkring hinanden. Datapunkter langt fra gruppen betragtes som afvigere eller støj. DBSCAN, Mean-shift og OPTICS hører til denne type klyngedannelse.

- **Gitterbaseret klyngedannelse**. For flerdimensionelle datasæt oprettes et gitter, og dataene fordeles mellem gitterets celler, hvorved der dannes klynger.

## Øvelse – klyngeinddel dine data

Klyngedannelse som teknik får stor hjælp af god visualisering, så lad os komme i gang med at visualisere vores musikdata. Denne øvelse hjælper os med at beslutte, hvilke klyngedannelsesmetoder der egner sig bedst til disse data.

1. Åbn [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) filen i denne mappe.

1. Importer `Seaborn` pakken til god datavisualisering.

    ```python
    !pip install seaborn
    ```

1. Tilføj sangdataene fra [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Indlæs en dataframe med nogle data om sangene. Gør dig klar til at udforske dataene ved at importere bibliotekerne og udskrive dataene:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Se de første par linjer med data:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Hent nogle oplysninger om dataframe ved at kalde `info()`:

    ```python
    df.info()
    ```

   Outputtet ser sådan ud:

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

1. Dobbelttjek, om der er null-værdier, ved at kalde `isnull()` og kontrollere, at summen er 0:

    ```python
    df.isnull().sum()
    ```

    Det ser godt ud:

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

1. Beskriv dataene:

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

> 🤔 Hvis vi arbejder med clustering, en uovervåget metode, der ikke kræver mærkede data, hvorfor viser vi så disse data med mærkater? De er nyttige i fasen, hvor vi udforsker dataene, men de er ikke nødvendige for, at clustering-algoritmerne kan fungere. Du kunne lige så godt fjerne kolonneoverskrifterne og henvise til dataene med kolonnenumre. 

Se på dataenes overordnede værdier. Bemærk, at popularity kan være '0', hvilket viser sange uden nogen rangering. Lad os snart fjerne dem.

1. Brug et søjlediagram til at finde ud af, hvilke genrer der er mest populære:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![mest populære](../../../../translated_images/da/popular.9c48d84b3386705f.webp)

✅ Hvis du vil se flere af de øverste værdier, kan du ændre top `[:5]` til en større værdi eller fjerne den for at se alle.

Bemærk, at når den øverste genre er angivet som 'Missing', betyder det, at Spotify ikke har klassificeret den, så lad os fjerne den.

1. Fjern manglende data ved at filtrere dem fra

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Kontrollér nu genrerne igen:

    ![most popular](../../../../translated_images/da/all-genres.1d56ef06cefbfcd6.webp)

1. De tre øverste genrer dominerer klart dette datasæt. Lad os fokusere på `afro dancehall`, `afropop`, og `nigerian pop`, og filtrere desuden datasættet, så alt med en popularitetsværdi på 0 fjernes (hvilket betyder, at det ikke blev klassificeret med en popularitetsværdi i datasættet og derfor kan betragtes som støj i denne sammenhæng):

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

1. Foretag en hurtig test for at se, om dataene korrelerer på nogen særligt stærk måde:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korrelationer](../../../../translated_images/da/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Er der nogen konvergens i dette datasæt omkring en sangs opfattede popularitet og dansbarhed? Et FacetGrid viser, at der er koncentriske cirkler, som flugter, uanset genre. Kan det være, at nigeriansk smag samler sig omkring et bestemt niveau af dansbarhed for denne genre?  

✅ Prøv forskellige datapunkter (energy, loudness, speechiness) samt flere eller andre musikgenrer. Hvad kan du finde ud af? Se på `df.describe()` tabellen for at se den overordnede spredning af datapunkterne.

### Øvelse – datafordeling

Er disse tre genrer væsentligt forskellige med hensyn til deres oplevede dansbarhed baseret på deres popularitet?

1. Undersøg datafordelingen for popularitet og dansbarhed for vores tre mest populære genrer langs en given x- og y-akse.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Du kan finde koncentriske cirkler omkring et generelt konvergenspunkt, som viser fordelingen af punkterne.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/da/distribution.9be11df42356ca95.webp)

1. Opret et spredningsdiagram:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Et spredningsdiagram med de samme akser viser et lignende mønster af konvergens

    ![Facetgrid](../../../../translated_images/da/facetgrid.9b2e65ce707eba1f.webp)

Generelt kan du bruge spredningsdiagrammer til at vise klynger af data, når du arbejder med clustering, så det er meget nyttigt at mestre denne type visualisering. I næste lektion bruger vi disse filtrerede data med k-means-clustering til at finde grupper i dataene, der ser ud til at overlappe på interessante måder.

---

## 🚀Udfordring

Som forberedelse til næste lektion kan du lave et diagram over de forskellige clustering-algoritmer, du kan finde og bruge i et produktionsmiljø. Hvilke typer problemer forsøger clustering at løse?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Opsummering og selvstudium

Som vi har lært, er det en god idé at forstå dit datasæts karakter, før du anvender clustering-algoritmer. Læs mere om emnet [her](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Denne nyttige artikel](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) guider dig gennem de forskellige måder, forskellige clustering-algoritmer fungerer på, afhængigt af dataenes forskellige former.

## Opgave

[Undersøg andre visualiseringer af clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->