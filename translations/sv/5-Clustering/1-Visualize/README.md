# Introduktion till klustring

Klustring är en typ av [oövervakad inlärning](https://wikipedia.org/wiki/Unsupervised_learning) som förutsätter att en datamängd är omärkt eller att dess indata inte är parade med fördefinierade utdata. Den använder olika algoritmer för att sortera omärkta data och skapa grupper utifrån mönster som den urskiljer i data. 

[![No One Like You av PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Klicka på bilden ovan för att se en video. Medan du studerar maskininlärning med klustring kan du lyssna på några nigerianska dancehall-låtar – det här är en högt rankad låt från 2014 av PSquare.

## [Förkunskapstest](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Introduktion

[Klustring](https://doi.org/10.1007/978-0-387-30164-8_124) är mycket användbart för datautforskning. Låt oss se om det kan hjälpa oss att upptäcka trender och mönster i hur nigeriansk publik lyssnar på musik.

✅ Ta en minut och fundera över hur klustring kan användas. I verkliga livet sker klustring när du har en hög med tvätt och behöver sortera familjemedlemmarnas kläder 🧦👕👖🩲. Inom datavetenskap sker klustring när man försöker analysera en användares preferenser eller fastställa egenskaperna hos en omärkt datamängd. Klustring hjälper på sätt och vis till att bringa ordning i kaos, ungefär som en strumplåda.

[![Introduktion till maskininlärning](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Klicka på bilden ovan för att se en video: John Guttag från MIT introducerar klustring

I professionella sammanhang kan klustring användas för att fastställa exempelvis marknadssegmentering och vilka åldersgrupper som köper vilka produkter. Ett annat användningsområde är avvikelsedetektering, till exempel för att upptäcka bedrägerier i en datamängd med kreditkortstransaktioner. Du kan också använda klustring för att identifiera tumörer i en serie medicinska bildskanningar. 

✅ Fundera en stund på hur du kan ha stött på klustring ”i verkligheten”, inom bank-, e-handels- eller affärsverksamhet.

> 🎓 Intressant nog uppstod klusteranalys inom antropologi och psykologi på 1930-talet. Kan du föreställa dig hur den kan ha använts?

Du kan också använda den för att gruppera sökresultat, till exempel efter shoppinglänkar, bilder eller recensioner. Klustring är användbart när du har en stor datamängd som du vill reducera och analysera mer detaljerat. Tekniken kan alltså användas för att lära sig mer om data innan andra modeller byggs upp.

✅ När dina data har ordnats i kluster tilldelar du dem ett kluster-ID. Tekniken kan vara användbar för att skydda en datamängds integritet; i stället för mer avslöjande identifierande data kan du hänvisa till en datapunkt med dess kluster-ID. Kan du komma på andra skäl till att hänvisa till ett kluster-ID i stället för andra element i klustret när du identifierar det?

Fördjupa din förståelse för klustringstekniker i den här [inlärningsmodulen](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Kom igång med klustring

[Scikit-learn erbjuder ett stort urval](https://scikit-learn.org/stable/modules/clustering.html) av metoder för att utföra klustring. Vilken typ du väljer beror på ditt användningsfall. Enligt dokumentationen har varje metod olika fördelar. Här är en förenklad tabell över metoderna som Scikit-learn stöder och deras lämpliga användningsfall:

| Metodnamn                  | Användningsfall                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | allmän användning, induktiv                                             |
| Affinitetspropagering         | många ojämna kluster, induktiv                                       |
| Mean-shift                   | många ojämna kluster, induktiv                                       |
| Spektralklustring          | få jämna kluster, transduktiv                                       |
| Ward-hierarkisk klustring | många begränsade kluster, transduktiv                               |
| Agglomerativ klustring     | många begränsade kluster, icke-euklidiska avstånd, transduktiv               |
| DBSCAN                       | icke-plan geometri, ojämna kluster, transduktiv                       |
| OPTICS                       | icke-plan geometri, ojämna kluster med varierande täthet, transduktiv |
| Gaussiska blandningar            | plan geometri, induktiv                                               |
| BIRCH                        | stor datamängd med avvikare, induktiv                                 |

> 🎓 Hur vi skapar kluster har mycket att göra med hur vi samlar datapunkterna i grupper. Låt oss gå igenom några begrepp:
>
> 🎓 [”Transduktiv” kontra ”induktiv”](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktiv slutledning bygger på observerade träningsfall som mappas till specifika testfall. Induktiv slutledning bygger på träningsfall som mappas till allmänna regler, vilka sedan tillämpas på testfall. 
> 
> Ett exempel: Tänk dig att du har en datamängd som bara delvis är märkt. Vissa saker är ”LP-skivor”, andra är ”CD-skivor” och några saknar märkning. Din uppgift är att märka de omärkta. Om du väljer ett induktivt tillvägagångssätt tränar du en modell på ”LP-skivor” och ”CD-skivor” och tillämpar sedan dessa etiketter på dina omärkta data. Det här tillvägagångssättet har svårt att klassificera saker som faktiskt är ”kassettband”. Ett transduktivt tillvägagångssätt hanterar däremot dessa okända data mer effektivt, eftersom det grupperar liknande objekt och sedan tilldelar gruppen en etikett. I det här fallet kan klustren motsvara ”runda musikprylar” och ”fyrkantiga musikprylar”. 
> 
> 🎓 [”Icke-plan” kontra ”plan” geometri](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Icke-plan kontra plan geometri bygger på matematisk terminologi och syftar på hur avstånden mellan punkter mäts med antingen ”plan” ([euklidiska](https://wikipedia.org/wiki/Euclidean_geometry)) eller ”icke-plan” (icke-euklidiska) geometriska metoder. 
>
>”Plan” syftar här på euklidisk geometri (som delvis lärs ut som ”plangeometri”), medan icke-plan syftar på icke-euklidisk geometri. Vad har geometri med maskininlärning att göra? Jo, eftersom båda fälten har sina rötter i matematiken måste det finnas ett gemensamt sätt att mäta avstånd mellan punkter i kluster. Det kan göras på ett ”plant” eller ”icke-plant” sätt, beroende på datans natur. [Euklidiska avstånd](https://wikipedia.org/wiki/Euclidean_distance) mäts som längden på ett linjesegment mellan två punkter. [Icke-euklidiska avstånd](https://wikipedia.org/wiki/Non-Euclidean_geometry) mäts längs en kurva. Om dina data, när de visualiseras, verkar inte ligga på ett plan kan du behöva använda en specialiserad algoritm för att hantera dem.
>
![Infografik om plan och icke-plan geometri](../../../../translated_images/sv/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografik av [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [”Avstånd”](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Kluster definieras av sin avståndsmatris, det vill säga avstånden mellan punkterna. Dessa avstånd kan mätas på flera sätt. Euklidiska kluster definieras av medelvärdet av punktvärdena och innehåller en ”centroid”, eller mittpunkt. Avstånden mäts alltså till denna centroid. Icke-euklidiska avstånd hänvisar till ”klustroider”, den punkt som ligger närmast de andra punkterna. Klustroider kan i sin tur definieras på olika sätt.
> 
> 🎓 [”Begränsad”](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Begränsad klustring](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) inför ”halvövervakad” inlärning i denna oövervakade metod. Relationerna mellan punkter markeras som ”får inte länkas” eller ”måste länkas”, så att vissa regler tvingas på datamängden.
>
>Ett exempel: Om en algoritm släpps lös på en samling omärkta eller delvis märkta data kan klustren den skapar vara av dålig kvalitet. I exemplet ovan kan klustren gruppera ”runda musikprylar”, ”fyrkantiga musikprylar”, ”triangulära saker” och ”kakor”. Om algoritmen får vissa begränsningar eller regler att följa (”föremålet måste vara gjort av plast”, ”föremålet måste kunna spela musik”) kan det hjälpa till att ”begränsa” algoritmen så att den fattar bättre beslut.
> 
> 🎓 ”Täthet”
> 
> Data som är ”brusig” anses vara ”tät”. Närmare granskning kan visa att avstånden mellan punkterna i vart och ett av klustren är mer eller mindre täta, eller ”trånga”. Därför behöver dessa data analyseras med en lämplig klustringsmetod. [Den här artikeln](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) visar skillnaden mellan att använda K-Means-klustring och HDBSCAN-algoritmer för att utforska en brusig datamängd med ojämn klustertäthet.

## Klustringsalgoritmer

Det finns över 100 klustringsalgoritmer, och vilken som används beror på de aktuella datans natur. Låt oss gå igenom några av de viktigaste:

- **Hierarkisk klustring**. Om ett objekt klassificeras utifrån närheten till ett närliggande objekt i stället för ett objekt längre bort bildas kluster utifrån medlemmarnas avstånd till och från andra objekt. Scikit-learns agglomerativa klustring är hierarkisk.

   ![Infografik om hierarkisk klustring](../../../../translated_images/sv/hierarchical.bf59403aa43c8c47.webp)
   > Infografik av [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Centroidklustring**. Den här populära algoritmen kräver att man väljer ”k”, alltså antalet kluster som ska bildas. Därefter fastställer algoritmen ett klusters mittpunkt och samlar data runt den punkten. [K-means-klustring](https://wikipedia.org/wiki/K-means_clustering) är en populär variant av centroidklustring. Mittpunkten fastställs utifrån närmaste medelvärde, därav namnet. Den kvadrerade distansen från klustret minimeras.

   ![Infografik om centroidklustring](../../../../translated_images/sv/centroid.097fde836cf6c918.webp)
   > Infografik av [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Distributionsbaserad klustring**. Distributionsbaserad klustring bygger på statistisk modellering och går ut på att fastställa sannolikheten för att en datapunkt tillhör ett kluster och tilldela den därefter. Gaussiska blandningsmetoder hör till denna typ.

- **Täthetsbaserad klustring**. Datapunkter tilldelas kluster utifrån sin täthet, eller hur de grupperar sig kring varandra. Datapunkter långt från gruppen betraktas som avvikare eller brus. DBSCAN, Mean-shift och OPTICS hör till denna typ av klustring.

- **Rutnätsbaserad klustring**. För flerdimensionella datamängder skapas ett rutnät och data delas upp mellan rutnätets celler, vilket skapar kluster.

## Övning – klustra dina data

Klustring som teknik underlättas mycket av god visualisering, så låt oss börja med att visualisera våra musikdata. Den här övningen hjälper oss att avgöra vilka klustringsmetoder som passar bäst för just dessa data.

1. Öppna [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) filen i den här mappen.

1. Importera `Seaborn` paketet för god datavisualisering.

    ```python
    !pip install seaborn
    ```

1. Lägg till låtdata från [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Läs in en dataframe med information om låtarna. Förbered dig på att utforska data genom att importera biblioteken och skriva ut data:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Kontrollera de första raderna med data:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Hämta lite information om dataframe-objektet genom att anropa `info()`:

    ```python
    df.info()
    ```

   Utdata ser ut så här:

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

1. Kontrollera igen att det inte finns några nullvärden genom att anropa `isnull()` och verifiera att summan är 0:

    ```python
    df.isnull().sum()
    ```

    Ser bra ut:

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

1. Beskriv data:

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

> 🤔 Om vi arbetar med klustring, en oövervakad metod som inte kräver etiketterade data, varför visar vi då dessa data med etiketter? De är användbara under datautforskningsfasen, men de behövs inte för att klustringsalgoritmerna ska fungera. Du kan lika gärna ta bort kolumnrubrikerna och hänvisa till data med kolumnnummer. 

Titta på datans allmänna värden. Observera att popularity kan vara '0', vilket visar låtar som inte har någon rankning. Vi tar bort dem strax.

1. Använd ett stapeldiagram för att ta reda på de populäraste genrerna:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![populärast](../../../../translated_images/sv/popular.9c48d84b3386705f.webp)

✅ Om du vill se fler toppvärden ändrar du top `[:5]` till ett större värde, eller tar bort det för att se alla.

Observera att när den främsta genren anges som 'Missing' betyder det att Spotify inte har klassificerat den, så låt oss ta bort den.

1. Ta bort saknade data genom att filtrera bort dem

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Kontrollera nu genrerna igen:

    ![most popular](../../../../translated_images/sv/all-genres.1d56ef06cefbfcd6.webp)

1. De tre främsta genrerna dominerar datasetet med god marginal. Låt oss fokusera på `afro dancehall`, `afropop`, och `nigerian pop`och filtrera dessutom datasetet så att allt med popularitetsvärdet 0 tas bort (vilket betyder att det inte tilldelades något popularitetsvärde i datasetet och därför kan betraktas som brus i vårt sammanhang):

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

1. Gör ett snabbt test för att se om data korrelerar på något särskilt starkt sätt:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korrelationer](../../../../translated_images/sv/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Finns det någon konvergens i datasetet mellan en låts upplevda popularitet och dansbarhet? Ett FacetGrid visar koncentriska cirklar som ligger i linje med varandra, oavsett genre. Kan det vara så att nigeriansk musiksmak inom den här genren samlas kring en viss nivå av dansbarhet?  

✅ Prova olika datapunkter (energi, ljudstyrka, talandel) och fler eller andra musikgenrer. Vad kan du upptäcka? Ta en titt på `df.describe()` tabellen för att se den allmänna spridningen av datapunkterna.

### Övning – datafördelning

Skiljer sig dessa tre genrer markant åt när det gäller hur deras dansbarhet uppfattas, baserat på populariteten?

1. Undersök datafördelningen för popularitet och dansbarhet hos våra tre främsta genrer längs en x- och y-axel.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Du kan se koncentriska cirklar kring en generell konvergenspunkt som visar datapunkternas fördelning.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/sv/distribution.9be11df42356ca95.webp)

1. Skapa ett spridningsdiagram:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Ett spridningsdiagram med samma axlar visar ett liknande konvergensmönster

    ![Facetgrid](../../../../translated_images/sv/facetgrid.9b2e65ce707eba1f.webp)

I allmänhet kan du använda spridningsdiagram för att visa datakluster vid klustring, så det är mycket användbart att behärska den här typen av visualisering. I nästa lektion använder vi dessa filtrerade data och k-means-klustring för att hitta grupper i datan som verkar överlappa på intressanta sätt.

---

## 🚀Utmaning

Förbered dig inför nästa lektion genom att skapa ett diagram över de olika klustringsalgoritmer som du kan hitta och använda i en produktionsmiljö. Vilka typer av problem försöker klustringen lösa?

## [Quiz efter föreläsningen](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Repetition och självstudier

Som vi har lärt oss är det en god idé att förstå egenskaperna hos ditt dataset innan du tillämpar klustringsalgoritmer. Läs mer om detta ämne [här](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Den här användbara artikeln](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) går igenom hur olika klustringsalgoritmer beter sig med olika dataformer.

## Uppgift

[Undersök andra visualiseringar för klustring](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->