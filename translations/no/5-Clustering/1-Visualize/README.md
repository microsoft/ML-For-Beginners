# Introduksjon til klyngedannelse

Klyngedannelse er en type [uovervåket læring](https://wikipedia.org/wiki/Unsupervised_learning) som forutsetter at et datasett er umerket, eller at inndataene ikke er koblet til forhåndsdefinerte utdata. Den bruker ulike algoritmer til å gå gjennom umerkede data og opprette grupperinger basert på mønstre den finner i dataene. 

[![No One Like You av PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Klikk på bildet ovenfor for å se en video. Mens du lærer om maskinlæring med klyngedannelse, kan du kose deg med noen nigerianske dancehall-låter – dette er en høyt rangert sang fra 2014 av PSquare.

## [Quiz før forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Introduksjon

[Klyngedannelse](https://doi.org/10.1007/978-0-387-30164-8_124) er svært nyttig for datautforskning. La oss se om det kan bidra til å avdekke trender og mønstre i hvordan nigerianske lyttere hører på musikk.

✅ Bruk et øyeblikk på å tenke over hva klyngedannelse kan brukes til. I virkeligheten skjer klyngedannelse hver gang du har en haug med skittentøy og må sortere familiemedlemmenes klær 🧦👕👖🩲. Innen datavitenskap skjer klyngedannelse når man prøver å analysere en brukers preferanser eller finne egenskapene til et umerket datasett. Klyngedannelse bidrar på en måte til å skape orden i kaoset, omtrent som i en sokkeskuff.

[![Introduksjon til maskinlæring](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Klikk på bildet ovenfor for å se en video: John Guttag fra MIT introduserer klyngedannelse

I en profesjonell sammenheng kan klyngedannelse brukes til å identifisere ting som markedssegmenter, for eksempel hvilke aldersgrupper som kjøper hvilke varer. En annen bruk er avviksdeteksjon, kanskje for å oppdage svindel i et datasett med kredittkorttransaksjoner. Du kan også bruke klyngedannelse til å identifisere svulster i en samling medisinske skanninger. 

✅ Tenk et øyeblikk på hvordan du kan ha støtt på klyngedannelse «i praksis», i en bank-, netthandels- eller forretningssammenheng.

> 🎓 Interessant nok oppsto klyngeanalyse innen antropologi og psykologi på 1930-tallet. Kan du forestille deg hvordan den kan ha blitt brukt?

Du kan også bruke den til å gruppere søkeresultater – for eksempel etter handlelenker, bilder eller anmeldelser. Klyngedannelse er nyttig når du har et stort datasett som du vil redusere og utføre en mer detaljert analyse av. Teknikken kan derfor brukes til å lære om dataene før andre modeller bygges.

✅ Når dataene dine er organisert i klynger, tilordner du dem en klynge-ID. Denne teknikken kan være nyttig for å bevare personvernet i et datasett: Du kan vise til et datapunkt med klynge-ID-en i stedet for med mer avslørende, identifiserende data. Kan du komme på andre grunner til å vise til en klynge-ID i stedet for andre elementer i klyngen når du skal identifisere den?

Fordyp deg i klyngedannelsesteknikker i denne [læringsmodulen](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Kom i gang med klyngedannelse

[Scikit-learn tilbyr et stort utvalg](https://scikit-learn.org/stable/modules/clustering.html) av metoder for klyngedannelse. Hvilken type du velger, avhenger av bruksområdet ditt. Ifølge dokumentasjonen har hver metode ulike fordeler. Her er en forenklet tabell over metodene Scikit-learn støtter, og hvilke bruksområder de passer til:

| Metodenavn                  | Bruksområde                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | generell bruk, induktiv                                             |
| Affinitetsutbredelse         | mange ujevne klynger, induktiv                                       |
| Mean-shift                   | mange ujevne klynger, induktiv                                       |
| Spektral klyngedannelse          | få, jevne klynger, transduktiv                                       |
| Hierarkisk Ward-klyngedannelse | mange begrensede klynger, transduktiv                               |
| Agglomerativ klyngedannelse     | mange begrensninger, ikke-euklidiske avstander, transduktiv               |
| DBSCAN                       | ikke-plan geometri, ujevne klynger, transduktiv                       |
| OPTICS                       | ikke-plan geometri, ujevne klynger med varierende tetthet, transduktiv |
| Gaussiske blandinger            | plan geometri, induktiv                                               |
| BIRCH                        | stort datasett med avvikere, induktiv                                 |

> 🎓 Hvordan vi lager klynger, har mye å gjøre med hvordan vi samler datapunkter i grupper. La oss gå gjennom noen begreper:
>
> 🎓 [«Transduktiv» kontra «induktiv»](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktiv inferens utledes fra observerte treningseksempler som samsvarer med bestemte testeksempler. Induktiv inferens utledes fra treningseksempler som gir generelle regler, som først deretter brukes på testeksempler. 
> 
> Et eksempel: Tenk deg at du har et datasett som bare er delvis merket. Noen ting er «plater», noen er «CD-er», og noen er uten merking. Jobben din er å sette merkelapper på dem som mangler. Hvis du velger en induktiv tilnærming, trener du en modell til å finne «plater» og «CD-er» og bruker disse merkelappene på de umerkede dataene. Denne tilnærmingen vil ha problemer med å klassifisere ting som egentlig er «kassettbånd». En transduktiv tilnærming håndterer derimot disse ukjente dataene mer effektivt, siden den grupperer lignende elementer og deretter tilordner en merkelapp til en gruppe. I dette tilfellet kan klyngene gjenspeile «runde musikalske ting» og «firkantede musikalske ting». 
> 
> 🎓 [«Ikke-plan» kontra «plan» geometri](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Begrepene ikke-plan og plan geometri, som stammer fra matematisk terminologi, viser til måling av avstander mellom punkter ved hjelp av enten «plan» ([euklidiske](https://wikipedia.org/wiki/Euclidean_geometry)) eller «ikke-plane» (ikke-euklidiske) geometriske metoder. 
>
>«Plan» viser her til euklidisk geometri (deler av denne undervises som «plangeometri»), og ikke-plan viser til ikke-euklidisk geometri. Hva har geometri med maskinlæring å gjøre? Jo, siden begge fagfeltene har røtter i matematikk, må det finnes en felles måte å måle avstander mellom punkter i klynger på. Dette kan gjøres på en «plan» eller «ikke-plan» måte, avhengig av dataenes art. [Euklidiske avstander](https://wikipedia.org/wiki/Euclidean_distance) måles som lengden på et linjestykke mellom to punkter. [Ikke-euklidiske avstander](https://wikipedia.org/wiki/Non-Euclidean_geometry) måles langs en kurve. Hvis de visualiserte dataene dine ser ut til ikke å ligge på et plan, kan det hende du må bruke en spesialisert algoritme for å håndtere dem.
>
![Infografikk om plan og ikke-plan geometri](../../../../translated_images/no/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografikk av [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [«Avstander»](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Klynger defineres av avstandsmatrisen sin, for eksempel avstandene mellom punktene. Denne avstanden kan måles på flere måter. Euklidiske klynger defineres av gjennomsnittet av punktverdiene og inneholder et «sentroidepunkt», eller et sentrumspunkt. Avstander måles dermed som avstanden til dette sentroidepunktet. Ikke-euklidiske avstander viser til «klustroider», altså punktet som ligger nærmest de andre punktene. Klustroider kan i sin tur defineres på ulike måter.
> 
> 🎓 [«Begrenset»](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Begrenset klyngedannelse](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) innfører «halvveis overvåket» læring i denne uovervåkede metoden. Relasjonene mellom punkter merkes som «kan ikke kobles» eller «må kobles», slik at datasettet blir underlagt bestemte regler.
>
>Et eksempel: Hvis en algoritme får arbeide fritt med en samling umerkede eller delvis merkede data, kan klyngene den lager, være av dårlig kvalitet. I eksemplet ovenfor kan klyngene gruppere «runde musikalske ting», «firkantede musikalske ting», «trekantede ting» og «kjeks». Hvis den får noen begrensninger eller regler å følge («elementet må være laget av plast», «elementet må kunne lage musikk») kan dette bidra til å «begrense» algoritmen, slik at den tar bedre valg.
> 
> 🎓 «Tetthet»
> 
> Data som er «støyete», regnes som «tette». Ved nærmere undersøkelse kan avstandene mellom punktene i hver av klyngene være mer eller mindre tette, eller «sammentrengte». Derfor må disse dataene analyseres med en passende klyngemetode. [Denne artikkelen](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) viser forskjellen på å bruke K-Means-klyngedannelse kontra HDBSCAN-algoritmer for å utforske et støyete datasett med ujevn klyng tetthet.

## Klyngedannelsesalgoritmer

Det finnes over 100 klyngedannelsesalgoritmer, og bruken av dem avhenger av hvilke data man har. La oss se på noen av de viktigste:

- **Hierarkisk klyngedannelse**. Hvis et objekt klassifiseres ut fra nærheten til et objekt i nærheten, i stedet for et som er lenger unna, dannes klynger basert på avstanden mellom medlemmene og andre objekter. Scikit-learns agglomerative klyngedannelse er hierarkisk.

   ![Infografikk om hierarkisk klyngedannelse](../../../../translated_images/no/hierarchical.bf59403aa43c8c47.webp)
   > Infografikk av [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Sentroidebasert klyngedannelse**. Denne populære algoritmen krever at man velger «k», altså antallet klynger som skal dannes. Deretter finner algoritmen sentrumspunktet i en klynge og samler data rundt dette punktet. [K-means-klyngedannelse](https://wikipedia.org/wiki/K-means_clustering) er en populær variant av sentroidebasert klyngedannelse. Sentrumspunktet bestemmes av det nærmeste gjennomsnittet, derav navnet. Den kvadrerte avstanden fra klyngen minimeres.

   ![Infografikk om sentroidebasert klyngedannelse](../../../../translated_images/no/centroid.097fde836cf6c918.webp)
   > Infografikk av [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Distribusjonsbasert klyngedannelse**. Distribusjonsbasert klyngedannelse bygger på statistisk modellering og går ut på å fastslå sannsynligheten for at et datapunkt tilhører en klynge, og tilordne det deretter. Gaussiske blandingsmetoder hører til denne typen.

- **Tetthetsbasert klyngedannelse**. Datapunkter tilordnes klynger basert på tettheten deres, eller på hvordan de grupperer seg rundt hverandre. Datapunkter langt fra gruppen regnes som avvikere eller støy. DBSCAN, Mean-shift og OPTICS hører til denne typen klyngedannelse.

- **Rutenettbasert klyngedannelse**. For flerdimensjonale datasett opprettes et rutenett, og dataene fordeles mellom cellene i rutenettet. Slik dannes klynger.

## Øvelse – klyngedann dataene dine

Klyngedannelse som teknikk får god hjelp av riktig visualisering, så la oss begynne med å visualisere musikkdataene våre. Denne øvelsen hjelper oss med å avgjøre hvilke klyngedannelsesmetoder som passer best til disse dataene.

1. Åpne [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) filen i denne mappen.

1. Importer `Seaborn` pakken for god datavisualisering.

    ```python
    !pip install seaborn
    ```

1. Legg til sangdataene fra [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Last inn et datafram med noen opplysninger om sangene. Gjør deg klar til å utforske disse dataene ved å importere bibliotekene og skrive ut dataene:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Se på de første linjene med data:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Hent litt informasjon om DataFrame-en ved å kalle `info()`:

    ```python
    df.info()
    ```

   Resultatet ser slik ut:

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

1. Dobbeltsjekk om det finnes nullverdier ved å kalle `isnull()` og kontrollere at summen er 0:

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

> 🤔 Hvis vi jobber med klyngedannelse, en uovervåket metode som ikke krever merkede data, hvorfor viser vi da disse dataene med etiketter? I utforskningsfasen for dataene er de nyttige, men de er ikke nødvendige for at klyngedannelsesalgoritmene skal fungere. Du kan like gjerne fjerne kolonneoverskriftene og vise til dataene med kolonnenummer. 

Se på de generelle verdiene i dataene. Merk at populariteten kan være «0», noe som viser sanger som ikke har noen rangering. La oss fjerne disse om litt.

1. Bruk et stolpediagram for å finne ut hvilke sjangre som er mest populære:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![mest populære](../../../../translated_images/no/popular.9c48d84b3386705f.webp)

✅ Hvis du vil se flere toppverdier, kan du endre top `[:5]` til en høyere verdi eller fjerne den for å se alle.

Merk at når den øverste sjangeren er oppført som «Missing», betyr det at Spotify ikke har klassifisert den. La oss derfor fjerne den.

1. Fjern manglende data ved å filtrere dem bort

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Sjekk sjangrene på nytt:

    ![most popular](../../../../translated_images/no/all-genres.1d56ef06cefbfcd6.webp)

1. De tre øverste sjangrene dominerer klart dette datasettet. La oss konsentrere oss om `afro dancehall`, `afropop`, og `nigerian pop`, og i tillegg filtrere datasettet for å fjerne alt med en popularitetsverdi på 0 (det vil si at det ikke ble klassifisert med en popularitetsverdi i datasettet, og at det derfor kan regnes som støy for våre formål):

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

1. Gjør en rask test for å se om dataene korrelerer på noen spesielt tydelig måte:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korrelasjoner](../../../../translated_images/no/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Er det noen samling av datapunkter i dette datasettet rundt en sangs opplevde popularitet og dansbarhet? Et FacetGrid viser konsentriske sirkler som ligger på linje, uavhengig av sjanger. Kan det være at nigeriansk musikksmak samler seg rundt et bestemt nivå av dansbarhet for denne sjangeren?  

✅ Prøv ulike datapunkter (energy, loudness, speechiness) og flere eller andre musikksjangre. Hva finner du ut? Ta en titt på `df.describe()` tabellen for å se den generelle spredningen av datapunktene.

### Øvelse – datafordeling

Er disse tre sjangrene vesentlig forskjellige når det gjelder opplevd dansbarhet, basert på populariteten deres?

1. Undersøk datafordelingen for popularitet og dansbarhet i de tre øverste sjangrene langs en gitt x- og y-akse.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Du kan oppdage konsentriske sirkler rundt et generelt samlingspunkt, som viser fordelingen av datapunktene.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/no/distribution.9be11df42356ca95.webp)

1. Lag et spredningsdiagram:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Et spredningsdiagram med de samme aksene viser et lignende mønster av samling

    ![Facetgrid](../../../../translated_images/no/facetgrid.9b2e65ce707eba1f.webp)

Generelt kan du bruke spredningsdiagrammer til å vise dataklynger når du arbeider med klyngedannelse. Derfor er det svært nyttig å mestre denne typen visualisering. I neste leksjon bruker vi disse filtrerte dataene og k-means-klyngedannelse for å finne grupper i dataene som ser ut til å overlappe på interessante måter.

---

## 🚀Utfordring

Forbered deg til neste leksjon ved å lage et diagram over de ulike klyngedannelsesalgoritmene du kan komme til å oppdage og bruke i et produksjonsmiljø. Hvilke typer problemer forsøker klyngedannelsen å løse?

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Repetisjon og selvstudium

Før du bruker klyngedannelsesalgoritmer, er det som vi har lært, lurt å forstå hva slags datasett du har. Les mer om dette emnet [her](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Denne nyttige artikkelen](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) viser deg trinn for trinn hvordan ulike klyngedannelsesalgoritmer oppfører seg med forskjellige dataformer.

## Oppgave

[Undersøk andre visualiseringer for klyngedannelse](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->