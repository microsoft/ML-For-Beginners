# Uvod v grozdenje

Grozdenje je vrsta [nenadzorovanega učenja](https://wikipedia.org/wiki/Unsupervised_learning) ki predpostavlja, da je nabor podatkov neoznačen oziroma da njegovi vhodi niso povezani z vnaprej določenimi izhodi. Za pregledovanje neoznačenih podatkov in njihovo razvrščanje v skupine glede na vzorce, ki jih zazna v podatkih, uporablja različne algoritme. 

[![No One Like You skupine PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Kliknite zgornjo sliko za ogled videoposnetka. Med učenjem strojnega učenja z grozdenjem prisluhnite nekaj nigerijskim skladbam v slogu dancehall – to je ena najbolje ocenjenih skladb skupine PSquare iz leta 2014.

## [Kviz pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Uvod

[Grozdenje](https://doi.org/10.1007/978-0-387-30164-8_124) je zelo uporabno za raziskovanje podatkov. Poglejmo, ali lahko z njim odkrijemo trende in vzorce v načinu, kako nigerijsko občinstvo posluša glasbo.

✅ Vzemite si minuto in razmislite o načinih uporabe grozdenja. V resničnem življenju do grozdenja pride, kadar imate kup perila in morate razvrstiti oblačila članov svoje družine 🧦👕👖🩲. V podatkovni znanosti pride do grozdenja, ko poskušamo analizirati uporabnikove preference ali določiti značilnosti neoznačenega nabora podatkov. Grozdenje na neki način pomaga osmisliti kaos, podobno kot predal z nogavicami.

[![Uvod v strojno učenje](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Kliknite zgornjo sliko za ogled videoposnetka: John Guttag z MIT-a predstavi grozdenje

V poslovnem okolju lahko grozdenje uporabimo za določanje tržnih segmentov ali na primer za ugotavljanje, katere izdelke kupujejo posamezne starostne skupine. Uporabno je tudi za zaznavanje anomalij, denimo za odkrivanje goljufij v naboru podatkov o transakcijah s kreditnimi karticami. Z grozdenjem lahko določate tudi tumorje v zbirki medicinskih posnetkov. 

✅ Za trenutek razmislite, kje ste morda naleteli na grozdenje »v praksi« – v bančnem, spletnem trgovskem ali poslovnem okolju.

> 🎓 Zanimivo je, da se je analiza grozdov v 30. letih 20. stoletja začela uporabljati na področjih antropologije in psihologije. Si predstavljate, kako bi jo lahko uporabljali?

Lahko bi ga uporabili tudi za združevanje rezultatov iskanja, na primer po povezavah do trgovin, slikah ali ocenah. Grozdenje je uporabno, kadar imate velik nabor podatkov, ki ga želite zmanjšati in podrobneje analizirati; zato lahko to tehniko uporabite za spoznavanje podatkov, še preden sestavite druge modele.

✅ Ko podatke uredite v grozde, jim dodelite ID grozda. Ta tehnika je lahko koristna za ohranjanje zasebnosti nabora podatkov: namesto bolj razkrivajočih identifikacijskih podatkov se lahko na podatkovno točko sklicujete z ID-jem njenega grozda. Se lahko domislite še kakšnega razloga, zakaj bi za prepoznavanje podatkovne točke uporabili ID grozda namesto drugih elementov grozda?

Poglobite svoje razumevanje tehnik grozdenja v tem [učnem modulu](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Začetek z grozdenjem

[Scikit-learn ponuja veliko izbiro](https://scikit-learn.org/stable/modules/clustering.html) metod za izvajanje grozdenja. Izbira je odvisna od vašega primera uporabe. Kot je navedeno v dokumentaciji, ima vsaka metoda različne prednosti. Tukaj je poenostavljena tabela metod, ki jih podpira Scikit-learn, in njihovih ustreznih primerov uporabe:

| Ime metode                  | Primer uporabe                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | splošna namembnost, induktivno                                             |
| Afinitetno širjenje         | veliko neenakomernih grozdov, induktivno                                       |
| Mean-shift                   | veliko neenakomernih grozdov, induktivno                                       |
| Spektralno grozdenje          | malo enakomernih grozdov, transduktivno                                       |
| Wardovo hierarhično grozdenje | veliko omejenih grozdov, transduktivno                               |
| Aglomerativno grozdenje     | veliko omejitev, neevklidske razdalje, transduktivno               |
| DBSCAN                       | neploščata geometrija, neenakomerni grozdi, transduktivno                       |
| OPTICS                       | neploščata geometrija, neenakomerni grozdi s spremenljivo gostoto, transduktivno |
| Gaussove zmesi            | ploščata geometrija, induktivno                                               |
| BIRCH                        | velik nabor podatkov z osamelci, induktivno                                 |

> 🎓 Način ustvarjanja grozdov je v veliki meri odvisen od tega, kako združujemo podatkovne točke v skupine. Pojasnimo nekaj izrazov:
>
> 🎓 [»Transduktivno« proti »induktivnemu«](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktivno sklepanje izhaja iz opaženih učnih primerov, ki se preslikajo v določene testne primere. Induktivno sklepanje izhaja iz učnih primerov, iz katerih se izpeljejo splošna pravila, ki se šele nato uporabijo za testne primere. 
> 
> Primer: Predstavljajte si, da imate nabor podatkov, ki je označen le delno. Nekaj elementov so »vinilne plošče«, nekaj »zgoščenke«, nekateri pa so prazni. Vaša naloga je, da praznim elementom dodelite oznake. Če izberete induktivni pristop, bi učili model, da prepozna »vinilne plošče« in »zgoščenke«, nato pa bi te oznake uporabili za neoznačene podatke. Ta pristop bo imel težave pri razvrščanju elementov, ki so v resnici »kasete«. Transduktivni pristop pa te neznane podatke obravnava učinkoviteje, saj združuje podobne elemente in nato dodeli oznako skupini. V tem primeru bi grozdi lahko predstavljali »okrogle glasbene predmete« in »kvadratne glasbene predmete«. 
> 
> 🎓 [»Neploščata« proti »ploščati« geometriji](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Izraza neploščata in ploščata geometrija izvirata iz matematičnega izrazja ter se nanašata na merjenje razdalj med točkami z uporabo »ploščatih« ([evklidskih](https://wikipedia.org/wiki/Euclidean_geometry)) ali »neploščatih« (neevklidskih) geometrijskih metod. 
>
>»Ploščata« se v tem kontekstu nanaša na evklidsko geometrijo (katere del se poučuje kot geometrija ravnine), neploščata pa se nanaša na neevklidsko geometrijo. Kaj ima geometrija opraviti s strojnim učenjem? Ker obe področji temeljita na matematiki, mora obstajati skupen način merjenja razdalj med točkami v grozdih; to lahko počnemo na »ploščat« ali »neploščat« način, odvisno od narave podatkov. [Evklidske razdalje](https://wikipedia.org/wiki/Euclidean_distance) merimo kot dolžino daljice med dvema točkama. [Neevklidske razdalje](https://wikipedia.org/wiki/Non-Euclidean_geometry) merimo vzdolž krivulje. Če se zdi, da vaši vizualizirani podatki ne ležijo na ravnini, boste morda potrebovali specializiran algoritem za njihovo obravnavo.
>
![Infografika o ploščati in neploščati geometriji](../../../../translated_images/sl/flat-nonflat.d1c8c6e2a96110c1.webp)
> Avtor infografike: [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [»Razdalje«](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Grozd opredeljuje njegova matrika razdalj, na primer razdalje med točkami. To razdaljo lahko merimo na več načinov. Evklidske grozde opredeljuje povprečje vrednosti točk in vsebujejo »centroid« oziroma središčno točko. Razdalje se torej merijo glede na ta centroid. Neevklidske razdalje se nanašajo na »klustroide«, točke, ki so najbližje drugim točkam. Klustroide je mogoče opredeliti na različne načine.
> 
> 🎓 [»Omejeno«](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Omejeno grozdenje](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) vpeljuje »delno nadzorovano« učenje v to nenadzorovano metodo. Odnosi med točkami so označeni kot »ne povezuj« ali »mora biti povezano«, s čimer se za nabor podatkov določijo nekatera obvezna pravila.
>
>Primer: Če algoritem uporabimo za zbirko neoznačenih ali delno označenih podatkov brez omejitev, so lahko ustvarjeni grozdi slabe kakovosti. V zgornjem primeru bi se v grozde lahko združili »okrogli glasbeni predmeti«, »kvadratni glasbeni predmeti«, »trikotni predmeti« in »piškoti«. Če določimo nekaj omejitev oziroma pravil, ki jih mora algoritem upoštevati (»predmet mora biti iz plastike«, »predmet mora biti zmožen ustvarjati glasbo«) lahko algoritem s tem »omejimo«, da sprejme boljše odločitve.
> 
> 🎓 »Gostota«
> 
> Podatki, ki vsebujejo »šum«, veljajo za »goste«. Ob pregledu se lahko izkaže, da so razdalje med točkami v posameznih grozdih bolj ali manj goste oziroma »strnjene«, zato je treba te podatke analizirati z ustrezno metodo grozdenja. [Ta članek](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) prikazuje razliko med uporabo grozdenja K-Means in algoritma HDBSCAN za raziskovanje šumnega nabora podatkov z neenakomerno gostoto grozdov.

## Algoritmi za grozdenje

Obstaja več kot 100 algoritmov za grozdenje; njihova uporaba je odvisna od narave podatkov. Oglejmo si nekaj glavnih:

- **Hierarhično grozdenje**. Če predmet razvrstimo glede na bližino sosednjemu predmetu, ne pa bolj oddaljenemu, se grozdi oblikujejo na podlagi razdalj med njihovimi elementi in drugimi predmeti. Aglomerativno grozdenje v Scikit-learn je hierarhično.

   ![Infografika o hierarhičnem grozdenju](../../../../translated_images/sl/hierarchical.bf59403aa43c8c47.webp)
   > Avtor infografike: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Grozdenje s centroidi**. Pri tem priljubljenem algoritmu je treba izbrati »k« oziroma število grozdov, ki jih želimo ustvariti. Nato algoritem določi središčno točko grozda in okoli nje zbere podatke. [Grozdenje K-means](https://wikipedia.org/wiki/K-means_clustering) je priljubljena različica grozdenja s centroidi. Središče se določi z najbližjo srednjo vrednostjo, od tod tudi ime. Kvadratna razdalja od grozda se minimizira.

   ![Infografika o grozdenju s centroidi](../../../../translated_images/sl/centroid.097fde836cf6c918.webp)
   > Avtor infografike: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Grozdenje na podlagi porazdelitve**. Grozdenje na podlagi porazdelitve temelji na statističnem modeliranju in ugotavlja verjetnost, da podatkovna točka pripada določenemu grozdu, nato pa jo ustrezno razvrsti. Metode Gaussovih zmesi spadajo v to vrsto grozdenja.

- **Grozdenje na podlagi gostote**. Podatkovne točke se razvrstijo v grozde glede na gostoto oziroma združevanje med seboj. Podatkovne točke, ki so daleč od skupine, veljajo za osamelce ali šum. DBSCAN, Mean-shift in OPTICS spadajo v to vrsto grozdenja.

- **Grozdenje na podlagi mreže**. Za večdimenzionalne nabore podatkov se ustvari mreža, podatki pa se razdelijo med njene celice, s čimer nastanejo grozdi.

## Vaja – grozdenje podatkov

Pri grozdenju si lahko zelo pomagamo z ustrezno vizualizacijo, zato začnimo z vizualizacijo naših glasbenih podatkov. Ta vaja nam bo pomagala izbrati metodo grozdenja, ki je najprimernejša za naravo teh podatkov.

1. Odprite [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) v tej mapi.

1. Uvozite `Seaborn` paket za kakovostno vizualizacijo podatkov.

    ```python
    !pip install seaborn
    ```

1. Dodajte podatke o skladbah iz datoteke [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Naložite podatkovni okvir z nekaj podatki o skladbah. Pripravite se na raziskovanje teh podatkov tako, da uvozite knjižnice in izpišete podatke:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Preverite prvih nekaj vrstic podatkov:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Pridobite nekaj informacij o podatkovnem okviru tako, da pokličete `info()`:

    ```python
    df.info()
    ```

   Izhod je videti takole:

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

1. Preverite še enkrat, ali so prisotne ničelne vrednosti, tako da pokličete `isnull()` in preverite, ali je vsota 0:

    ```python
    df.isnull().sum()
    ```

    Videti je dobro:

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

1. Opišite podatke:

    ```python
    df.describe()
    ```

    |       | release_date | dolžina      | priljubljenost | plesnost | akustičnost | energija   | instrumentalnost | živost | glasnost  | govornost | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | število | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | povprečje  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | standardni odklon   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | minimum   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | maksimum   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Če uporabljamo gručenje, nenadzorovano metodo, ki ne zahteva označenih podatkov, zakaj te podatke prikazujemo z oznakami? V fazi raziskovanja podatkov so uporabne, za delovanje algoritmov za gručenje pa niso nujne. Glave stolpcev lahko preprosto odstranite in se na podatke sklicujete s številko stolpca. 

Oglejte si splošne vrednosti podatkov. Upoštevajte, da je lahko priljubljenost »0«, kar označuje skladbe brez uvrstitve. Kmalu jih bomo odstranili.

1. Z grafom stolpcev poiščite najpriljubljenejše zvrsti:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![najpriljubljenejše](../../../../translated_images/sl/popular.9c48d84b3386705f.webp)

✅ Če si želite ogledati več najvišjih vrednosti, nastavitev top `[:5]` spremenite na večjo vrednost ali jo odstranite, da si ogledate vse.

Upoštevajte, da oznaka »Missing« pri najpogostejši zvrsti pomeni, da je Spotify ni razvrstil, zato jo odstranimo.

1. Manjkajoče podatke odstranite s filtriranjem

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Zdaj znova preverite zvrsti:

    ![most popular](../../../../translated_images/sl/all-genres.1d56ef06cefbfcd6.webp)

1. Tri najpogostejše zvrsti daleč prevladujejo v tem naboru podatkov. Osredotočimo se na `afro dancehall`, `afropop`, `nigerian pop`, poleg tega pa filtrirajmo nabor podatkov in odstranimo vse zapise z vrednostjo priljubljenosti 0 ((kar pomeni, da v naboru podatkov niso bili razvrščeni po priljubljenosti in jih lahko za naše namene obravnavamo kot šum)):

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

1. Na hitro preverite, ali so podatki kako posebej močno korelirani:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelacije](../../../../translated_images/sl/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Ali se v tem naboru podatkov kaže kakšna konvergenca med zaznano priljubljenostjo skladbe in njeno plesnostjo? FacetGrid prikazuje koncentrične kroge, ki se poravnajo ne glede na zvrst. Je mogoče, da se okusi v Nigeriji pri tej zvrsti združujejo okoli določene ravni plesnosti?  

✅ Preizkusite različne podatkovne točke (energija, glasnost, govornost) in druge ali različne glasbene zvrsti. Kaj lahko odkrijete? Oglejte si `df.describe()` tabelo, da vidite splošno razpršenost podatkovnih točk.

### Vaja – porazdelitev podatkov

Ali se te tri zvrsti glede na priljubljenost bistveno razlikujejo po zaznani plesnosti?

1. Raziščite porazdelitev priljubljenosti in plesnosti za naše tri najpogostejše zvrsti glede na izbrani osi x in y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Opazite lahko koncentrične kroge okoli splošne točke konvergence, ki prikazujejo porazdelitev točk.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/sl/distribution.9be11df42356ca95.webp)

1. Ustvarite raztreseni graf:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Raztreseni graf z enakima osema kaže podoben vzorec konvergence

    ![Facetgrid](../../../../translated_images/sl/facetgrid.9b2e65ce707eba1f.webp)

Na splošno lahko z raztresenimi grafi pri gručenju prikažete skupine podatkov, zato je obvladanje te vrste vizualizacije zelo koristno. V naslednji lekciji bomo te filtrirane podatke uporabili za gručenje z metodo k-means in odkrivanje skupin, ki se v zanimivih pogledih prekrivajo.

---

## 🚀 Izziv

V pripravi na naslednjo lekcijo pripravite graf različnih algoritmov za gručenje, ki bi jih lahko našli in uporabili v produkcijskem okolju. Katere vrste težav skuša gručenje rešiti?

## [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Ponovitev in samostojno učenje

Kot smo se naučili, je pred uporabo algoritmov za gručenje dobro razumeti naravo svojega nabora podatkov. Več o tej temi preberite [tukaj](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Ta koristen članek](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) vas seznani z različnimi načini delovanja algoritmov za gručenje pri različnih oblikah podatkov.

## Naloga

[Raziščite druge vizualizacije za gručenje](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->