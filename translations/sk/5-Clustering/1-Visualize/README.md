# Úvod do zhlukovania

Zhlukovanie je typ [učenia bez učiteľa](https://wikipedia.org/wiki/Unsupervised_learning) ktorý predpokladá, že množina údajov nemá označenia alebo že jej vstupy nie sú spárované s vopred určenými výstupmi. Na triedenie neoznačených údajov a ich zoskupovanie podľa vzorcov, ktoré v nich rozpozná, využíva rôzne algoritmy. 

[![No One Like You od PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Kliknutím na obrázok vyššie si pozriete video. Počas štúdia strojového učenia so zhlukovaním si vypočujte niekoľko skladieb v nigérijskom štýle dancehall – táto vysoko hodnotená skladba od PSquare pochádza z roku 2014.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Úvod

[Zhlukovanie](https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124) je veľmi užitočné pri skúmaní údajov. Pozrime sa, či nám môže pomôcť odhaliť trendy a vzorce v tom, ako nigérijské publikum počúva hudbu.

✅ Chvíľu sa zamyslite nad využitím zhlukovania. V bežnom živote dochádza k zhlukovaniu vždy, keď máte kopu bielizne a potrebujete roztriediť oblečenie členov rodiny 🧦👕👖🩲. V dátovej vede sa zhlukovanie používa napríklad pri analýze preferencií používateľa alebo pri určovaní vlastností neoznačenej množiny údajov. Zhlukovanie pomáha vniesť poriadok do chaosu, podobne ako v zásuvke s ponožkami.

[![Úvod do strojového učenia](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Kliknutím na obrázok vyššie si pozriete video: John Guttag z MIT predstavuje zhlukovanie

V profesionálnom prostredí možno zhlukovanie použiť napríklad na segmentáciu trhu či určenie toho, ktoré vekové skupiny kupujú ktoré výrobky. Ďalším využitím je zisťovanie anomálií, napríklad odhaľovanie podvodov v množine údajov o transakciách kreditnými kartami. Zhlukovanie môžete použiť aj na určovanie nádorov v súbore lekárskych snímok. 

✅ Zamyslite sa, kde ste sa mohli stretnúť so zhlukovaním „v praxi“, napríklad v bankovníctve, elektronickom obchode alebo podnikaní.

> 🎓 Zaujímavosť: analýza zhlukov vznikla v 30. rokoch 20. storočia v odboroch antropológia a psychológia. Viete si predstaviť, ako sa mohla používať?

Môžete ho použiť aj na zoskupovanie výsledkov vyhľadávania, napríklad podľa odkazov na obchody, obrázkov alebo recenzií. Zhlukovanie je užitočné, keď máte veľkú množinu údajov, ktorú chcete zmenšiť a následne podrobiť podrobnejšej analýze. Túto techniku teda možno použiť na spoznávanie údajov ešte pred vytvorením ďalších modelov.

✅ Keď sú údaje usporiadané do zhlukov, priradíte im ID zhluku. Táto technika sa môže hodiť na ochranu súkromia množiny údajov: namiesto odhaľujúcich identifikačných údajov môžete na označenie dátového bodu použiť ID jeho zhluku. Napadajú vám ďalšie dôvody, prečo by ste na identifikáciu použili ID zhluku namiesto iných prvkov zhluku?

Prehĺbte si svoje znalosti techník zhlukovania v tomto [výučbovom module](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Začíname so zhlukovaním

[Scikit-learn ponúka širokú škálu](https://scikit-learn.org/stable/modules/clustering.html) metód zhlukovania. Výber závisí od prípadu použitia. Podľa dokumentácie má každá metóda rôzne výhody. Tu je zjednodušená tabuľka metód podporovaných knižnicou Scikit-learn a príslušných prípadov použitia:

| Názov metódy                  | Prípad použitia                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | univerzálne použitie, induktívne                                             |
| Šírenie afinity         | mnoho nerovnomerných zhlukov, induktívne                                       |
| Mean-shift                   | mnoho nerovnomerných zhlukov, induktívne                                       |
| Spektrálne zhlukovanie          | niekoľko rovnomerných zhlukov, transduktívne                                       |
| Hierarchické zhlukovanie Ward | mnoho obmedzených zhlukov, transduktívne                               |
| Aglomeratívne zhlukovanie     | mnoho obmedzených zhlukov, neeuklidovské vzdialenosti, transduktívne               |
| DBSCAN                       | nerovinná geometria, nerovnomerné zhluky, transduktívne                       |
| OPTICS                       | nerovinná geometria, nerovnomerné zhluky s rôznou hustotou, transduktívne |
| Gaussovské zmesi            | rovinná geometria, induktívne                                               |
| BIRCH                        | veľká množina údajov s odľahlými hodnotami, induktívne                                 |

> 🎓 Spôsob tvorby zhlukov úzko súvisí s tým, ako zhromažďujeme dátové body do skupín. Vysvetlime si niekoľko pojmov:
>
> 🎓 [„Transduktívne“ a „induktívne“](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktívne usudzovanie vychádza z pozorovaných tréningových prípadov, ktoré sa mapujú na konkrétne testovacie prípady. Induktívne usudzovanie vychádza z tréningových prípadov, z ktorých sa odvodia všeobecné pravidlá, a tie sa až potom použijú na testovacie prípady. 
> 
> Príklad: Predstavte si, že máte množinu údajov, ktorá je označená iba čiastočne. Niektoré položky sú „platne“, niektoré „CD“ a niektoré sú prázdne. Vašou úlohou je doplniť označenia prázdnych položiek. Ak zvolíte induktívny prístup, natrénujete model na rozpoznávanie „platní“ a „CD“ a tieto označenia použijete na neoznačené údaje. Tento prístup bude mať problém klasifikovať položky, ktoré sú v skutočnosti „kazety“. Transduktívny prístup si naopak s neznámymi údajmi poradí účinnejšie, pretože zoskupuje podobné položky a potom priradí označenie celej skupine. V tomto prípade môžu zhluky predstavovať „okrúhle hudobné predmety“ a „hranaté hudobné predmety“. 
> 
> 🎓 [„Nerovinná“ a „rovinná“ geometria](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Pojmy nerovinná a rovinná geometria pochádzajú z matematickej terminológie a označujú spôsob merania vzdialeností medzi bodmi pomocou ([euklidovských](https://wikipedia.org/wiki/Euclidean_geometry)) alebo „nerovinných“ (neeuklidovských) geometrických metód. 
>
>„Rovinná“ tu označuje euklidovskú geometriu, (ktorej časti sa vyučujú ako geometria „v rovine“), a nerovinná označuje neeuklidovskú geometriu. Čo má geometria spoločné so strojovým učením? Obe oblasti vychádzajú z matematiky, a preto musia mať spoločný spôsob merania vzdialeností medzi bodmi v zhlukoch. Možno to robiť „rovinným“ alebo „nerovinným“ spôsobom podľa povahy údajov. [Euklidovské vzdialenosti](https://wikipedia.org/wiki/Euclidean_distance) sa merajú ako dĺžka úsečky medzi dvoma bodmi. [Neeuklidovské vzdialenosti](https://wikipedia.org/wiki/Non-Euclidean_geometry) sa merajú pozdĺž krivky. Ak sa pri vizualizácii zdá, že vaše údaje neležia v rovine, možno budete potrebovať špecializovaný algoritmus, ktorý si s nimi poradí.
>
![Infografika o rovinnej a nerovinnej geometrii](../../../../translated_images/sk/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografiku vytvorila [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Vzdialenosti“](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Zhluky sa definujú pomocou matice vzdialeností, teda vzdialeností medzi bodmi. Vzdialenosti možno merať niekoľkými spôsobmi. Euklidovské zhluky sa definujú pomocou priemeru hodnôt bodov a obsahujú „centroid“, čiže stredový bod. Vzdialenosti sa teda merajú vzhľadom na tento centroid. Pri neeuklidovských vzdialenostiach sa používajú „klustroidy“ – body, ktoré sú najbližšie k ostatným bodom. Klustroidy možno definovať rôznymi spôsobmi.
> 
> 🎓 [„Obmedzené“](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Obmedzené zhlukovanie](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) vnáša do tejto metódy učenia bez učiteľa „polořízené“ učenie. Vzťahy medzi bodmi sa označia ako „nesmú byť prepojené“ alebo „musia byť prepojené“, čím sa pre množinu údajov vynútia určité pravidlá.
>
>Príklad: Ak algoritmus necháme voľne pracovať s dávkou neoznačených alebo čiastočne označených údajov, výsledné zhluky môžu byť nekvalitné. V uvedenom príklade by mohli zhluky obsahovať „okrúhle hudobné predmety“, „hranaté hudobné predmety“, „trojuholníkové predmety“ a „sušienky“. Ak algoritmu zadáme určité obmedzenia alebo pravidlá, ktoré má dodržiavať, („predmet musí byť z plastu“, „predmet musí vedieť vydávať hudbu“) môže mu to pomôcť vyberať vhodnejšie možnosti.
> 
> 🎓 „Hustota“
> 
> Údaje obsahujúce „šum“ sa považujú za „husté“. Pri skúmaní sa môže ukázať, že hustota bodov v jednotlivých zhlukoch je rôzna, teda že sú viac či menej „nahustené“. Preto treba tieto údaje analyzovať vhodnou metódou zhlukovania. [Tento článok](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) ukazuje rozdiel medzi použitím algoritmov zhlukovania K-Means a HDBSCAN na skúmanie zašumenej množiny údajov s nerovnomernou hustotou zhlukov.

## Algoritmy zhlukovania

Existuje viac než 100 algoritmov zhlukovania a ich použitie závisí od povahy dostupných údajov. Pozrime sa na niektoré hlavné skupiny:

- **Hierarchické zhlukovanie**. Ak sa objekt klasifikuje podľa blízkosti k susednému objektu, a nie k vzdialenejšiemu, zhluky sa vytvárajú na základe vzdialeností medzi ich členmi a ostatnými objektmi. Aglomeratívne zhlukovanie v Scikit-learn je hierarchické.

   ![Infografika o hierarchickom zhlukovaní](../../../../translated_images/sk/hierarchical.bf59403aa43c8c47.webp)
   > Infografiku vytvorila [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Zhlukovanie podľa centroidov**. Tento populárny algoritmus vyžaduje zvoliť hodnotu „k“, teda počet zhlukov, ktoré sa majú vytvoriť. Potom určí stredový bod zhluku a zhromaždí okolo neho údaje. [Zhlukovanie K-means](https://wikipedia.org/wiki/K-means_clustering) je populárny typ zhlukovania podľa centroidov. Stred sa určuje ako najbližší priemer, odtiaľ pochádza názov. Súčet štvorcov vzdialeností od zhluku sa minimalizuje.

   ![Infografika o zhlukovaní podľa centroidov](../../../../translated_images/sk/centroid.097fde836cf6c918.webp)
   > Infografiku vytvorila [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Zhlukovanie na základe rozdelenia**. Zhlukovanie na základe rozdelenia vychádza zo štatistického modelovania a zameriava sa na určenie pravdepodobnosti, že dátový bod patrí do určitého zhluku, a jeho následné priradenie. K tomuto typu patria metódy Gaussovských zmesí.

- **Zhlukovanie na základe hustoty**. Dátové body sa priraďujú do zhlukov podľa svojej hustoty, čiže podľa toho, ako sú zoskupené okolo seba. Body vzdialené od skupiny sa považujú za odľahlé hodnoty alebo šum. K tomuto typu zhlukovania patria DBSCAN, Mean-shift a OPTICS.

- **Zhlukovanie na základe mriežky**. Pri viacrozmerných množinách údajov sa vytvorí mriežka a údaje sa rozdelia medzi jej bunky, čím vzniknú zhluky.

## Cvičenie – zhlukujte svoje údaje

Zhlukovaniu veľmi pomáha správna vizualizácia, preto začnime vizualizáciou našich hudobných údajov. Toto cvičenie nám pomôže rozhodnúť, ktoré metódy zhlukovania sa najlepšie hodia na tieto údaje.

1. Otvorte [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) súbor v tomto priečinku.

1. Importujte `Seaborn` balík na kvalitnú vizualizáciu údajov.

    ```python
    !pip install seaborn
    ```

1. Pripojte údaje o skladbách zo súboru [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Načítajte údaje o skladbách do dátového rámca. Pripravte sa na ich skúmanie importovaním knižníc a zobrazením údajov:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Skontrolujte prvých niekoľko riadkov údajov:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Získajte informácie o dátovom rámci pomocou volania `info()`:

    ```python
    df.info()
    ```

   Výstup vyzerá takto:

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

1. Opätovne skontrolujte, či nechýbajú hodnoty, pomocou volania `isnull()` a overte, že ich súčet je 0:

    ```python
    df.isnull().sum()
    ```

    Vyzerá to dobre:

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

1. Opíšte údaje:

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | počet | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | priemer  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | št. odchýlka   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | minimum   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | maximum   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Ak pracujeme s klastrovaním, teda metódou bez učiteľa, ktorá nevyžaduje označené údaje, prečo zobrazujeme tieto údaje s označeniami? Vo fáze skúmania údajov sa hodia, ale na fungovanie klastrovacích algoritmov nie sú potrebné. Rovnako dobre by ste mohli odstrániť hlavičky stĺpcov a odkazovať na údaje podľa čísla stĺpca. 

Pozrite sa na všeobecné hodnoty údajov. Všimnite si, že popularita môže byť „0“, čo označuje skladby, ktoré nemajú žiadne hodnotenie. O chvíľu ich odstránime.

1. Pomocou stĺpcového grafu zistite, ktoré žánre sú najpopulárnejšie:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![najpopulárnejšie](../../../../translated_images/sk/popular.9c48d84b3386705f.webp)

✅ Ak chcete zobraziť viac najvyšších hodnôt, zmeňte hodnotu parametra top `[:5]` na vyššiu hodnotu alebo ho odstráňte, aby sa zobrazili všetky.

Všimnite si, že keď je najvyšší žáner označený ako „Missing“, znamená to, že ho Spotify nezaradilo, takže ho odstráňme.

1. Odstráňte chýbajúce údaje ich odfiltrovaním

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Teraz znova skontrolujte žánre:

    ![most popular](../../../../translated_images/sk/all-genres.1d56ef06cefbfcd6.webp)

1. Tieto tri najvýznamnejšie žánre výrazne dominujú tomuto súboru údajov. Zamerajme sa na `afro dancehall`, `afropop`, a `nigerian pop`, navyše odfiltrujme zo súboru údajov všetky položky s hodnotou popularity 0 (čo znamená, že im v súbore údajov nebola priradená hodnota popularity a na naše účely ich možno považovať za šum):

    ```python
    df = df[(df['artist_top_genre'] == 'afro dancehall') | (df['artist_top_genre'] == 'afropop') | (df['artist_top_genre'] == 'nigerian pop')]
    df = df[(df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Vykonajte rýchly test a zistite, či údaje nejakým výrazným spôsobom korelujú:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelácie](../../../../translated_images/sk/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Konvergujú v tomto súbore údajov vnímaná popularita a tanečnosť skladby? Graf FacetGrid ukazuje sústredné kruhy, ktoré sa zarovnávajú bez ohľadu na žáner. Je možné, že pri tomto žánri sa vkus poslucháčov v Nigérii zbieha pri určitej úrovni tanečnosti?  

✅ Vyskúšajte rôzne dátové body (energy, loudness, speechiness) a ďalšie alebo iné hudobné žánre. Čo môžete zistiť? Pozrite sa do `df.describe()` tabuľky a zistite celkové rozloženie dátových bodov.

### Cvičenie – rozloženie údajov

Líšia sa tieto tri žánre výrazne v tom, ako vnímame ich tanečnosť v závislosti od popularity?

1. Preskúmajte rozloženie popularity a tanečnosti v údajoch o našich troch najvýznamnejších žánroch pozdĺž určenej osi x a y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Môžete si všimnúť sústredné kruhy okolo všeobecného konvergenčného bodu, ktoré znázorňujú rozloženie bodov.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/sk/distribution.9be11df42356ca95.webp)

1. Vytvorte bodový graf:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Bodový graf s rovnakými osami ukazuje podobný vzorec konvergencie

    ![Facetgrid](../../../../translated_images/sk/facetgrid.9b2e65ce707eba1f.webp)

Pri klastrovaní môžete na znázornenie skupín údajov použiť bodové grafy, takže osvojenie si tohto typu vizualizácie je veľmi užitočné. V nasledujúcej lekcii použijeme tieto odfiltrované údaje a klastrovanie k-means na odhalenie skupín, ktoré sa zaujímavo prekrývajú.

---

## 🚀 Výzva

V rámci prípravy na nasledujúcu lekciu vytvorte prehľad rôznych klastrovacích algoritmov, ktoré by ste mohli objaviť a použiť v produkčnom prostredí. Aké problémy sa klastrovanie snaží riešiť?

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Opakovanie a samostatné štúdium

Ako sme sa naučili, pred použitím klastrovacích algoritmov je dobré porozumieť povahe svojho súboru údajov. Viac informácií o tejto téme nájdete [tu](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Tento užitočný článok](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) vás prevedie rôznymi spôsobmi, akými sa správajú rôzne klastrovacie algoritmy v závislosti od tvaru údajov.

## Zadanie

[Preskúmajte ďalšie vizualizácie klastrovania](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->