# Úvod do shlukování

Shlukování je typem [učení bez učitele](https://wikipedia.org/wiki/Unsupervised_learning) které předpokládá, že datová sada není označená nebo že její vstupy nejsou spárovány s předem určenými výstupy. Pomocí různých algoritmů prochází neoznačená data a na základě rozpoznaných vzorců v nich vytváří skupiny. 

[![No One Like You od PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Kliknutím na obrázek výše spustíte video. Při studiu strojového učení pomocí shlukování si užijte několik skladeb nigerijského dancehallu – jde o vysoce hodnocenou píseň skupiny PSquare z roku 2014.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Úvod

[Shlukování](https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124) je velmi užitečné při průzkumu dat. Podívejme se, jestli nám může pomoct odhalit trendy a vzorce ve způsobu, jakým nigerijské publikum poslouchá hudbu.

✅ Chvilku se zamyslete nad využitím shlukování. V běžném životě ke shlukování dochází, kdykoli máte hromadu prádla a potřebujete roztřídit oblečení členů rodiny 🧦👕👖🩲. V datové vědě se shlukování používá při analýze uživatelských preferencí nebo při určování charakteristik neoznačené datové sady. Shlukování svým způsobem pomáhá vnést do chaosu řád – podobně jako do zásuvky na ponožky.

[![Úvod do strojového učení](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Kliknutím na obrázek výše spustíte video: John Guttag z MIT představuje shlukování

V profesním prostředí lze shlukování využít například k určení segmentace trhu nebo k tomu, aby se zjistilo, které věkové skupiny kupují které zboží. Dalším využitím je detekce anomálií, třeba odhalování podvodů v datové sadě transakcí kreditními kartami. Shlukování můžete použít také k identifikaci nádorů v sadě lékařských snímků. 

✅ Chvilku se zamyslete, kde jste se mohli se shlukováním setkat „v praxi“ – v bankovnictví, elektronickém obchodování nebo v podnikání.

> 🎓 Zajímavé je, že analýza shluků vznikla ve 30. letech 20. století v oborech antropologie a psychologie. Dokážete si představit, k čemu se mohla používat?

Můžete ji také využít ke seskupení výsledků vyhledávání, například podle odkazů na obchody, obrázků nebo recenzí. Shlukování se hodí, když máte rozsáhlou datovou sadu, kterou chcete zredukovat a podrobit podrobnější analýze. Tuto techniku lze tedy použít k poznání dat ještě před vytvořením dalších modelů.

✅ Jakmile data uspořádáte do shluků, přiřadíte jim ID shluku. Tato technika se může hodit pro zachování soukromí datové sady: na datový bod se můžete odkazovat pomocí ID jeho shluku namísto údajů, které by mohly odhalit jeho totožnost. Napadají vás další důvody, proč byste k identifikaci datového bodu použili ID shluku namísto jiných prvků shluku?

Prohlubte své znalosti technik shlukování v tomto [vzdělávacím modulu](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Začínáme se shlukováním

[Scikit-learn nabízí širokou škálu](https://scikit-learn.org/stable/modules/clustering.html) metod shlukování. Výběr závisí na vašem případu použití. Podle dokumentace má každá metoda různé výhody. Zde je zjednodušená tabulka metod podporovaných knihovnou Scikit-learn a jejich vhodného použití:

| Název metody                  | Použití                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | univerzální, induktivní                                             |
| Propagace afinity         | mnoho nestejně velkých shluků, induktivní                                       |
| Mean-shift                   | mnoho nestejně velkých shluků, induktivní                                       |
| Spektrální shlukování          | málo stejně velkých shluků, transduktivní                                       |
| Hierarchické shlukování Wardovou metodou | mnoho omezených shluků, transduktivní                               |
| Aglomerativní shlukování     | mnoho omezených shluků, neeuklidovské vzdálenosti, transduktivní               |
| DBSCAN                       | neplanární geometrie, nestejně velké shluky, transduktivní                       |
| OPTICS                       | neplanární geometrie, nestejně velké shluky s proměnlivou hustotou, transduktivní |
| Gaussovské směsi            | planární geometrie, induktivní                                               |
| BIRCH                        | rozsáhlá datová sada s odlehlými hodnotami, induktivní                                 |

> 🎓 Způsob vytváření shluků úzce souvisí s tím, jak seskupujeme datové body. Vysvětleme si několik pojmů:
>
> 🎓 [„Transduktivní“ vs. „induktivní“](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktivní inference vychází z pozorovaných trénovacích případů, které se mapují na konkrétní testovací případy. Induktivní inference vychází z trénovacích případů, na jejichž základě se odvozují obecná pravidla, která se teprve následně použijí na testovací případy. 
> 
> Příklad: Představte si datovou sadu, která je označená jen částečně. Některé položky jsou „vinylové desky“, jiné „CD“ a některé nejsou označené. Vaším úkolem je doplnit označení u neoznačených položek. Pokud zvolíte induktivní přístup, natrénujete model, který rozpoznává „vinylové desky“ a „CD“, a tato označení použijete na neoznačená data. Tento přístup bude mít potíže s klasifikací položek, které jsou ve skutečnosti „kazety“. Transduktivní přístup si naopak s neznámými daty poradí lépe, protože seskupuje podobné položky a poté skupině přiřadí označení. V tomto případě by shluky mohly odpovídat „kulatým hudebním předmětům“ a „hranatým hudebním předmětům“. 
> 
> 🎓 [„Neplanární“ vs. „planární“ geometrie](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Pojmy neplanární a planární geometrie pocházejí z matematické terminologie a označují měření vzdáleností mezi body pomocí „planárních“ ([euklidovských](https://wikipedia.org/wiki/Euclidean_geometry)) nebo „neplanárních“ (neeuklidovských) geometrických metod. 
>
>„Planární“ zde označuje euklidovskou geometrii (jejíž části se vyučují jako geometrie v rovině), zatímco neplanární označuje neeuklidovskou geometrii. Co má geometrie společného se strojovým učením? Oba obory vycházejí z matematiky, a proto musí existovat společný způsob měření vzdáleností mezi body ve shlucích. Podle povahy dat lze vzdálenosti měřit planárním nebo neplanárním způsobem. [Euklidovské vzdálenosti](https://wikipedia.org/wiki/Euclidean_distance) se měří jako délka úsečky mezi dvěma body. [Neeuklidovské vzdálenosti](https://wikipedia.org/wiki/Non-Euclidean_geometry) se měří podél křivky. Pokud se při vizualizaci zdá, že vaše data neleží v rovině, možná budete potřebovat specializovaný algoritmus, který si s nimi poradí.
>
![Infografika: planární a neplanární geometrie](../../../../translated_images/cs/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografiku vytvořil/a [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Vzdálenosti“](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Shluky jsou definovány svou maticí vzdáleností, například vzdálenostmi mezi body. Tuto vzdálenost lze měřit několika způsoby. Euklidovské shluky jsou definovány průměrnou hodnotou bodů a obsahují „centroid“ neboli středový bod. Vzdálenosti se tedy měří od tohoto centroidu. Neeuklidovské vzdálenosti se vztahují k „klustroidům“ – bodům, které jsou nejblíže ostatním bodům. Klustroidy lze zase definovat různými způsoby.
> 
> 🎓 [„Omezení“](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Shlukování s omezeními](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) zavádí do této metody učení bez učitele „částečně řízené“ učení. Vztahy mezi body se označí jako „nelze propojit“ nebo „musí být propojeny“, čímž se pro datovou sadu vynutí určitá pravidla.
>
>Příklad: Pokud algoritmu umožníte volně zpracovat sadu neoznačených nebo částečně označených dat, mohou mít vytvořené shluky nízkou kvalitu. Ve výše uvedeném příkladu by shluky mohly obsahovat „kulaté hudební předměty“, „hranaté hudební předměty“, „trojúhelníkové předměty“ a „sušenky“. Pokud algoritmu zadáme určitá omezení neboli pravidla, kterými se má řídit („předmět musí být vyrobený z plastu“, „předmět musí být schopen vydávat hudbu“) může to algoritmus „omezit“ a pomoci mu lépe se rozhodovat.
> 
> 🎓 „Hustota“
> 
> Data obsahující „šum“ se považují za „hustá“. Vzdálenosti mezi body v jednotlivých shlucích mohou být při bližším zkoumání různě husté neboli „nahuštěné“. Taková data je proto třeba analyzovat vhodnou metodou shlukování. [Tento článek](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) ukazuje rozdíl mezi použitím shlukování K-Means a algoritmu HDBSCAN při zkoumání zašuměné datové sady s nestejnoměrnou hustotou shluků.

## Algoritmy shlukování

Existuje více než 100 algoritmů shlukování a jejich použití závisí na povaze dostupných dat. Pojďme si představit některé z hlavních:

- **Hierarchické shlukování**. Pokud se objekt zařadí podle blízkosti k jinému objektu, a nikoli k objektu vzdálenějšímu, vytvářejí se shluky podle vzdálenosti jejich členů od ostatních objektů. Aglomerativní shlukování v knihovně Scikit-learn je hierarchické.

   ![Infografika: hierarchické shlukování](../../../../translated_images/cs/hierarchical.bf59403aa43c8c47.webp)
   > Infografiku vytvořil/a [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Shlukování podle centroidu**. Tento oblíbený algoritmus vyžaduje zvolit hodnotu „k“, tedy počet vytvářených shluků. Algoritmus pak určí středový bod shluku a seskupí kolem něj data. [Shlukování K-means](https://wikipedia.org/wiki/K-means_clustering) je oblíbenou variantou shlukování podle centroidu. Střed se určuje jako nejbližší průměr, odtud pochází jeho název. Součet čtverců vzdáleností od shluku se minimalizuje.

   ![Infografika: shlukování podle centroidu](../../../../translated_images/cs/centroid.097fde836cf6c918.webp)
   > Infografiku vytvořil/a [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Shlukování podle rozdělení**. Shlukování podle rozdělení vychází ze statistického modelování a zaměřuje se na určení pravděpodobnosti, že datový bod patří do určitého shluku, a na jeho odpovídající přiřazení. K tomuto typu patří metody Gaussovských směsí.

- **Shlukování podle hustoty**. Datové body se přiřazují do shluků podle své hustoty neboli podle toho, jak se seskupují kolem sebe. Datové body vzdálené od skupiny se považují za odlehlé hodnoty nebo šum. K tomuto typu shlukování patří DBSCAN, Mean-shift a OPTICS.

- **Shlukování založené na mřížce**. Pro vícerozměrné datové sady se vytvoří mřížka a data se rozdělí do jejích buněk, čímž vzniknou shluky.

## Cvičení – seskupte svá data

Shlukování výrazně usnadňuje vhodná vizualizace, začněme tedy vizualizací našich hudebních dat. Toto cvičení nám pomůže rozhodnout, kterou metodu shlukování nejlépe použít vzhledem k povaze těchto dat.

1. Otevřete soubor [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) v této složce.

1. Naimportujte `Seaborn` balíček pro kvalitní vizualizaci dat.

    ```python
    !pip install seaborn
    ```

1. Připojte údaje o skladbách ze souboru [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Načtěte do datového rámce údaje o skladbách. Připravte se na průzkum těchto dat: naimportujte knihovny a vypište data:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Zobrazte prvních několik řádků dat:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Získejte informace o datovém rámci, zavoláním `info()`:

    ```python
    df.info()
    ```

   Výstup vypadá takto:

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

1. Zkontrolujte, zda nejsou přítomné null hodnoty, zavoláním `isnull()` a ověřením, že jejich součet je 0:

    ```python
    df.isnull().sum()
    ```

    Vypadá to dobře:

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

1. Popište data:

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

> 🤔 Pokud pracujeme s clusteringem, tedy metodou bez učitele, která nevyžaduje označená data, proč tato data zobrazujeme s popisky? Ve fázi průzkumu dat se hodí, ale pro fungování algoritmů clusteringu nejsou nezbytná. Stejně tak můžete odstranit záhlaví sloupců a odkazovat na data podle čísla sloupce. 

Podívejte se na obecné hodnoty dat. Všimněte si, že popularita může být „0“, což označuje skladby, které nemají žádné hodnocení. Za chvíli tyto záznamy odstraníme.

1. Pomocí sloupcového grafu zjistěte, které žánry jsou nejoblíbenější:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![nejpopulárnější](../../../../translated_images/cs/popular.9c48d84b3386705f.webp)

✅ Pokud chcete zobrazit více nejvyšších hodnot, nastavte top `[:5]` na vyšší hodnotu, nebo ho odeberte a zobrazte všechny.

Pokud je jako nejčastější žánr uvedeno „Missing“, znamená to, že ho Spotify nezařadilo do žádné kategorie, takže ho odstraníme.

1. Odstraňte chybějící data jejich odfiltrováním

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Nyní znovu zkontrolujte žánry:

    ![most popular](../../../../translated_images/cs/all-genres.1d56ef06cefbfcd6.webp)

1. Zdaleka největší část tohoto datasetu tvoří tři nejčastější žánry. Zaměřme se na `afro dancehall`, `afropop`, a `nigerian pop`, a navíc odfiltrujme z datasetu vše, co má hodnotu popularity 0 (což znamená, že záznamu nebyla v datasetu přiřazena hodnota popularity, a pro naše účely ho lze považovat za šum):

    ```python
    df = df[(df['artist_top_genre'] == 'afro dancehall') | (df['artist_top_genre'] == 'afropop') | (df['artist_top_genre'] == 'nigerian pop')]
    df = df[(df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Proveďte rychlý test a zjistěte, zda data spolu nějak výrazně korelují:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelace](../../../../translated_images/cs/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Vykazují se v tomto datasetu nějaké shluky podle vnímané popularity a tanečnosti skladby? Graf FacetGrid ukazuje soustředné kružnice, které se zarovnávají bez ohledu na žánr. Je možné, že se vkus posluchačů v Nigérii u tohoto žánru sbíhá na určité úrovni tanečnosti?  

✅ Vyzkoušejte různé datové body (energy, loudness, speechiness) a další či jiné hudební žánry. Co můžete zjistit? Podívejte se do `df.describe()` tabulky, kde uvidíte celkové rozložení datových bodů.

### Cvičení – rozložení dat

Liší se tyto tři žánry výrazně v tom, jak je vnímána jejich tanečnost v závislosti na popularitě?

1. Prozkoumejte rozložení popularity a tanečnosti u našich tří nejčastějších žánrů podél zvolené osy x a y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Můžete si všimnout soustředných kružnic kolem obecného bodu sbíhání, které znázorňují rozložení bodů.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/cs/distribution.9be11df42356ca95.webp)

1. Vytvořte bodový graf:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Bodový graf se stejnými osami ukazuje podobný vzorec sbíhání

    ![Facetgrid](../../../../translated_images/cs/facetgrid.9b2e65ce707eba1f.webp)

Obecně lze při clusteringu pomocí bodových grafů znázornit shluky dat, takže osvojení tohoto typu vizualizace je velmi užitečné. V příští lekci použijeme tato filtrovaná data a pomocí algoritmu k-means v nich objevíme skupiny, které se zajímavým způsobem překrývají.

---

## 🚀 Výzva

V rámci přípravy na příští lekci vytvořte přehled různých algoritmů clusteringu, se kterými se můžete setkat a které můžete použít v produkčním prostředí. Jaké problémy se clustering snaží řešit?

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Opakování a samostudium

Jak jsme se dozvěděli, před použitím algoritmů clusteringu je dobré porozumět povaze datasetu. Více se o tomto tématu dočtete [zde](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Tento užitečný článek](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) vás provede různými způsoby, jak se jednotlivé algoritmy clusteringu chovají v závislosti na tvaru dat.

## Zadání

[Prozkoumejte další vizualizace pro clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->