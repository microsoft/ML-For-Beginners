# Úvod do shlukování

Shlukování je typem [učení bez učitele](https://wikipedia.org/wiki/Unsupervised_learning) které předpokládá, že datová sada není označená nebo že její vstupy nejsou spárovány s předem definovanými výstupy. K třídění neoznačených dat používá různé algoritmy a seskupuje je podle vzorců, které v datech rozpozná. 

[![No One Like You od PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Kliknutím na obrázek výše spustíte video. Při studiu strojového učení se shlukováním si užijte několik nigerijských dancehallových skladeb – jde o vysoce hodnocenou píseň skupiny PSquare z roku 2014.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Úvod

[Shlukování](https://doi.org/10.1007/978-0-387-30164-8_124) je velmi užitečné při zkoumání dat. Podívejme se, zda nám může pomoci odhalit trendy a vzorce ve způsobu, jakým nigerijské publikum poslouchá hudbu.

✅ Chvilku se zamyslete nad tím, k čemu lze shlukování použít. V běžném životě ke shlukování dochází pokaždé, když máte hromadu prádla a potřebujete roztřídit oblečení členů rodiny 🧦👕👖🩲. V datové vědě se shlukování používá při analýze uživatelských preferencí nebo při určování charakteristik neoznačené datové sady. Shlukování svým způsobem pomáhá vnést řád do chaosu, podobně jako do zásuvky s ponožkami.

[![Úvod do strojového učení](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Kliknutím na obrázek výše spustíte video: John Guttag z MIT představuje shlukování

V profesionálním prostředí lze shlukování použít například k určení segmentů trhu nebo k určení toho, které věkové skupiny kupují jaké produkty. Dalším využitím je detekce anomálií, například odhalování podvodů v datové sadě transakcí kreditními kartami. Shlukování můžete použít také k určení nádorů v souboru lékařských snímků. 

✅ Chvilku se zamyslete nad tím, kde jste se mohli se shlukováním setkat „v praxi“, například v bankovnictví, elektronickém obchodování nebo podnikání.

> 🎓 Zajímavé je, že analýza shluků vznikla ve 30. letech 20. století v oborech antropologie a psychologie. Dokážete si představit, k čemu se mohla používat?

Shlukování můžete využít také ke seskupování výsledků vyhledávání, například nákupních odkazů, obrázků nebo recenzí. Je užitečné, když máte rozsáhlou datovou sadu, kterou chcete zmenšit a následně podrobit podrobnější analýze. Tuto techniku lze tedy použít k poznávání dat před vytvořením dalších modelů.

✅ Jakmile jsou vaše data uspořádána do shluků, přiřadíte jim ID shluku. Tato technika se může hodit při ochraně soukromí datové sady: na datový bod můžete odkazovat pomocí jeho ID shluku namísto odhalujících identifikačních údajů. Napadají vás další důvody, proč při identifikaci odkazovat na ID shluku místo na jiné prvky shluku?

Prohlubte své znalosti technik shlukování v tomto [výukovém modulu](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Začínáme se shlukováním

[Knihovna Scikit-learn nabízí širokou škálu](https://scikit-learn.org/stable/modules/clustering.html) metod shlukování. Výběr závisí na vašem konkrétním použití. Podle dokumentace má každá metoda různé výhody. Zde je zjednodušená tabulka metod podporovaných knihovnou Scikit-learn a jejich vhodných způsobů použití:

| Název metody                  | Použití                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | obecné použití, induktivní                                             |
| Propagace afinity         | mnoho nestejnoměrných shluků, induktivní                                       |
| Mean-shift                   | mnoho nestejnoměrných shluků, induktivní                                       |
| Spektrální shlukování          | několik stejnoměrných shluků, transduktivní                                       |
| Wardovo hierarchické shlukování | mnoho omezených shluků, transduktivní                               |
| Aglomerativní shlukování     | mnoho omezených shluků, neeukleidovské vzdálenosti, transduktivní               |
| DBSCAN                       | nestejnoměrné shluky v neploché geometrii, transduktivní                       |
| OPTICS                       | nestejnoměrné shluky s proměnlivou hustotou v neploché geometrii, transduktivní |
| Gaussovské směsi            | plochá geometrie, induktivní                                               |
| BIRCH                        | rozsáhlá datová sada s odlehlými hodnotami, induktivní                                 |

> 🎓 Způsob vytváření shluků úzce souvisí s tím, jak seskupujeme datové body. Vysvětleme si několik pojmů:
>
> 🎓 [„Transduktivní“ vs. „induktivní“](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Transduktivní inference vychází z pozorovaných trénovacích případů, které se mapují na konkrétní testovací případy. Induktivní inference vychází z trénovacích případů, z nichž jsou odvozena obecná pravidla, která se teprve potom použijí na testovací případy. 
> 
> Příklad: Představte si, že máte jen částečně označenou datovou sadu. Některé položky jsou „gramofonové desky“, jiné „CD“ a některé nejsou označené. Vaším úkolem je doplnit označení u neoznačených položek. Pokud zvolíte induktivní přístup, natrénujete model, který rozpoznává „gramofonové desky“ a „CD“, a tato označení použijete na neoznačená data. Tento přístup bude mít potíže se zařazením položek, které jsou ve skutečnosti „kazety“. Transduktivní přístup si naproti tomu s těmito neznámými daty poradí lépe, protože seskupí podobné položky a potom přiřadí označení celému shluku. V tomto případě by shluky mohly představovat „kulaté hudební předměty“ a „hranaté hudební předměty“. 
> 
> 🎓 [„Neplochá“ vs. „plochá“ geometrie](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Termíny „neplochá“ a „plochá“ geometrie vycházejí z matematické terminologie a označují měření vzdáleností mezi body buď pomocí ([eukleidovských](https://wikipedia.org/wiki/Euclidean_geometry)) nebo „neplochých“ (neeukleidovských) geometrických metod. 
>
>„Plochá“ zde označuje eukleidovskou geometrii (jejíž část se vyučuje jako geometrie „v rovině“), zatímco neplochá označuje neeukleidovskou geometrii. Jak souvisí geometrie se strojovým učením? Oba obory vycházejí z matematiky, a proto musí existovat společný způsob měření vzdáleností mezi body ve shlucích. V závislosti na povaze dat lze vzdálenosti měřit „plochým“ nebo „neplochým“ způsobem. [Eukleidovské vzdálenosti](https://wikipedia.org/wiki/Euclidean_distance) se měří jako délka úsečky mezi dvěma body. [Neeukleidovské vzdálenosti](https://wikipedia.org/wiki/Non-Euclidean_geometry) se měří podél křivky. Pokud se zdá, že vaše vizualizovaná data neleží v rovině, možná budete potřebovat specializovaný algoritmus, který si s nimi poradí.
>
![Infografika o ploché a neploché geometrii](../../../../translated_images/cs/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografiku vytvořil/a [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Vzdálenosti“](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Shluky jsou definovány svou maticí vzdáleností, například vzdálenostmi mezi body. Ty lze měřit několika způsoby. Eukleidovské shluky jsou definovány průměrem hodnot bodů a obsahují „centroid“ neboli středový bod. Vzdálenosti se tedy měří od tohoto centroidu. Neeukleidovské shluky se vztahují k „klustroidům“, tedy bodům nejbližším ostatním bodům. Klustroidy lze definovat různými způsoby.
> 
> 🎓 [„Omezené“](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Omezené shlukování](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) zavádí do této metody učení bez učitele „částečně řízené“ učení. Vztahy mezi body se označují jako „nespojovat“ nebo „spojit“, takže se pro datovou sadu vynucují určitá pravidla.
>
>Příklad: Pokud algoritmus necháme volně pracovat se souborem neoznačených nebo částečně označených dat, může vytvořit nekvalitní shluky. Ve výše uvedeném příkladu by shluky mohly zahrnovat „kulaté hudební předměty“, „hranaté hudební předměty“, „trojúhelníkové předměty“ a „sušenky“. Pokud algoritmu zadáme určitá omezení neboli pravidla, kterými se má řídit („předmět musí být vyroben z plastu“, „předmět musí být schopen vydávat hudbu“) může to algoritmus „omezit“ a pomoci mu zvolit vhodnější řešení.
> 
> 🎓 „Hustota“
> 
> Data obsahující „šum“ se považují za „hustá“. Při zkoumání se může ukázat, že vzdálenosti mezi body v jednotlivých shlucích jsou různě husté neboli „natěsnané“. Taková data je proto potřeba analyzovat vhodnou metodou shlukování. [Tento článek](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) ukazuje rozdíl mezi použitím algoritmů shlukování K-Means a HDBSCAN při zkoumání zašuměné datové sady s nestejnoměrnou hustotou shluků.

## Algoritmy shlukování

Existuje více než 100 algoritmů shlukování a jejich použití závisí na povaze daných dat. Pojďme si představit některé z hlavních:

- **Hierarchické shlukování**. Pokud se objekt zařadí podle blízkosti k jinému objektu, nikoli podle blízkosti k objektu vzdálenějšímu, vznikají shluky na základě vzdáleností jejich členů od ostatních objektů a k nim. Aglomerativní shlukování v knihovně Scikit-learn je hierarchické.

   ![Infografika o hierarchickém shlukování](../../../../translated_images/cs/hierarchical.bf59403aa43c8c47.webp)
   > Infografiku vytvořil/a [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Shlukování podle centroidů**. Tento oblíbený algoritmus vyžaduje zvolit hodnotu „k“, tedy počet shluků, které se mají vytvořit. Poté určí středový bod shluku a seskupí kolem něj data. [Shlukování K-means](https://wikipedia.org/wiki/K-means_clustering) je oblíbenou variantou shlukování podle centroidů. Střed se určuje pomocí nejbližšího průměru, odtud název. Součet čtverců vzdáleností od shluku se minimalizuje.

   ![Infografika o shlukování podle centroidů](../../../../translated_images/cs/centroid.097fde836cf6c918.webp)
   > Infografiku vytvořil/a [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Shlukování podle rozdělení**. Shlukování podle rozdělení vychází ze statistického modelování a zaměřuje se na určení pravděpodobnosti, že datový bod patří do určitého shluku, a podle toho jej zařazuje. Mezi tuto kategorii patří metody Gaussovských směsí.

- **Shlukování podle hustoty**. Datové body se přiřazují ke shlukům podle své hustoty neboli podle toho, nakolik se seskupují kolem sebe. Body vzdálené od skupiny se považují za odlehlé hodnoty nebo šum. K tomuto typu shlukování patří DBSCAN, Mean-shift a OPTICS.

- **Shlukování založené na mřížce**. Pro vícerozměrné datové sady se vytvoří mřížka a data se rozdělí mezi její buňky, čímž vzniknou shluky.

## Cvičení – shlukujte svá data

Shlukování jako technice výrazně pomáhá správná vizualizace, takže začněme vizualizací našich hudebních dat. Toto cvičení nám pomůže rozhodnout, které metody shlukování se nejlépe hodí pro povahu těchto dat.

1. Otevřete soubor [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) v této složce.

1. Importujte `Seaborn` balíček pro kvalitní vizualizaci dat.

    ```python
    !pip install seaborn
    ```

1. Přidejte data o skladbách ze souboru [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Načtěte do datového rámce údaje o skladbách. Připravte se na prozkoumání těchto dat importováním knihoven a vypsáním dat:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Zobrazte několik prvních řádků dat:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Získejte informace o datovém rámci voláním `info()`:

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

1. Znovu zkontrolujte, zda nejsou přítomné nulové hodnoty, voláním `isnull()` a ověřením, že součet je 0:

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

    |       | release_date | délka      | popularita | danceability | akustičnost | energie   | instrumentalness | živost | hlasitos  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | počet | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | průměr  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | směrodatná odchylka   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | minimum   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | maximum   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Pokud pracujeme s clusteringem, tedy metodou bez učitele, která nevyžaduje označená data, proč tato data zobrazujeme s popisky? Při průzkumu dat se hodí, nejsou však nutné k tomu, aby clusteringové algoritmy fungovaly. Stejně dobře můžete odstranit záhlaví sloupců a odkazovat na data podle čísla sloupce. 

Podívejte se na obecné hodnoty dat. Všimněte si, že popularita může být „0“, což označuje skladby, které nemají žádné hodnocení. Za chvíli je odstraníme.

1. Pomocí sloupcového grafu zjistěte, které žánry jsou nejoblíbenější:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![nejoblíbenější](../../../../translated_images/cs/popular.9c48d84b3386705f.webp)

✅ Pokud chcete zobrazit více nejvyšších hodnot, změňte hodnotu parametru top `[:5]` na vyšší hodnotu, nebo ho odeberte a zobrazte všechny hodnoty.

Všimněte si, že když je nejvyšší žánr označen jako „Missing“, znamená to, že ho Spotify nezařadilo. Zbavme se ho tedy.

1. Zbavte se chybějících dat tím, že je odfiltrujete

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Nyní žánry zkontrolujte znovu:

    ![most popular](../../../../translated_images/cs/all-genres.1d56ef06cefbfcd6.webp)

1. V této datové sadě jednoznačně převládají tři nejčastější žánry. Zaměřme se na `afro dancehall`, `afropop`, a `nigerian pop`, a navíc odfiltrujme datovou sadu tak, aby neobsahovala žádné záznamy s hodnotou popularity 0 (což znamená, že jim v datové sadě nebyla přiřazena hodnota popularity a pro naše účely je lze považovat za šum):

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

1. Proveďte rychlý test a zjistěte, zda data spolu nějak výrazně korelují:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korelace](../../../../translated_images/cs/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Dochází v této datové sadě ke sbližování vnímání popularity a tanečnosti skladeb? FacetGrid ukazuje soustředné kružnice, které se zarovnávají bez ohledu na žánr. Je možné, že se u tohoto žánru nigerijský hudební vkus sbližuje na určité úrovni tanečnosti?  

✅ Vyzkoušejte různé datové body (energy, loudness, speechiness) a další nebo jiné hudební žánry. Co můžete zjistit? Podívejte se do `df.describe()` tabulky, kde uvidíte obecné rozložení datových bodů.

### Cvičení – rozložení dat

Liší se tyto tři žánry výrazně v tom, jak je vnímána jejich tanečnost v závislosti na popularitě?

1. Prozkoumejte rozložení popularity a tanečnosti u našich tří nejčastějších žánrů podél zadaných os x a y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Můžete si všimnout soustředných kružnic kolem obecného bodu sbližování, které znázorňují rozložení bodů.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/cs/distribution.9be11df42356ca95.webp)

1. Vytvořte bodový graf:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Bodový graf se stejnými osami ukazuje podobné sbližování

    ![Facetgrid](../../../../translated_images/cs/facetgrid.9b2e65ce707eba1f.webp)

Obecně platí, že bodové grafy můžete při clusteringu použít k zobrazení shluků dat, takže zvládnutí tohoto typu vizualizace je velmi užitečné. V příští lekci použijeme tato odfiltrovaná data a pomocí algoritmu k-means clusteringu v nich najdeme skupiny, které se zajímavým způsobem překrývají.

---

## 🚀Výzva

V rámci přípravy na příští lekci vytvořte přehled různých clusteringových algoritmů, které byste mohli objevit a použít v produkčním prostředí. Jaké problémy se clustering snaží řešit?

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Opakování a samostudium

Jak jsme se dozvěděli, před použitím clusteringových algoritmů je dobré porozumět povaze datové sady. Další informace o tomto tématu najdete [zde](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Tento užitečný článek](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) vám ukáže, jak se různé clusteringové algoritmy chovají při různých tvarech dat.

## Úkol

[Prozkoumejte další vizualizace pro clustering](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->