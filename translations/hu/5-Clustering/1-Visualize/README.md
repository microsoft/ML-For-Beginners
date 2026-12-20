# Bevezetés a klaszterezésbe

A klaszterezés a [felügyelet nélküli tanulás](https://wikipedia.org/wiki/Unsupervised_learning) egyik típusa, amely azt feltételezi, hogy egy adathalmaz címkézetlen, vagy hogy a bemenetei nincsenek előre meghatározott kimenetekhez rendelve. Különféle algoritmusokkal dolgozza fel a címkézetlen adatokat, és az adatokban felismert mintázatok alapján csoportosításokat hoz létre. 

[![A PSquare előadásában: No One Like You](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Kattints a fenti képre a videó megtekintéséhez. Miközben gépi tanulást tanulsz klaszterezéssel, hallgass néhány nigériai dancehall-számot – ez a PSquare 2014-es, nagyra értékelt dala.

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Bevezetés

[A klaszterezés](https://doi.org/10.1007/978-0-387-30164-8_124) nagyon hasznos az adatok feltárásához. Nézzük meg, segíthet-e felfedezni a nigériai közönség zenehallgatási szokásainak trendjeit és mintázatait.

✅ Gondolkodj el egy percig a klaszterezés lehetséges felhasználásain. A való életben például akkor végzünk klaszterezést, amikor egy halom szennyest kell szétválogatnunk a családtagok ruhái szerint 🧦👕👖🩲. Az adattudományban akkor alkalmazzuk, amikor egy felhasználó preferenciáit próbáljuk elemezni, vagy egy címkézetlen adathalmaz jellemzőit szeretnénk meghatározni. A klaszterezés bizonyos értelemben segít rendet teremteni a káoszban – ahogyan a zoknis fiókban is.

[![Bevezetés a gépi tanulásba](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Kattints a fenti képre a videó megtekintéséhez: John Guttag, az MIT munkatársa bemutatja a klaszterezést

Szakmai környezetben a klaszterezés többek között piaci szegmentálásra használható, például annak meghatározására, hogy mely korcsoportok milyen termékeket vásárolnak. Egy másik felhasználási mód az anomáliák észlelése, például a hitelkártyás tranzakciók adathalmazában előforduló csalások felderítése. A klaszterezéssel orvosi felvételek egy csoportjában daganatokat is azonosíthatsz. 

✅ Gondolkodj el egy percig azon, hol találkozhattál már klaszterezéssel a gyakorlatban, például banki, e-kereskedelmi vagy üzleti környezetben.

> 🎓 Érdekesség: a klaszterelemzés az 1930-as években az antropológia és a pszichológia területéről indult. El tudod képzelni, mire használhatták?

Alternatívaként keresési eredmények csoportosítására is használhatod – például vásárlási linkek, képek vagy értékelések szerint. A klaszterezés akkor hasznos, ha nagy adathalmazzal dolgozol, amelyet le szeretnél egyszerűsíteni, majd részletesebben elemezni. Így a technikával más modellek felépítése előtt is tanulhatsz az adatokról.

✅ Miután az adataidat klaszterekbe rendezted, minden klaszterhez hozzárendelsz egy klaszterazonosítót. Ez a technika az adathalmazok adatvédelmének megőrzésében is hasznos lehet: az adatpontokra a klaszterazonosítójukkal hivatkozhatsz, ahelyett hogy azonosításra alkalmas, árulkodóbb adatokat használnál. Eszedbe jut más ok is, amiért egy klaszter azonosításához inkább a klaszterazonosítóra hivatkoznál, nem pedig a klaszter más elemeire?

Mélyítsd el a klaszterezési technikákról szerzett ismereteidet ebben a [tanulási modulban](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Ismerkedés a klaszterezéssel

[A Scikit-learn módszerek széles választékát kínálja](https://scikit-learn.org/stable/modules/clustering.html) a klaszterezéshez. A választott módszer a felhasználási esettől függ. A dokumentáció szerint mindegyik módszernek megvannak a maga előnyei. Az alábbi táblázat a Scikit-learn által támogatott módszerek egyszerűsített áttekintését és a megfelelő felhasználási eseteket mutatja be:

| Módszer neve                  | Felhasználási eset                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | általános célú, induktív                                             |
| Affinity propagation         | sok, egyenetlen méretű klaszter, induktív                                       |
| Mean-shift                   | sok, egyenetlen méretű klaszter, induktív                                       |
| Spektrális klaszterezés          | kevés, egyenletes méretű klaszter, transzduktív                                       |
| Ward-féle hierarchikus klaszterezés | sok, korlátozott klaszter, transzduktív                               |
| Agglomeratív klaszterezés     | sok, korlátozott klaszter, nem euklideszi távolságok, transzduktív               |
| DBSCAN                       | nem sík geometria, egyenetlen méretű klaszterek, transzduktív                       |
| OPTICS                       | nem sík geometria, változó sűrűségű, egyenetlen méretű klaszterek, transzduktív |
| Gauss-keverékmodellek            | sík geometria, induktív                                               |
| BIRCH                        | kiugró értékeket tartalmazó nagy adathalmaz, induktív                                 |

> 🎓 A klaszterek létrehozásának módja nagyban függ attól, hogyan gyűjtjük csoportokba az adatpontokat. Nézzünk meg néhány fogalmat:
>
> 🎓 [„Transzduktív” és „induktív”](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> A transzduktív következtetés olyan megfigyelt tanítópéldákból származik, amelyek konkrét tesztesetekhez rendelhetők. Az induktív következtetés olyan tanítópéldákból ered, amelyek általános szabályokhoz vezetnek, és ezeket a szabályokat csak ezután alkalmazzák a tesztesetekre. 
> 
> Példa: Képzelj el egy adathalmazt, amelynek csak egy része van felcímkézve. Egyes elemek „bakelitlemezek”, mások „CD-k”, néhány pedig címkézetlen. Az a feladatod, hogy címkéket adj a címkézetlen elemeknek. Ha induktív megközelítést választasz, olyan modellt tanítasz be, amely felismeri a „bakelitlemezeket” és a „CD-ket”, majd ezeket a címkéket alkalmazod a címkézetlen adatokra. Ez a megközelítés nehezen boldogul azokkal az elemekkel, amelyek valójában „kazetták”. A transzduktív megközelítés ezzel szemben hatékonyabban kezeli az ismeretlen adatokat, mert a hasonló elemeket csoportosítja, majd címkét rendel a csoporthoz. Ebben az esetben a klaszterek például a „kerek zenei tárgyakat” és a „szögletes zenei tárgyakat” különíthetik el. 
> 
> 🎓 [„Nem sík” és „sík” geometria](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> A matematikai terminológiából eredő „nem sík” és „sík” geometria arra utal, hogy a pontok közötti távolságokat „sík” ([euklideszi](https://wikipedia.org/wiki/Euclidean_geometry)) vagy „nem sík” (nem euklideszi) geometriai módszerekkel mérjük. 
>
>A „sík” ebben az összefüggésben az euklideszi geometriára utal (amelynek egyes részeit „síkgeometria” néven tanítják), a nem sík pedig a nem euklideszi geometriára utal. Mi köze van a geometriának a gépi tanuláshoz? Nos, mivel mindkét terület a matematikán alapul, a klaszterek pontjai közötti távolság mérésére közös módszerre van szükség. Ez az adatok jellegétől függően történhet „sík” vagy „nem sík” módon. [Az euklideszi távolságokat](https://wikipedia.org/wiki/Euclidean_distance) a két pont közötti szakasz hosszával mérjük. [A nem euklideszi távolságokat](https://wikipedia.org/wiki/Non-Euclidean_geometry) egy görbe mentén mérjük. Ha az adatokat ábrázolva azt látod, hogy nem egy síkon helyezkednek el, előfordulhat, hogy speciális algoritmust kell használnod a kezelésükhöz.
>
![Sík és nem sík geometria – infografika](../../../../translated_images/hu/flat-nonflat.d1c8c6e2a96110c1.webp)
> Az infografikát készítette: [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Távolságok”](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> A klasztereket a távolságmátrixuk határozza meg, vagyis a pontok közötti távolságok. Ezek a távolságok többféleképpen mérhetők. Az euklideszi klasztereket a pontértékek átlaga határozza meg, és van egy „centroidjuk”, vagyis középpontjuk. A távolságokat tehát ettől a centroidtól mérjük. A nem euklideszi távolságok esetében „klaszteroidokat” használunk: ezek azok a pontok, amelyek a legközelebb vannak a többi ponthoz. A klaszteroidok többféleképpen is meghatározhatók.
> 
> 🎓 [„Korlátozott”](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [A korlátozott klaszterezés](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) „félig felügyelt” tanulást vezet be ebbe a felügyelet nélküli módszerbe. A pontok közötti kapcsolatokat „nem kapcsolható össze” vagy „össze kell kapcsolni” jelöléssel látjuk el, így bizonyos szabályokat kényszerítünk az adathalmazra.
>
>Példa: Ha egy algoritmust szabadjára engedünk egy címkézetlen vagy részben címkézett adathalmazon, az általa létrehozott klaszterek gyenge minőségűek lehetnek. A fenti példában a klaszterek a „kerek zenei tárgyakat”, a „szögletes zenei tárgyakat”, a „háromszög alakú tárgyakat” és a „süteményeket” csoportosíthatják. Ha néhány korlátozást vagy követendő szabályt adunk meg („a tárgy műanyagból készüljön”, „a tárgy legyen képes zenét lejátszani”) az segíthet „korlátozni” az algoritmust, hogy jobb döntéseket hozzon.
> 
> 🎓 „Sűrűség”
> 
> A „zajos” adatot „sűrűnek” tekintjük. Az egyes klaszterek pontjai közötti távolságok vizsgálatakor kiderülhet, hogy a klaszterek kisebb vagy nagyobb sűrűségűek, vagyis „zsúfoltak”. Ezért az ilyen adatokat megfelelő klaszterezési módszerrel kell elemezni. [Ez a cikk](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) bemutatja a K-Means klaszterezési és a HDBSCAN-algoritmusok közötti különbséget egy zajos, változó klasztersűrűségű adathalmaz vizsgálatán keresztül.

## Klaszterezési algoritmusok

Több mint 100 klaszterezési algoritmus létezik, és hogy melyiket érdemes használni, az a rendelkezésre álló adatok jellegétől függ. Nézzünk meg néhány fontosabbat:

- **Hierarchikus klaszterezés**. Ha egy objektumot egy közeli objektumhoz való közelsége alapján sorolunk be, nem pedig egy távolabbihoz viszonyítva, akkor a klaszterek az objektumok egymáshoz viszonyított távolsága alapján jönnek létre. A Scikit-learn agglomeratív klaszterezése hierarchikus.

   ![Hierarchikus klaszterezés – infografika](../../../../translated_images/hu/hierarchical.bf59403aa43c8c47.webp)
   > Az infografikát készítette: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Centroidalapú klaszterezés**. Ehhez a népszerű algoritmushoz először meg kell adni a „k” értékét, vagyis a létrehozandó klaszterek számát. Ezután az algoritmus meghatározza a klaszter középpontját, és e pont köré gyűjti az adatokat. [A K-means klaszterezés](https://wikipedia.org/wiki/K-means_clustering) a centroidalapú klaszterezés népszerű változata. A középpontot a legközelebbi átlag alapján határozza meg, innen kapta a nevét. A klaszteren belüli négyzetes távolság minimalizálódik.

   ![Centroidalapú klaszterezés – infografika](../../../../translated_images/hu/centroid.097fde836cf6c918.webp)
   > Az infografikát készítette: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Eloszlásalapú klaszterezés**. A statisztikai modellezésen alapuló eloszlásalapú klaszterezés annak meghatározására összpontosít, hogy mekkora a valószínűsége annak, hogy egy adatpont egy klaszterhez tartozik, majd ennek megfelelően rendeli hozzá. A Gauss-keverékes módszerek ebbe a típusba tartoznak.

- **Sűrűségalapú klaszterezés**. Az adatpontokat a sűrűségük, vagyis az egymás körüli csoportosulásuk alapján rendeljük klaszterekhez. A csoporttól távol eső adatpontok kiugró értéknek vagy zajnak számítanak. A DBSCAN, a Mean-shift és az OPTICS ebbe a klaszterezési típusba tartozik.

- **Rácsalapú klaszterezés**. Többdimenziós adathalmazok esetén létrehozunk egy rácsot, az adatokat pedig elosztjuk a rács cellái között, így hozva létre klasztereket.

## Gyakorlat – klaszterezd az adataidat

A klaszterezési technikát sokat segíti a megfelelő vizualizáció, ezért kezdjük a zenei adataink megjelenítésével. Ez a gyakorlat segít eldönteni, hogy az adatok jellegéhez melyik klaszterezési módszert érdemes a leghatékonyabban használnunk.

1. Nyisd meg a [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) fájlt ebben a mappában.

1. Importáld a `Seaborn` csomagot az adatok megfelelő vizualizálásához.

    ```python
    !pip install seaborn
    ```

1. Fűzd hozzá a dalok adatait a [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv)fájlból. Tölts fel egy adatkeretet a dalok adataival. Készítsd elő ezeket az adatok feltárására: importáld a könyvtárakat, majd írasd ki az adatokat:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Ellenőrizd az adatok első néhány sorát:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Kérjünk néhány információt az adatkeretről a következő meghívásával: `info()`:

    ```python
    df.info()
    ```

   A kimenet így néz ki:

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

1. Ellenőrizzük, hogy vannak-e null értékek, a következő meghívásával: `isnull()` és ellenőrizzük, hogy az összeg 0:

    ```python
    df.isnull().sum()
    ```

    Jól néz ki:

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

1. Írjuk le az adatokat:

    ```python
    df.describe()
    ```

    |       | release_date | hossz      | népszerűség | táncolhatóság | akusztikusság | energia   | instrumentalitás | élő jelleg | hangosság  | beszédszerűség | tempó      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | darabszám | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | átlag  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | szórás   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | minimum   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | maximum   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Ha klaszterezéssel dolgozunk – ez egy felügyelet nélküli módszer, amelyhez nincs szükség címkézett adatokra –, miért címkékkel jelenítjük meg ezeket az adatokat? Az adatok feltárásának szakaszában hasznosak, de a klaszterezési algoritmusok működéséhez nem szükségesek. Akár el is távolíthatnánk az oszlopfejléceket, és az adatokat az oszlopszámukkal azonosíthatnánk. 

Nézzük meg az adatok általános értékeit. Figyeljük meg, hogy a népszerűség értéke lehet „0” is; ez olyan dalokat jelöl, amelyeknek nincs helyezésük. Hamarosan eltávolítjuk ezeket.

1. Oszlopdiagrammal derítsük ki, melyek a legnépszerűbb műfajok:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![legnépszerűbb](../../../../translated_images/hu/popular.9c48d84b3386705f.webp)

✅ Ha több legmagasabb értéket szeretnél látni, módosítsd a top `[:5]` értékét nagyobbra, vagy távolítsd el, hogy mindet lásd.

Ha a legnépszerűbb műfaj értéke „Missing”, az azt jelenti, hogy a Spotify nem sorolta be. Távolítsuk el tehát ezeket.

1. A hiányzó adatok szűréssel történő eltávolítása

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Ellenőrizzük újra a műfajokat:

    ![most popular](../../../../translated_images/hu/all-genres.1d56ef06cefbfcd6.webp)

1. Messze a három legnépszerűbb műfaj dominálja ezt az adathalmazt. Összpontosítsunk a `afro dancehall`, `afropop`és a `nigerian pop`műfajra, továbbá szűrjük ki az adathalmazból a 0 népszerűségi értékű elemeket (vagyis azokat, amelyeket az adathalmaz nem sorolt be népszerűség szerint, ezért a céljaink szempontjából zajnak tekinthetők):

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

1. Végezzünk egy gyors ellenőrzést, hogy kiderüljön, korrelálnak-e az adatok valamilyen különösen erős módon:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![korrelációk](../../../../translated_images/hu/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Van-e összefüggés ebben az adathalmazban a dal észlelt népszerűsége és táncolhatósága között? A FacetGrid azt mutatja, hogy koncentrikus körök rajzolódnak ki, műfajtól függetlenül. Lehetséges, hogy a nigériaiak ízlése ennél a műfajnál a táncolhatóság egy bizonyos szintjénél találkozik?  

✅ Próbálj ki különböző adatpontokat: (energy, loudness, speechiness) és további vagy eltérő zenei műfajokat. Mit tudsz felfedezni? Nézd meg a `df.describe()` táblázatot, amely megmutatja az adatpontok általános eloszlását.

### Gyakorlat – az adatok eloszlása

Jelentősen különbözik ez a három műfaj a táncolhatóság észlelt mértékét illetően, a népszerűségük alapján?

1. Vizsgáljuk meg a három legnépszerűbb műfaj adatainak eloszlását a népszerűség és a táncolhatóság szempontjából, a megadott x és y tengely mentén.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Egy általános konvergenciapont körül koncentrikus körök figyelhetők meg, amelyek az adatpontok eloszlását mutatják.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/hu/distribution.9be11df42356ca95.webp)

1. Készítsünk pontdiagramot:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Ugyanezekkel a tengelyekkel készített pontdiagram hasonló konvergenciamintázatot mutat.

    ![Facetgrid](../../../../translated_images/hu/facetgrid.9b2e65ce707eba1f.webp)

Általánosságban a klaszterezésnél pontdiagramokkal jeleníthetjük meg az adatok klasztereit, ezért nagyon hasznos elsajátítani ezt a fajta vizualizációt. A következő leckében felhasználjuk ezeket a szűrt adatokat, és k-means klaszterezéssel olyan csoportokat keresünk, amelyek érdekes módon átfedik egymást.

---

## 🚀 Kihívás

A következő leckére készülve készíts diagramot azokról a különféle klaszterezési algoritmusokról, amelyekkel találkozhatsz, és amelyeket éles környezetben használhatsz. Milyen problémákat próbál megoldani a klaszterezés?

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Áttekintés és önálló tanulás

Ahogy megtanultuk, a klaszterezési algoritmusok alkalmazása előtt érdemes megismerni az adathalmazunk jellegét. Erről bővebben olvashatsz [itt](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Ez a hasznos cikk](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) végigvezet azon, hogyan viselkednek a különféle klaszterezési algoritmusok eltérő alakú adatok esetén.

## Feladat

[Nézz utána a klaszterezéshez használható más vizualizációknak](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->