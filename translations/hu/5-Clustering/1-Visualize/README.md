# Bevezetés a klaszterezésbe

A klaszterezés egyfajta [felügyelet nélküli tanulás](https://wikipedia.org/wiki/Unsupervised_learning) amely abból indul ki, hogy az adathalmaz címkézetlen, vagy a bemeneteihez nincsenek előre meghatározott kimenetek rendelve. Különféle algoritmusokkal dolgozza fel a címkézetlen adatokat, és az adatokban felismert mintázatok alapján csoportokat hoz létre. 

[![No One Like You, PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Videó megtekintéséhez kattints a fenti képre. Miközben a gépi tanulás klaszterezéssel foglalkozó részét tanulod, hallgass néhány nigériai dancehall-számot – ez a PSquare 2014-es, nagy népszerűségnek örvendő dala.

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Bevezetés

[A klaszterezés](https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124) nagyon hasznos az adatok feltárásához. Nézzük meg, segíthet-e felfedezni, milyen trendek és mintázatok figyelhetők meg a nigériai közönség zenehallgatási szokásaiban.

✅ Gondolkodj el egy percig azon, mire használható a klaszterezés. A hétköznapokban akkor is klaszterezést végzel, amikor egy halom szennyest kell szétválogatnod a családtagok ruhái szerint 🧦👕👖🩲. Az adattudományban akkor alkalmazunk klaszterezést, amikor egy felhasználó preferenciáit próbáljuk elemezni, vagy egy címkézetlen adathalmaz jellemzőit szeretnénk meghatározni. A klaszterezés bizonyos értelemben segít rendet teremteni a káoszban, akár egy zoknis fiókban.

[![Bevezetés a gépi tanulásba](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Videó megtekintéséhez kattints a fenti képre: John Guttag, az MIT munkatársa bemutatja a klaszterezést

A szakmai gyakorlatban a klaszterezés többek között piaci szegmentációra, például annak meghatározására használható, hogy mely korcsoportok milyen termékeket vásárolnak. Egy másik felhasználási mód az anomáliadetektálás, például a hitelkártya-tranzakciók adathalmazában előforduló csalások felderítése. A klaszterezéssel akár daganatokat is kereshetsz egy sorozat orvosi felvételen. 

✅ Gondolkodj el egy percig azon, hogy a mindennapokban hol találkozhattál már klaszterezéssel – például banki, e-kereskedelmi vagy üzleti környezetben.

> 🎓 Érdekes módon a klaszteranalízis az 1930-as években az antropológia és a pszichológia területéről indult. El tudod képzelni, mire használhatták?

Használhatod például keresési eredmények csoportosítására is – például vásárlási hivatkozások, képek vagy értékelések szerint. A klaszterezés akkor hasznos, ha nagy adathalmazzal rendelkezel, amelyet szeretnél kisebbé tenni, és amelyen részletesebb elemzést végeznél. Ezért a technikával az adatokról tanulhatsz, mielőtt más modelleket építenél.

✅ Miután az adatokat klaszterekbe rendezted, klaszterazonosítót rendelsz hozzájuk. Ez a technika az adathalmazok adatvédelmének megőrzésekor is hasznos lehet: egy adatpontra a klaszterazonosítójával hivatkozhatsz ahelyett, hogy több, személyazonosításra alkalmas adatot árulnál el róla. Eszedbe jut más ok is, amiért a klaszterazonosítóval hivatkoznál az adott pontra, nem pedig a klaszter más jellemzőivel azonosítanád?

Mélyítsd el a klaszterezési technikákról szerzett ismereteidet ebben a [tanulási modulban](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Kezdjük a klaszterezéssel

[A Scikit-learn számos](https://scikit-learn.org/stable/modules/clustering.html) klaszterezési módszert kínál. A választás a felhasználási esettől függ. A dokumentáció szerint mindegyik módszernek megvannak a maga előnyei. Az alábbi egyszerűsített táblázat bemutatja a Scikit-learn által támogatott módszereket és a hozzájuk illő felhasználási eseteket:

| Módszer neve                  | Felhasználási eset                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | általános célú, induktív                                             |
| Affinitásterjedés         | sok, egyenetlen méretű klaszter, induktív                                       |
| Mean-shift                   | sok, egyenetlen méretű klaszter, induktív                                       |
| Spektrális klaszterezés          | kevés, egyenletes méretű klaszter, transzduktív                                       |
| Ward-féle hierarchikus klaszterezés | sok, korlátozott klaszter, transzduktív                               |
| Aglomeratív klaszterezés     | sok, korlátozott klaszter, nem euklideszi távolságok, transzduktív               |
| DBSCAN                       | nem sík geometria, egyenetlen méretű klaszterek, transzduktív                       |
| OPTICS                       | nem sík geometria, változó sűrűségű, egyenetlen méretű klaszterek, transzduktív |
| Gauss-keverékek            | sík geometria, induktív                                               |
| BIRCH                        | kiugró értékeket tartalmazó nagy adathalmaz, induktív                                 |

> 🎓 A klaszterek létrehozásának módja nagymértékben függ attól, hogyan rendezzük csoportokba az adatpontokat. Nézzünk meg néhány fontos fogalmat:
>
> 🎓 [„Transzduktív” és „induktív”](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> A transzduktív következtetés a megfigyelt tanító esetekből indul ki, amelyek meghatározott tesztesetekhez kapcsolódnak. Az induktív következtetés olyan tanító esetekből indul ki, amelyek általános szabályokhoz vezetnek; ezeket a szabályokat csak ezután alkalmazzuk a tesztesetekre. 
> 
> Például képzelj el egy részben címkézett adathalmazt. Néhány elem „hanglemez”, néhány „CD”, néhány pedig címkézetlen. A feladatod az, hogy címkéket rendelj a címkézetlen elemekhez. Ha induktív megközelítést választasz, olyan modellt tanítasz be, amely felismeri a „hanglemezeket” és a „CD-ket”, majd ezeket a címkéket a címkézetlen adatokra alkalmazod. Ez a megközelítés nehezen tudja besorolni azokat az elemeket, amelyek valójában „kazetták”. Ezzel szemben a transzduktív megközelítés hatékonyabban kezeli az ismeretlen adatokat: csoportosítja a hasonló elemeket, majd címkét rendel az egyes csoportokhoz. Ebben az esetben a klaszterek például a „kerek zenei tárgyakat” és a „szögletes zenei tárgyakat” különíthetik el. 
> 
> 🎓 [„Nem sík” és „sík” geometria](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> A matematikai terminológiából eredő nem sík és sík geometria arra utal, hogy a pontok közötti távolságokat „sík” ([euklideszi](https://wikipedia.org/wiki/Euclidean_geometry)) vagy „nem sík” (nem euklideszi) geometriai módszerekkel mérjük. 
>
>A „sík” ebben az összefüggésben az euklideszi geometriára utal (amelynek egyes részeit „síkgeometriaként” tanítják), a nem sík pedig a nem euklideszi geometriára utal. Mi köze van a geometriának a gépi tanuláshoz? Mivel mindkét terület a matematikán alapul, közös módszerre van szükség a klaszterek pontjai közötti távolságok méréséhez; ezt az adatok jellegétől függően „sík” vagy „nem sík” módon is megtehetjük. [Az euklideszi távolságokat](https://wikipedia.org/wiki/Euclidean_distance) a két pont közötti szakasz hosszával mérjük. [A nem euklideszi távolságokat](https://wikipedia.org/wiki/Non-Euclidean_geometry) egy görbe mentén mérjük. Ha az adataid ábrázolva úgy tűnnek, mintha nem egy síkon helyezkednének el, előfordulhat, hogy speciális algoritmusra van szükséged a kezelésükhöz.
>
![A sík és nem sík geometriát bemutató infografika](../../../../translated_images/hu/flat-nonflat.d1c8c6e2a96110c1.webp)
> Infografika: [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [„Távolságok”](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> A klasztereket a távolságmátrixuk határozza meg, vagyis a pontok közötti távolságok. Ezek a távolságok többféleképpen mérhetők. Az euklideszi klasztereket a pontértékek átlaga határozza meg; van egy „centroidjuk”, azaz középpontjuk. A távolságokat tehát ehhez a centroidhoz viszonyítva mérjük. A nem euklideszi távolságok a „klaszteroidokhoz” kapcsolódnak, amelyek a többi ponthoz legközelebb eső pontok. A klaszteroidok többféleképpen is meghatározhatók.
> 
> 🎓 [„Korlátozott”](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [A korlátozott klaszterezés](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) „félig felügyelt” tanulást vezet be ebbe a felügyelet nélküli módszerbe. A pontok közötti kapcsolatokat „nem kapcsolható össze” vagy „össze kell kapcsolni” jelöléssel látjuk el, így bizonyos szabályok kötelezővé válnak az adathalmazra nézve.
>
>Például ha egy algoritmust címkézetlen vagy részben címkézett adatokon korlátozások nélkül futtatunk, az általa létrehozott klaszterek gyenge minőségűek lehetnek. A fenti példában a klaszterek csoportosíthatják a „kerek zenei tárgyakat”, a „szögletes zenei tárgyakat”, a „háromszög alakú tárgyakat” és a „süteményeket”. Ha megadunk néhány korlátozást vagy követendő szabályt („a tárgy műanyagból készüljön”, „a tárgy legyen képes zenét lejátszani”) az algoritmus választásait ezekkel a megkötésekkel irányíthatjuk, hogy jobb eredményt adjon.
> 
> 🎓 „Sűrűség”
> 
> A „zajos” adatok „sűrűnek” tekinthetők. Ha megvizsgáljuk, az egyes klaszterek pontjai közötti távolságok eltérő mértékben lehetnek sűrűek, vagyis „zsúfoltak”; ezért az ilyen adatokat megfelelő klaszterezési módszerrel kell elemezni. [Ez a cikk](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) bemutatja, miben különbözik a K-Means klaszterezés és a HDBSCAN algoritmus használata egy zajos, változó klasztersűrűségű adathalmaz feltárásakor.

## Klaszterezési algoritmusok

Több mint 100 klaszterezési algoritmus létezik, és a használatuk az adott adatok jellegétől függ. Nézzünk meg néhány fontosabbat:

- **Hierarchikus klaszterezés**. Ha egy objektumot egy közeli objektumhoz való közelsége alapján sorolunk be, nem pedig egy távolabbi objektumhoz viszonyítva, akkor a klaszterek az objektumok egymástól való távolsága alapján jönnek létre. A Scikit-learn aglomeratív klaszterezése hierarchikus módszer.

   ![Hierarchikus klaszterezést bemutató infografika](../../../../translated_images/hu/hierarchical.bf59403aa43c8c47.webp)
   > Infografika: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Centroidalapú klaszterezés**. Ehhez a népszerű algoritmushoz ki kell választani a „k” értékét, vagyis a létrehozandó klaszterek számát. Ezután az algoritmus meghatározza a klaszter középpontját, és e köré rendezi az adatokat. [A K-means klaszterezés](https://wikipedia.org/wiki/K-means_clustering) a centroidalapú klaszterezés népszerű változata. A középpontot a legközelebbi átlag határozza meg, innen ered az elnevezés. A klasztertől való négyzetes távolságot minimalizáljuk.

   ![Centroidalapú klaszterezést bemutató infografika](../../../../translated_images/hu/centroid.097fde836cf6c918.webp)
   > Infografika: [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Eloszlásalapú klaszterezés**. A statisztikai modellezésen alapuló eloszlásalapú klaszterezés annak meghatározására összpontosít, hogy egy adatpont milyen valószínűséggel tartozik egy klaszterhez, majd ennek alapján rendeli hozzá. A Gauss-keverékes módszerek ebbe a típusba tartoznak.

- **Sűrűségalapú klaszterezés**. Az adatpontokat a sűrűségük, vagyis az egymás körüli csoportosulásuk alapján soroljuk klaszterekbe. A csoporttól távol eső adatpontokat kiugró értéknek vagy zajnak tekintjük. A DBSCAN, a Mean-shift és az OPTICS is ebbe a klaszterezési típusba tartozik.

- **Rácsalapú klaszterezés**. Többdimenziós adathalmazok esetén rácsot hozunk létre, és az adatokat a rács cellái között osztjuk el, így alakítva ki a klasztereket.

## Feladat – klaszterezd az adataidat

A klaszterezést nagyban segíti a megfelelő vizualizáció, ezért kezdjük azzal, hogy ábrázoljuk a zenei adatainkat. Ez a feladat segít eldönteni, hogy az adatok jellegéhez melyik klaszterezési módszer illik a legjobban.

1. Nyisd meg a [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) fájlt ebben a mappában.

1. Importáld a `Seaborn` csomagot az adatok megfelelő vizualizációjához.

    ```python
    !pip install seaborn
    ```

1. Fűzd hozzá a dalok adatait a [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv)fájlból. Tölts be egy adatkeretet a dalokkal kapcsolatos adatokkal. Készítsd elő az adatok feltárását a könyvtárak importálásával és az adatok kiíratásával:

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

1. Kérjünk néhány információt az adatkeretről a következő meghívásával `info()`:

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

1. Ellenőrizzük még egyszer, hogy vannak-e null értékek a következő meghívásával `isnull()` és ellenőrizzük, hogy az összeg 0:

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

    |       | release_date | hossz      | népszerűség | táncolhatóság | akusztikusság | energia   | instrumentalitás | élőség | hangerő  | beszédszerűség | tempó      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | darabszám | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | átlag  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | szórás   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | minimum   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | maximum   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Ha klaszterezéssel dolgozunk, amely egy címkézett adatokat nem igénylő, felügyelet nélküli módszer, miért mutatjuk be ezeket az adatokat címkékkel? Az adatok feltárásának szakaszában hasznosak, de a klaszterezési algoritmusok működéséhez nem szükségesek. Akár el is távolíthatnád az oszlopfejléceket, és az adatokra az oszlopszámukkal hivatkozhatnál. 

Tekintsd meg az adatok általános értékeit. Figyeld meg, hogy a népszerűség értéke „0” is lehet, ami olyan dalokat jelöl, amelyeknek nincs helyezésük. Hamarosan eltávolítjuk ezeket.

1. Oszlopdiagrammal keresd meg a legnépszerűbb műfajokat:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![legnépszerűbb](../../../../translated_images/hu/popular.9c48d84b3386705f.webp)

✅ Ha több legfelső értéket szeretnél látni, állítsd a top `[:5]` értékét nagyobbra, vagy távolítsd el, hogy az összeset lásd.

Ha a legnépszerűbb műfaj „Missing” néven szerepel, az azt jelenti, hogy a Spotify nem sorolta be. Szabaduljunk hát meg tőle.

1. Távolítsd el a hiányzó adatokat szűréssel

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Most ellenőrizzük újra a műfajokat:

    ![most popular](../../../../translated_images/hu/all-genres.1d56ef06cefbfcd6.webp)

1. Messze a három legnépszerűbb műfaj uralja ezt az adathalmazt. Koncentráljunk a következőkre: `afro dancehall`, `afropop`és `nigerian pop`, továbbá szűrjük ki az adathalmazból az összes 0 népszerűségi értékű elemet (vagyis az adathalmazban nem kaptak népszerűségi besorolást, ezért a céljaink szempontjából zajnak tekinthetők):

    ```python
    df = df[(df['artist_top_genre'] == 'afro dancehall') | (df['artist_top_genre'] == 'afropop') | (df['artist_top_genre'] == 'nigerian pop')]
    df = df[(df['popularity'] > 0)]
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

Van-e összefüggés ebben az adathalmazban egy dal észlelt népszerűsége és táncolhatósága között? A FacetGrid azt mutatja, hogy koncentrikus körök rajzolódnak ki, műfajtól függetlenül. Lehetséges, hogy a nigériaiak ízlése ennél a műfajnál a táncolhatóság egy bizonyos szintje körül összpontosul?  

✅ Próbálj ki különböző adatpontokat (energia, hangerő, beszédszerűség) és több, illetve más zenei műfajt is. Mit tudsz felfedezni? Tekintsd meg a `df.describe()` táblázatot az adatpontok általános eloszlásának megtekintéséhez.

### Gyakorlat – az adatok eloszlása

Jelentősen különbözik ez a három műfaj a táncolhatóság észlelt értéke szempontjából, a népszerűségük alapján?

1. Vizsgáld meg a három legnépszerűbb műfaj adatainak eloszlását a népszerűség és a táncolhatóság szerint, a megadott x- és y-tengely mentén.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Az általános konvergenciapont körül koncentrikus köröket fedezhetsz fel, amelyek az adatpontok eloszlását mutatják.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/hu/distribution.9be11df42356ca95.webp)

1. Készíts szórásdiagramot:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Ugyanezeknek a tengelyeknek a szórásdiagramja hasonló konvergenciamintát mutat

    ![Facetgrid](../../../../translated_images/hu/facetgrid.9b2e65ce707eba1f.webp)

A klaszterezésnél általában használhatsz szórásdiagramokat az adatklaszterek megjelenítésére, ezért nagyon hasznos elsajátítani az ilyen típusú vizualizációt. A következő leckében ezt a szűrt adathalmazt használjuk, és k-means klaszterezéssel olyan csoportokat keresünk benne, amelyek érdekes módokon fedik egymást.

---

## 🚀Kihívás

A következő leckére készülve készíts ábrát azokról a különféle klaszterezési algoritmusokról, amelyeket egy éles környezetben felfedezhetsz és használhatsz. Milyen problémákat próbál megoldani a klaszterezés?

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Ismétlés és önálló tanulás

Ahogy megtanultuk, a klaszterezési algoritmusok alkalmazása előtt érdemes megérteni az adathalmaz természetét. Olvass erről bővebben [itt](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Ez a hasznos cikk](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) végigvezet azon, hogyan viselkednek a különböző klaszterezési algoritmusok eltérő alakú adathalmazok esetén.

## Feladat

[Keress más, klaszterezéshez használható vizualizációkat](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->