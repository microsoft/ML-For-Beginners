# Regressziós modell készítése Scikit-learn használatával: az adatok előkészítése és vizualizálása

![Adatvizualizációs infografika](../../../../translated_images/hu/data-visualization.54e56dded7c1a804.webp)

Infografika: [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Ez a lecke R-ben is elérhető!!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Bevezetés

Most, hogy rendelkezésére állnak a Scikit-learn használatával történő gépi tanulási modellek létrehozásának megkezdéséhez szükséges eszközök, készen áll arra, hogy kérdéseket tegyen fel az adatainak. Az adatokkal végzett munka és az ML-megoldások alkalmazása során nagyon fontos, hogy tudja, hogyan tegye fel a megfelelő kérdést, amellyel teljes mértékben kiaknázhatja az adatkészletében rejlő lehetőségeket.

Ebben a leckében megtanulja:

- Hogyan készítse elő az adatait a modellépítéshez.
- Hogyan használja a Matplotlibet adatvizualizációra.
- Hogyan használja a Seabornt kifejezőbb adatvizualizációk készítésére.

## A megfelelő kérdés feltétele az adatoknak

A megválaszolandó kérdés határozza meg, hogy milyen típusú ML-algoritmusokat fog alkalmazni. A kapott válasz minősége pedig nagymértékben az adatok jellegétől függ.

Vessen egy pillantást az [adatokra](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) amelyeket ehhez a leckéhez mellékeltünk. Ezt a .csv-fájlt megnyithatja a VS Code-ban. Gyors átnézés után rögtön látszik, hogy üres cellák, karakterláncok és numerikus adatok vegyesen szerepelnek benne. Van egy különös, „Package” nevű oszlop is, amelyben az adatok között „sacks”, „bins” és más értékek vegyesen fordulnak elő. Az adatok valójában kissé zavarosak.

[![ML kezdőknek – adatkészlet elemzése és tisztítása](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kattintson a fenti képre, és nézze meg a rövid videót, amely bemutatja az adatok előkészítését ehhez a leckéhez.

Valójában nem túl gyakori, hogy az ember olyan adatkészletet kap, amely a dobozból kivéve teljesen készen áll egy ML-modell létrehozására. Ebben a leckében megtanulja, hogyan készítsen elő egy nyers adatkészletet szabványos Python-könyvtárak használatával. Emellett az adatok vizualizálásának különféle technikáit is megismeri.

## Esettanulmány: „a sütőtökpiac”

Ebben a mappában a gyökérkönyvtárban talál egy .csv-fájlt, `data` amelynek neve [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) és 1757 sorban tartalmaz adatokat a sütőtökpiacról, városok szerint csoportosítva. Ezek a nyers adatok az alábbi dokumentumból származnak: [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) amelyet az Egyesült Államok Mezőgazdasági Minisztériuma tett közzé.

### Adatok előkészítése

Ezek az adatok nyilvánosak. Városonként több külön fájlban is letölthetők az USDA webhelyéről. Hogy elkerüljük a sok külön fájlt, az összes város adatait egyetlen táblázatba fűztük össze, így már _előkészítettük_ az adatokat valamennyire. Most nézzük meg közelebbről az adatokat.

### A sütőtökadatok – első következtetések

Mit vesz észre ezeken az adatokon? Már látta, hogy karakterláncok, számok, üres cellák és különös értékek vegyesen szerepelnek bennük, amelyeket értelmeznie kell.

Milyen kérdést tehet fel ezeknek az adatoknak a felhasználásával egy regressziós technikával? Például: „Jósolja meg az adott hónapban eladásra kínált sütőtök árát.” Az adatokat újra áttekintve látható, hogy néhány módosítást kell végrehajtania a feladathoz szükséges adatszerkezet létrehozásához.
## Gyakorlat – a sütőtökadatok elemzése

Használjuk a [Pandast,](https://pandas.pydata.org/), (a név jelentése `Python Data Analysis`) egy nagyon hasznos eszköz az adatok átalakításához, elemzéséhez és a sütőtökadatok előkészítéséhez.

### Először ellenőrizze, hogy hiányoznak-e dátumok

Először ellenőriznie kell, hogy hiányoznak-e dátumok. Ehhez tegye a következőket:

1. Alakítsa át a dátumokat hónapformátumúvá (ezek amerikai dátumok, tehát a formátumuk `MM/DD/YYYY`).
2. Nyerje ki a hónapot egy új oszlopba.

Nyissa meg a _notebook.ipynb_ fájlt a Visual Studio Code-ban, és importálja a táblázatot egy új Pandas-adatkeretbe.

1. A `head()` függvénnyel tekintse meg az első öt sort.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Melyik függvénnyel tekintené meg az utolsó öt sort?

1. Ellenőrizze, hogy hiányoznak-e adatok az aktuális adatkeretből:

    ```python
    pumpkins.isnull().sum()
    ```

    Vannak hiányzó adatok, de lehet, hogy ez nem számít az adott feladat szempontjából.

1. Az adatkerettel való munka megkönnyítéséhez válassza ki csak a szükséges oszlopokat a `loc` függvénnyel, amely az eredeti adatkeretből sorokat kér le (első paraméterként megadva,) és oszlopokat (második paraméterként megadva). Az alábbi `:` kifejezés azt jelenti, hogy „az összes sor”.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Másodszor határozza meg a sütőtök átlagárát

Gondolja át, hogyan határozhatja meg a sütőtök átlagárát egy adott hónapban. Mely oszlopokat választaná ehhez a feladathoz? Tipp: három oszlopra lesz szüksége.

Megoldás: vegye a `Low Price` és az `High Price` oszlopok átlagát az új Price oszlop kitöltéséhez, a Date oszlopot pedig alakítsa át úgy, hogy csak a hónap jelenjen meg benne. Szerencsére a fenti ellenőrzés alapján a dátumokból és az árakból egyetlen adat sem hiányzik.

1. Az átlag kiszámításához adja hozzá a következő kódot:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Nyugodtan írasson ki bármilyen adatot az ellenőrzéshez a `print(month)`.

2. Most másolja át az átalakított adatokat egy új Pandas-adatkeretbe:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Az adatkeret kiíratásával egy tiszta, rendezett adatkészletet kap, amelyre építve létrehozhatja az új regressziós modelljét.

### De várjon! Van itt valami furcsa!

Ha megnézi a `Package` oszlopot, láthatja, hogy a sütőtököt sokféle kiszerelésben árulják. Némelyiket „1 1/9 bushel” mértékegységben, másokat „1/2 bushel” mértékegységben adják meg; van, amelyik darabra, van, amelyik fontra, és van, amelyik különböző méretű nagy dobozban kapható.

> Úgy tűnik, a sütőtököt nagyon nehéz egységesen lemérni

Az eredeti adatokban elmélyedve érdekes, hogy azoknál a tételeknél, amelyeknél az `Unit of Sale` értéke „EACH” vagy „PER BIN”, a `Package` típus értéke szintén lehet hüvelykenként, tárolónként vagy „darabonként”. Úgy tűnik, a sütőtököt nagyon nehéz egységesen lemérni, ezért szűrjük ki az adatokat úgy, hogy csak azok a sütőtökök maradjanak, amelyek `Package` oszlopában szerepel a „bushel” karakterlánc.

1. Adjon hozzá egy szűrőt a fájl elejéhez, az első .csv-import alá:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Ha most kiírja az adatokat, láthatja, hogy csak az a körülbelül 415 sor maradt meg, amelyek bushelenként árult sütőtököket tartalmaznak.

### De várjon! Van még egy teendő

Észrevette, hogy a bushel mennyisége soronként változik? Normalizálnia kell az árakat, hogy bushelenkénti árat kapjon, ezért végezzen néhány számítást az értékek egységesítéséhez.

1. Adja hozzá ezeket a sorokat a new_pumpkins adatkeretet létrehozó blokk után:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ A [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)szerint a bushel súlya a termény típusától függ, mivel térfogategység. „Egy bushel paradicsomnak például 56 fontot kell nyomnia... A levelek és a zöldségek nagyobb helyet foglalnak el kisebb súly mellett, ezért egy bushel spenót mindössze 20 font.” Ez elég bonyolult! Ne foglalkozzunk a bushel fonttá alakításával, hanem inkább bushelenként adjuk meg az árat. A sütőtökbushelekkel kapcsolatos vizsgálódás azonban jól mutatja, mennyire fontos megérteni az adatok természetét!

Most már elemezheti az egységárakat a bushel szerinti mérték alapján. Ha még egyszer kiírja az adatokat, láthatja, hogyan egységesítettük őket.

✅ Észrevette, hogy a fél bushelenként árult sütőtökök nagyon drágák? Ki tudja találni, miért? Tipp: a kisebb sütőtökök jóval drágábbak lehetnek a nagyobbaknál, valószínűleg azért, mert egy bushelbe sokkal több fér belőlük, mivel egy nagy, üreges, pitéhez való sütőtök sok helyet foglal el.

## Vizualizációs stratégiák

Az adattudósok feladatai közé tartozik az általuk használt adatok minőségének és jellegének bemutatása. Ennek érdekében gyakran készítenek érdekes vizualizációkat, ábrákat, grafikonokat és diagramokat, amelyek az adatok különböző aspektusait mutatják be. Így vizuálisan is megjeleníthetik azokat az összefüggéseket és hiányosságokat, amelyeket másként nehéz lenne feltárni.

[![ML kezdőknek – adatok vizualizálása a Matplotlib használatával](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Kattintson a fenti képre, és nézze meg a rövid videót, amely bemutatja az adatok vizualizálását ehhez a leckéhez.

A vizualizációk azt is segíthetnek meghatározni, hogy az adatokhoz melyik gépi tanulási technika a legmegfelelőbb. Ha például egy szórásdiagram pontjai láthatóan egy vonalat követnek, az azt jelzi, hogy az adatok alkalmasak lehetnek egy lineáris regressziós feladatra.

A Jupyter-jegyzetfüzetekben jól használható adatvizualizációs könyvtár például a [Matplotlib,](https://matplotlib.org/) (amellyel az előző leckében is találkozott).

> Bővítse adatvizualizációs ismereteit ezekkel az [oktatóanyagokkal.](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Gyakorlat – kísérletezés a Matplotlibbel

Próbáljon létrehozni néhány alapvető ábrát az imént létrehozott új adatkeret megjelenítésére. Mit mutatna egy egyszerű vonaldiagram?

1. Importálja a Matplotlibet a fájl elején, a Pandas importálása alá:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Futtassa újra a teljes jegyzetfüzetet a frissítéshez.
1. Adjon hozzá egy cellát a jegyzetfüzet alján, amely az adatokat dobozdiagramként ábrázolja:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Szórásdiagram az ár és a hónap kapcsolatáról](../../../../translated_images/hu/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Tegye hasznossá

Ahhoz, hogy a diagramok hasznos adatokat jelenítsenek meg, általában valamilyen módon csoportosítani kell az adatokat. Próbáljunk olyan ábrát készíteni, amelynek y tengelye a hónapokat mutatja, az adatok pedig az eloszlást szemléltetik.

1. Adjon hozzá egy cellát csoportosított oszlopdiagram készítéséhez:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Oszlopdiagram az ár és a hónap kapcsolatáról](../../../../translated_images/hu/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Gyakorlat – kísérletezés a Seabornnal

A Matplotlib hatékony eszköz, de sok kódra lehet szükség egy igényesen kidolgozott diagram elkészítéséhez. [A Seaborn](https://seaborn.pydata.org/) egy olyan könyvtár, amely a _Matplotlibre_ épül, és statisztikai adatvizualizációra készült. Közvetlenül együttműködik a Pandas-adatkeretekkel, tetszetős alapértelmezett stílusokat alkalmaz, és jóval kevesebb kóddal teszi lehetővé informatív ábrák létrehozását. Mivel a Seaborn Matplotlib-objektumokat ad vissza, a Matplotlibről szerzett ismereteit továbbra is felhasználhatja az eredmény finomhangolására.

> Ha még nincs telepítve a Seaborn, telepítse a következő paranccsal `pip install seaborn`.

1. Importálja a Seabornt a jegyzetfüzet elején, a többi import alá. Hagyományosan a következő néven importáljuk: `sns`:

    ```python
    import seaborn as sns
    ```

### Szórásdiagramok az összefüggések bemutatására

A modellépítés előtti adatfeltárás fontos része annak keresése, hogy milyen _összefüggések_ vannak a változók között. Az [szórásdiagram](https://en.wikipedia.org/wiki/Scatter_plot) az egyik legjobb eszköz erre: ha úgy tűnik, hogy a pontok egy vonalat követnek, akkor a két változó korrelálhat, ami jó jel arra, hogy működhet egy lineáris regressziós modell.

1. Készítse el újra a korábbi ár-hónap szórásdiagramot, ezúttal a Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relációs diagram)függvényével, amely közvetlenül együttműködik az adatkeret oszlopaival:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Seaborn-szórásdiagram az ár és a hónap kapcsolatáról](../../../../translated_images/hu/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Vonaldiagramra válthat, ha megadja a `kind="line"`értéket. A Seaborn még egy árnyékolt sávot is rajzol, amely a vonal körüli konfidenciaintervallumot mutatja:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Seaborn-vonaldiagram az ár és a hónap kapcsolatáról](../../../../translated_images/hu/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Oszlopdiagramok az eloszlások bemutatására

Korábban kézzel csoportosítottad az adatokat, hogy Matplotlib segítségével oszlopdiagramot készíts. A Seaborn [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorikus diagram) diagramja elvégzi helyetted a csoportosítást és az aggregálást. Alapértelmezés szerint `kind="bar"` az egyes kategóriák átlagát jeleníti meg, valamint egy fekete vonallal jelzi a konfidenciaintervallumot.

1. Készíts oszlopdiagramot a havi átlagárakról:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Seaborn-oszlopdiagram, amely a havi árak eloszlását mutatja](../../../../translated_images/hu/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Hőtérképek a korrelációk bemutatására

A szórásdiagramok egyszerre két változót hasonlítanak össze. Ha több numerikus oszlopod van, egy [hőtérkép](https://en.wikipedia.org/wiki/Heat_map) lehetővé teszi, hogy egyszerre megtekintsd a kapcsolat erősségét _minden_ oszloppár között. Ez bevett módszer annak felmérésére, hogy mely jellemzők korrelálnak leginkább, mielőtt kiválasztanád, melyeket használd fel egy modellhez (és ugyanezt a diagramtípust később az osztályozásban használt konfúziós mátrixok megjelenítésére is használják).

1. Készíts korrelációs mátrixot Pandasszal, majd rajzold meg a Seaborn [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Az `annot=True` opció minden cellában kiírja a korrelációs értékeket:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Seaborn-hőtérkép, amely a numerikus oszlopok közötti korrelációkat mutatja](../../../../translated_images/hu/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib vagy Seaborn?

Mindkét könyvtárat érdemes ismerni:

- **A Matplotlib** részletesen szabályozhatóvá teszi a diagramok minden elemét, és szinte minden más Python-ábrázolókönyvtár erre épül.
- **A Seaborn** magasabb szintű függvényeket és esztétikus alapértelmezett beállításokat kínál statisztikai diagramokhoz, közvetlenül használható adatkeretekkel, és gyakran gyorsabb a feltáró adatelemzéshez.

Gyakori munkafolyamat, hogy először a Seabornt használjuk az adatok gyors feltárására, majd a részletek testreszabásához áttérünk a Matplotlibre.

---

## 🚀Kihívás

Fedezd fel a Matplotlib és a Seaborn által kínált különböző vizualizációtípusokat. Mely típusok a legalkalmasabbak a regressziós feladatokhoz?

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Ismétlés és önálló tanulás

Nézd meg, milyen sokféleképpen lehet adatokat vizualizálni. Készíts listát az elérhető különböző könyvtárakról, és jegyezd fel, hogy melyik milyen feladathoz a legalkalmasabb, például 2D-s vagy 3D-s vizualizációkhoz. Mire jutsz?

## Feladat

[A vizualizáció felfedezése](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->