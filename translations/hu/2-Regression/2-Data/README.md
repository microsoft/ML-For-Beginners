# Regressziós modell készítése Scikit-learnnel: adatok előkészítése és vizualizálása

![Adatvizualizációs infografika](../../../../translated_images/hu/data-visualization.54e56dded7c1a804.webp)

Az infografikát készítette: [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Ez a lecke R-ben is elérhető!!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Bevezetés

Most, hogy beállítottad a Scikit-learnnel történő gépi tanulási modellek készítéséhez szükséges eszközöket, elkezdhetsz kérdéseket feltenni az adataidnak. Az adatokkal végzett munka és az ML-megoldások alkalmazása során nagyon fontos, hogy megértsd, hogyan kell feltenni a megfelelő kérdést, hogy megfelelően kiaknázhasd az adathalmazodban rejlő lehetőségeket.

Ebben a leckében megtanulod:

- Hogyan készítsd elő az adataidat a modellépítéshez.
- Hogyan használd a Matplotlibet adatvizualizációra.
- Hogyan használd a Seabornt kifejezőbb adatvizualizációra.

## A megfelelő kérdés feltevése az adataidnak

A megválaszolandó kérdés határozza meg, hogy milyen típusú ML-algoritmusokat használsz. A kapott válasz minősége pedig nagymértékben függ az adataid természetétől.

Vess egy pillantást a [adatokra](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ehhez a leckéhez. Ezt a .csv fájlt megnyithatod a VS Code-ban. Egy gyors átfutásból rögtön látszik, hogy vannak benne üres cellák, valamint szöveges és numerikus adatok vegyesen. Van egy furcsa, „Package” nevű oszlop is, ahol az adatok között „sacks”, „bins” és egyéb értékek szerepelnek. Valójában elég kuszák az adatok.

[![Gépi tanulás kezdőknek – Adathalmaz elemzése és tisztítása](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kattints a fenti képre, ha rövid videóban szeretnéd végigkövetni az adatok előkészítését ehhez a leckéhez.

Valójában nem túl gyakori, hogy az ember egy teljesen kész, azonnal ML-modell létrehozására használható adathalmazt kapjon. Ebben a leckében megtanulod, hogyan készíts elő egy nyers adathalmazt szabványos Python-könyvtárak használatával. Emellett különféle adatvizualizációs technikákat is megismerhetsz.

## Esettanulmány: „a sütőtökpiac”

Ebben a mappában a gyökérkönyvtárban találsz egy .csv fájlt, `data` amelynek neve [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) és amely 1757 sornyi adatot tartalmaz a sütőtökpiacról, városok szerint csoportosítva. Ezek nyers adatok, amelyeket az Egyesült Államok Mezőgazdasági Minisztériuma által közzétett [Speciális termények terminálpiacainak szabványos jelentései](https://www.marketnews.usda.gov/mnp/fv-report-config-step1?type=termPrice) közül nyertünk ki.

### Adatok előkészítése

Ezek az adatok közkincsnek minősülnek. Városonként, különálló fájlokban tölthetők le az USDA webhelyéről. Annak érdekében, hogy ne kelljen túl sok külön fájllal dolgozni, az összes város adatait egy táblázatba fűztük össze, így már _előkészítettük_ az adatokat egy kicsit. Most nézzük meg közelebbről őket.

### A sütőtökadatok – első következtetések

Mit veszel észre ezeken az adatokon? Már láttad, hogy szövegek, számok, üres cellák és furcsa értékek keverednek bennük, amelyeket értelmezned kell.

Milyen kérdést tehetsz fel ezeknek az adatoknak egy regressziós technika segítségével? Például: „Jósoljuk meg az adott hónapban eladásra kínált sütőtök árát.” Ha újra megnézed az adatokat, láthatod, hogy néhány módosításra van szükség ahhoz, hogy létrehozd a feladathoz szükséges adatszerkezetet.
## Gyakorlat – a sütőtökadatok elemzése

Használjuk a [Pandast](https://pandas.pydata.org/), (a neve ennek a rövidítése: `Python Data Analysis`) egy nagyon hasznos eszköz az adatok alakításához, elemzéséhez és a sütőtökadatok előkészítéséhez.

### Először ellenőrizzük, hogy hiányoznak-e dátumok

Első lépésként ellenőrizned kell, hogy hiányoznak-e dátumok:

1. Alakítsd át a dátumokat havi formátumra (ezek amerikai dátumok, ezért a formátumuk `MM/DD/YYYY`).
2. Nyerj ki egy új oszlopba a hónap értékét.

Nyisd meg a _notebook.ipynb_ fájlt a Visual Studio Code-ban, és importáld a táblázatot egy új Pandas-adatkeretbe.

1. Használd a `head()` függvényt az első öt sor megtekintéséhez.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Melyik függvénnyel tekintenéd meg az utolsó öt sort?

1. Ellenőrizd, vannak-e hiányzó adatok az aktuális adatkeretben:

    ```python
    pumpkins.isnull().sum()
    ```

    Vannak hiányzó adatok, de lehet, hogy ez nem számít az adott feladat szempontjából.

1. A könnyebb munkavégzés érdekében válaszd ki az adatkeretből csak a szükséges oszlopokat a `loc` függvénnyel, amely az eredeti adatkeretből sorok egy csoportját emeli ki (az első paraméterként átadott érték alapján) és az oszlopokat (a második paraméterként átadott érték alapján). Az alábbi `:` kifejezés jelentése: „minden sor”.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Másodszor határozzuk meg a sütőtök átlagárát

Gondold át, hogyan határozhatnád meg a sütőtök átlagárát egy adott hónapban. Mely oszlopokat választanád ehhez a feladathoz? Tipp: 3 oszlopra lesz szükséged.

Megoldás: számítsd ki a `Low Price` és a `High Price` oszlopok átlagát az új Price oszlop kitöltéséhez, és alakítsd át a Date oszlopot úgy, hogy csak a hónap jelenjen meg benne. Szerencsére a fenti ellenőrzés alapján a dátumokból és az árakból egyetlen adat sem hiányzik.

1. Az átlag kiszámításához add hozzá a következő kódot:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Nyugodtan jeleníts meg bármilyen adatot, amelyet ellenőrizni szeretnél, a `print(month)`.

2. Most másold át az átalakított adatokat egy új Pandas-adatkeretbe:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Az adatkeret kiíratásakor egy tiszta, rendezett adathalmazt látsz majd, amelyre építve létrehozhatod az új regressziós modelledet.

### De várjunk csak! Valami furcsaság van itt

Ha megnézed a `Package` oszlopot, láthatod, hogy a sütőtököt sokféle kiszerelésben árulják. Van, amit „1 1/9 busheles” mértékegységben árulnak, másokat „1/2 busheles” mértékegységben, darabra vagy fontra, illetve változó méretű nagy dobozokban.

> Úgy tűnik, a sütőtök súlyát nagyon nehéz egységesen mérni

Ha utánanézünk az eredeti adatoknak, érdekes, hogy azoknál a tételeknél, amelyeknél az `Unit of Sale` értéke „EACH” vagy „PER BIN”, a `Package` típus mértékegysége is lehet hüvelyk, rekesz vagy „darab”. Úgy tűnik, a sütőtök súlyát nagyon nehéz egységesen mérni, ezért szűrjük az adatokat, és csak azokat a sütőtököket válasszuk ki, amelyek mértékegységét tartalmazó szövegben szerepel a „bushel” a `Package` oszlopban.

1. Adj hozzá egy szűrőt a fájl elejéhez, a kezdeti .csv-import alá:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Ha most kiíratod az adatokat, láthatod, hogy már csak a bushelben árult sütőtököket tartalmazó, nagyjából 415 sornyi adatot kapsz.

### De várjunk csak! Még egy dolgot el kell végezni

Észrevetted, hogy a bushelek mennyisége soronként változik? Egységesítened kell az árakat, hogy bushelenkénti árat mutassanak, ezért végezz el néhány számítást az egységesítéshez.

1. Add hozzá ezeket a sorokat a new_pumpkins adatkeretet létrehozó blokk után:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ A [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)szerint a bushel súlya a termény fajtájától függ, mivel térfogatmértékegység. „Egy bushel paradicsomnak például 56 fontot kell nyomnia... A levelek és a zöldek nagyobb helyet foglalnak el kisebb súly mellett, ezért egy bushel spenót csak 20 fontot nyom.” Ez az egész elég bonyolult! Ne foglalkozzunk a bushel-font átváltással, hanem inkább bushelenként adjuk meg az árat. A sütőtök-bushelek ilyen alapos vizsgálata azonban jól mutatja, mennyire fontos megérteni az adatok természetét!

Most már elemezheted az egységárakat a bushelek szerinti mérés alapján. Ha még egyszer kiíratod az adatokat, láthatod, hogy az árakat egységesítettük.

✅ Észrevetted, hogy a fél bushelben árult sütőtökök nagyon drágák? Ki tudod találni, miért? Tipp: a kis sütőtökök sokkal drágábbak a nagyoknál, valószínűleg azért, mert egy bushelbe jóval több fér belőlük, mint egy nagy, belül üreges, pitéhez való sütőtökből, amely sok üres helyet foglal el.

## Vizualizációs stratégiák

Az adattudós egyik feladata az általa vizsgált adatok minőségének és jellegének bemutatása. Ehhez gyakran érdekes vizualizációkat, ábrákat, grafikonokat és diagramokat készítenek, amelyek az adatok különböző aspektusait mutatják be. Így szemléletesen jeleníthetnek meg olyan összefüggéseket és hiányosságokat, amelyeket másként nehéz lenne feltárni.

[![Gépi tanulás kezdőknek – Adatok vizualizálása Matplotlib segítségével](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Kattints a fenti képre, ha rövid videóban szeretnéd végigkövetni az adatok vizualizálását ehhez a leckéhez.

A vizualizációk abban is segíthetnek, hogy meghatározd az adatokhoz leginkább megfelelő gépi tanulási technikát. Például egy egyenes vonalat követőnek tűnő pontdiagram arra utal, hogy az adatok alkalmasak lehetnek egy lineáris regressziós feladatra.

A Jupyter-notebookokban jól használható adatvizualizációs könyvtár például a [Matplotlib](https://matplotlib.org/) (amellyel az előző leckében is találkoztál).

> Az adatvizualizációban további gyakorlatot szerezhetsz [ezekben az oktatóanyagokban](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Gyakorlat – kísérletezés a Matplotlibbel

Próbálj néhány alapvető ábrát készíteni az imént létrehozott új adatkeret megjelenítéséhez. Mit mutatna egy egyszerű vonaldiagram?

1. Importáld a Matplotlibet a fájl elején, a Pandas importálása alá:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Futtasd újra a teljes notebookot az adatok frissítéséhez.
1. A notebook alján adj hozzá egy cellát, amely dobozdiagramként ábrázolja az adatokat:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Szórásdiagram, amely az ár és a hónap kapcsolatát mutatja](../../../../translated_images/hu/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Tedd hasznossá

Ahhoz, hogy a diagramok hasznos adatokat jelenítsenek meg, általában valamilyen módon csoportosítani kell az adatokat. Készítsünk egy olyan ábrát, amelynek y tengelyén a hónapok szerepelnek, és amely az adatok eloszlását mutatja.

1. Adj hozzá egy cellát csoportosított oszlopdiagram készítéséhez:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Oszlopdiagram, amely az ár és a hónap kapcsolatát mutatja](../../../../translated_images/hu/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Gyakorlat – kísérletezés a Seabornnal

A Matplotlib hatékony eszköz, de egy igényes diagram létrehozásához sok kódra lehet szükség. [A Seaborn](https://seaborn.pydata.org/) egy olyan könyvtár, amely a _Matplotlibre épül,_ és statisztikai adatvizualizációra készült. Közvetlenül együttműködik a Pandas-adatkeretekkel, tetszetős alapértelmezett stílusokat alkalmaz, és jóval kevesebb kóddal teszi lehetővé informatív ábrák készítését. Mivel a Seaborn Matplotlib-objektumokat ad vissza, a Matplotlibről már megszerzett tudásodat továbbra is felhasználhatod az eredmény finomhangolásához.

> Ha még nincs telepítve a Seaborn, telepítsd a `pip install seaborn`.

1. Importáld a Seabornt a notebook elején, a többi importálás alá. Hagyományosan így importáljuk: `sns`:

    ```python
    import seaborn as sns
    ```

### Szórásdiagramok az összefüggések bemutatásához

A modellépítés előtti adatfeltárás fontos része az _összefüggések_ keresése a változók között. A [szórásdiagram](https://en.wikipedia.org/wiki/Scatter_plot) az egyik legjobb eszköz erre: ha úgy tűnik, hogy a pontok egy egyenest követnek, akkor a két változó korrelálhat, ami jó jel arra nézve, hogy működhet egy lineáris regressziós modell.

1. Készítsd el újra a korábbi, ár és hónap kapcsolatát bemutató szórásdiagramot, ezúttal a Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relációs ábrázoló)függvényével, amely közvetlenül az adatkeret oszlopaival dolgozik:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Seaborn-szórásdiagram, amely az ár és a hónap kapcsolatát mutatja](../../../../translated_images/hu/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Vonaldiagramra válthatsz, ha átadod a `kind="line"`értéket. A Seaborn még egy árnyékolt sávot is rajzol, amely a vonal körüli konfidenciaintervallumot mutatja:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Seaborn-vonaldiagram, amely az ár és a hónap kapcsolatát mutatja](../../../../translated_images/hu/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Oszlopdiagramok az eloszlások bemutatására

Korábban kézzel csoportosítottad az adatokat, hogy Matplotlib segítségével oszlopdiagramot készíts. A Seaborn [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorikus diagramja) elvégzi helyetted a csoportosítást és az aggregálást. Alapértelmezés szerint `kind="bar"` az egyes kategóriák átlagát jeleníti meg, valamint egy fekete vonallal a konfidenciaintervallumot.

1. Készíts oszlopdiagramot a havi átlagárakról:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Seaborn-oszlopdiagram, amely a havi árak eloszlását mutatja](../../../../translated_images/hu/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Hőtérképek a korrelációk bemutatására

A szórásdiagramok egyszerre két változót hasonlítanak össze. Ha több numerikus oszlopod van, egy [hőtérkép](https://en.wikipedia.org/wiki/Heat_map) lehetővé teszi a kapcsolat erősségének megtekintését _minden_ oszloppár esetén egyszerre. Ez gyakori módszer annak felismerésére, hogy mely jellemzők korrelálnak leginkább, mielőtt kiválasztanád, melyeket adj be egy modellnek (és ugyanezt a diagramtípust használják később a klasszifikációs feladatok konfúziós mátrixainak megjelenítésére).

1. Készíts korrelációs mátrixot Pandas segítségével, majd rajzold meg a Seaborn [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Az `annot=True` beállítás minden cellában feltünteti a korrelációs értéket:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Seaborn-hőtérkép, amely a numerikus oszlopok közötti korrelációkat mutatja](../../../../translated_images/hu/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib vagy Seaborn?

Mindkét könyvtárat érdemes ismerni:

- **Matplotlib** részletes irányítást biztosít a diagram minden eleme felett, és ez az alapja, amelyre szinte minden más Python-ábrázolókönyvtár épül.
- **Seaborn** magasabb szintű függvényeket és esztétikus alapértelmezett beállításokat kínál statisztikai diagramokhoz, közvetlenül adatkeretekkel dolgozik, és gyakran gyorsabb a feltáró adatelemzéshez.

Gyakori munkamenet, hogy az adatok gyors feltárásához a Seabornhoz nyúlsz, majd a Matplotlib használatára váltasz, ha a részleteket szeretnéd testre szabni.

---

## 🚀Kihívás

Fedezd fel a Matplotlib és a Seaborn által kínált különféle vizualizációkat. Mely típusok a legalkalmasabbak a regressziós feladatokhoz?

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Áttekintés és önálló tanulás

Tekintsd meg az adatok vizualizálásának számos módját. Készíts listát az elérhető különféle könyvtárakról, és jegyezd fel, hogy melyek a legalkalmasabbak az egyes feladattípusokhoz, például a 2D-s vagy a 3D-s vizualizációhoz. Mire jutottál?

## Feladat

[A vizualizáció felfedezése](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->