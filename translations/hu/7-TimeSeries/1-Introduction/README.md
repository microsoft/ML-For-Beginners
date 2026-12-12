# Bevezetés az idősorok előrejelzésébe

![Az idősorok összefoglalása jegyzetrajzon](../../../../translated_images/hu/ml-timeseries.fb98d25f1013fc0c.webp)

> Jegyzetrajz készítője: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Ebben és a következő leckében egy kicsit megismerkedsz az idősorok előrejelzésével, amely a gépi tanulással foglalkozó szakemberek eszköztárának érdekes és értékes, ám a többi témánál kevésbé ismert része. Az idősorok előrejelzése olyan, mint egy „varázsgömb”: egy változó, például az ár korábbi alakulása alapján megjósolhatod annak jövőbeli várható értékét.

[![Bevezetés az idősorok előrejelzésébe](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Az idősorok előrejelzéséről szóló videó megtekintéséhez kattints a fenti képre

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Ez hasznos és érdekes terület, amely valódi üzleti értéket képvisel, mivel közvetlenül alkalmazható az árazással, a készletgazdálkodással és az ellátási lánccal kapcsolatos problémák megoldására. Bár a mélytanulási módszereket is elkezdték alkalmazni, hogy több információhoz jussanak a jövőbeli alakulás pontosabb előrejelzéséhez, az idősorok előrejelzésében továbbra is nagy szerepük van a klasszikus gépi tanulási módszereknek.

> A Penn State hasznos idősoros tananyaga [itt](https://online.stat.psu.edu/stat510/lesson/1)

## Bevezetés

Tegyük fel, hogy intelligens parkolóórák egy hálózatát üzemelteted, amelyek adatokat szolgáltatnak arról, hogy milyen gyakran és mennyi ideig használják őket.

> Mi lenne, ha az óra korábbi teljesítménye és a kereslet-kínálat törvényei alapján meg tudnád jósolni annak jövőbeli értékét?

Az idősorok előrejelzésével megoldható kihívás annak pontos megjóslása, hogy mikor kell lépned a célod elérése érdekében. Az emberek nem örülnének, ha a forgalmas időszakokban többet kellene fizetniük, miközben parkolóhelyet keresnek, de így biztosan bevételt lehetne szerezni az utcák takarítására!

Ismerjük meg az idősor-algoritmusok néhány típusát, és kezdjünk el egy jegyzetfüzetet az adatok tisztításához és előkészítéséhez. Az elemzendő adatokat a GEFCom2014 előrejelzési versenyből vettük. Három évnyi, 2012 és 2014 közötti óránkénti villamosenergia-terhelési és hőmérsékleti adatból állnak. A villamosenergia-terhelés és a hőmérséklet korábbi mintázatai alapján előre jelezheted a villamosenergia-terhelés jövőbeli értékeit.

Ebben a példában megtanulod, hogyan jelezhetsz előre egy időlépést, kizárólag a korábbi terhelési adatok felhasználásával. Mielőtt azonban belevágnál, érdemes megérteni, mi zajlik a háttérben.

## Néhány fogalom

Az „idősor” kifejezéssel találkozva fontos megérteni, hogy többféle összefüggésben is használják.

🎓 **Idősor**

A matematikában „az idősor idő szerint indexelt adatok sorozata, (vagyis időrendbe rendezett) pontok sorozata. Leggyakrabban egyenlő időközönként egymást követő időpontokban felvett értékek sorozata.” Ilyen idősor például a [Dow Jones ipari átlag](https://wikipedia.org/wiki/Time_series)napi záróértéke. Az idősoros diagramok és a statisztikai modellezés gyakran használatos a jelfeldolgozásban, az időjárás-előrejelzésben, a földrengések előrejelzésében és más olyan területeken, ahol az események időben történnek, és az adatpontok időbeli alakulása ábrázolható.

🎓 **Idősorelemzés**

Az idősorelemzés a fent említett idősoradatok elemzését jelenti. Az idősoradatok különböző formákat ölthetnek, ideértve a „megszakított idősorokat” is, amelyek egy megszakító esemény előtt és után észlelik az idősor alakulásának mintázatait. Az idősorhoz szükséges elemzés típusa az adatok természetétől függ. Maguk az idősoradatok számok vagy karakterek sorozatai is lehetnek.

Az elvégzendő elemzéshez számos módszer használható, többek között frekvencia- és időtartománybeli, lineáris és nemlineáris módszerek. [Tudj meg többet](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) az ilyen típusú adatok elemzésének számos módjáról.

🎓 **Idősorok előrejelzése**

Az idősorok előrejelzése olyan modell használatát jelenti, amely a korábban gyűjtött adatok múltbeli mintázatai alapján jósolja meg a jövőbeli értékeket. Bár az idősoradatok vizsgálatához regressziós modellek is használhatók, ha az ábrán az időindexeket x-változóként kezeljük, az ilyen adatokat a legjobb speciális modelltípusokkal elemezni.

Az idősoradatok rendezett megfigyelések listáját alkotják, ellentétben a lineáris regresszióval elemezhető adatokkal. A leggyakoribb módszer az ARIMA, amely az „Autoregressive Integrated Moving Average” (autoregresszív integrált mozgóátlag) rövidítése.

[Az ARIMA-modellek](https://online.stat.psu.edu/stat510/lesson/1/1.1) „a sorozat jelenlegi értékét a korábbi értékekhez és a korábbi előrejelzési hibákhoz kapcsolják”. Ezek a legalkalmasabbak az időtartománybeli adatok elemzésére, ahol az adatok időrendben vannak rendezve.

> Az ARIMA-modelleknek több típusa van; ezekről [itt](https://people.duke.edu/~rnau/411arim.htm) olvashatsz, és a következő leckében is szó lesz róluk.

A következő leckében ARIMA-modellt készítesz a [egyváltozós idősorok](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm)elemzésére, amely egyetlen, idővel változó értékű változóra összpontosít. Ilyen adatokra példa [ez az adatkészlet,](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) amely a Mauna Loa Obszervatóriumban mért havi CO2-koncentrációt rögzíti:

|  CO2   | YearMonth | Year  | Month |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Azonosítsd, melyik változik az idő múlásával ebben az adatkészletben

## Az idősoradatok figyelembe veendő jellemzői

Az idősoradatokat vizsgálva észreveheted, hogy vannak [bizonyos jellemzőik,](https://online.stat.psu.edu/stat510/lesson/1/1.1) amelyeket figyelembe kell venned és kezelned kell a mintázatok jobb megértéséhez. Ha az idősoradatokra elemezni kívánt „jelként” tekintesz, ezek a jellemzők „zajnak” tekinthetők. Ezt a „zajt” gyakran csökkentened kell: bizonyos statisztikai módszerekkel ellensúlyozhatod ezeket a jellemzőket.

Íme néhány fogalom, amelyet ismerned kell az idősorok kezeléséhez:

🎓 **Trendek**

A trendek az időbeli, mérhető növekedések és csökkenések. [Olvass tovább](https://machinelearningmastery.com/time-series-trends-in-python). Az idősorok esetében arról van szó, hogyan használhatod fel a trendeket, és szükség esetén hogyan távolíthatod el őket az idősorból.

🎓 **[Szezonalitás](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

A szezonalitás periodikus ingadozásokat jelent; ilyen például az ünnepi időszakokban tapasztalható forgalomnövekedés, amely hatással lehet az értékesítésre. [Nézd meg,](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) hogyan jelenítik meg a különböző diagramtípusok az adatok szezonalitását.

🎓 **Kiugró értékek**

A kiugró értékek messze esnek az adatok szokásos szóródási tartományától.

🎓 **Hosszú távú ciklus**

A szezonalitástól függetlenül az adatok hosszú távú ciklust is mutathatnak, például egy egy évnél tovább tartó gazdasági visszaesést.

🎓 **Állandó variancia**

Egyes adatok idővel állandó ingadozást mutatnak, például a nappali és éjszakai energiafogyasztás.

🎓 **Hirtelen változások**

Az adatok hirtelen változást is mutathatnak, amely további elemzést igényelhet. Például a COVID miatt hirtelen bezáró vállalkozások változásokat okoztak az adatokban.

✅ Íme egy [példa idősoros diagramra,](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) amely néhány évnyi napi játékon belüli pénzköltést mutat be. Felismered az adatokban a fent felsorolt jellemzők valamelyikét?

![Játékon belüli pénzköltés](../../../../translated_images/hu/currency.e7429812bfc8c608.webp)

## Gyakorlat – ismerkedés az energiafogyasztási adatokkal

Kezdjünk hozzá egy idősormodell létrehozásához, amely a korábbi fogyasztás alapján előre jelzi a jövőbeli energiafogyasztást.

> A példában szereplő adatok a GEFCom2014 előrejelzési versenyből származnak. Három évnyi, 2012 és 2014 közötti óránkénti villamosenergia-terhelési és hőmérsékleti adatból állnak.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli és Rob J. Hyndman: „Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, 32. évf., 3. szám, 896–913. o., 2016. július–szeptember.

1. A lecke `working` mappájában nyisd meg a _notebook.ipynb_ fájlt. Elsőként add hozzá azokat a könyvtárakat, amelyek segítenek az adatok betöltésében és megjelenítésében.

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Megjegyzés: a mellékelt `common` mappa fájljait használod, amelyek beállítják a környezetet, és gondoskodnak az adatok letöltéséről.

2. Ezután vizsgáld meg az adatokat adatkeretként, a `load_data()` meghívásával, majd a `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Láthatod, hogy két oszlop jelöli a dátumot és a terhelést:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Most ábrázold az adatokat a `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![energiaábra](../../../../translated_images/hu/energy-plot.5fdac3f397a910bc.webp)

4. Most ábrázold 2014 júliusának első hetét úgy, hogy bemenetként megadod a `energy` függvénynek a `[from date]: [to date]` mintát:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![július](../../../../translated_images/hu/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

A következő leckében ARIMA-modellt készítesz előrejelzések létrehozására.

---

## 🚀Kihívás

Készíts listát azokról az iparágakról és kutatási területekről, amelyeknek szerinted hasznára válna az idősorok előrejelzése. Eszedbe jut ilyen módszerek művészeti alkalmazása? Ökonometriai? Ökológiai? Kiskereskedelmi? Ipari? Pénzügyi? Milyen más területen?

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Áttekintés és önálló tanulás

Bár itt nem foglalkozunk velük, az idősorok előrejelzésének klasszikus módszereit néha neurális hálózatokkal egészítik ki. Bővebben [ebben a cikkben](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Feladat

[További idősorok ábrázolása](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->