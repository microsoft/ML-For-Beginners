# Bevezetés az idősorok előrejelzésébe

![Az idősorok összefoglalása jegyzetrajzon](../../../../translated_images/hu/ml-timeseries.fb98d25f1013fc0c.webp)

> Jegyzetrajz készítője: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Ebben és a következő leckében egy kicsit megismerkedhetsz az idősorok előrejelzésével, amely az ML-szakemberek eszköztárának érdekes és értékes, ám más témáknál kevésbé ismert része. Az idősorok előrejelzése afféle „varázsgömb”: egy változó – például egy ár – korábbi alakulása alapján megjósolhatod annak jövőbeli várható értékét.

[![Bevezetés az idősorok előrejelzésébe](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Az idősorok előrejelzéséről szóló videó megtekintéséhez kattints a fenti képre

## [Előadás előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Ez egy hasznos és érdekes terület, amely valódi üzleti értéket képvisel, hiszen közvetlenül alkalmazható az árazással, a készletekkel és az ellátási lánccal kapcsolatos problémákra. Bár a mélytanulási módszereket is elkezdték használni a jövőbeli teljesítmény pontosabb előrejelzéséhez szükséges összefüggések feltárására, az idősorok előrejelzését továbbra is nagymértékben a klasszikus ML-technikák alakítják.

> A Penn State hasznos idősor-tananyaga [itt](https://online.stat.psu.edu/stat510/Lesson01)

## Bevezetés

Tegyük fel, hogy intelligens parkolóórák egy sorát üzemelteted, amelyek adatokat szolgáltatnak arról, hogy az idő múlásával milyen gyakran és mennyi ideig használják őket.

> Mi lenne, ha a parkolóóra korábbi működése alapján, a kereslet és kínálat törvényeinek megfelelően meg tudnád jósolni a jövőbeli értékét?

Kihívást jelenthet annak pontos előrejelzése, hogy mikor kell cselekedni a célod elérése érdekében; erre megoldást kínálhat az idősorok előrejelzése. Nem örülnének az emberek, ha forgalmas időszakokban többet kellene fizetniük, amikor parkolóhelyet keresnek, de így biztosan bevételt lehetne teremteni az utcák takarítására!

Nézzünk meg néhány idősor-algoritmustípust, és kezdjünk el egy jegyzetfüzetet, amelyben megtisztítunk és előkészítünk néhány adatot. Az elemzendő adatok a GEFCom2014 előrejelzési versenyből származnak. A 2012 és 2014 közötti időszak három évének óránkénti villamosenergia-terhelési és hőmérsékleti értékeit tartalmazzák. A villamosenergia-terhelés és a hőmérséklet múltbeli mintázatai alapján előre jelezheted a villamosenergia-terhelés jövőbeli értékeit.

Ebben a leckében az előzményadatokat fogod ábrázolni, nem pedig előrejelzést készíteni. Egy egyszerű, egy órával előretekintő előrejelzéshez az aktuális óra terhelési értékét használhatnád a következő óra értékének becslésére. Ez egy **kiindulási alap**: : egyszerű előrejelzés, amelyhez egy modell eredményeit hasonlíthatjuk.

## Néhány fogalom

Az „idősor” kifejezéssel találkozva fontos tisztában lenned azzal, hogy többféle összefüggésben is használják.

🎓 **Idősor**

A matematikában „az idősor időrendben indexelt adatpontok sorozata (vagy időrendben felsorolt, illetve grafikonon ábrázolt adatokból áll) . Leggyakrabban egymást követő, egyenlő időközönkénti időpontokban felvett adatok sorozatát jelenti.” Idősor például a [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series)napi záróértéke. Az idősorgrafikonok és a statisztikai modellezés gyakran használatosak a jelfeldolgozásban, az időjárás-előrejelzésben, a földrengések előrejelzésében és más olyan területeken, ahol az események időben következnek be, és az adatpontok időrendben ábrázolhatók.

🎓 **Idősorelemzés**

Az idősorelemzés a fent említett idősoradatok elemzését jelenti. Az idősoradatok többféle formát ölthetnek, ideértve a „megszakított idősorokat” is, amelyek egy megszakító esemény előtt és után tárják fel az idősor alakulásának mintázatait. Az idősorhoz szükséges elemzés típusa az adatok jellegétől függ. Maga az idősoradat számok vagy karakterek sorozata is lehet.

Az elemzéshez különféle módszerek használhatók, többek között frekvenciatartománybeli és időtartománybeli, lineáris és nemlineáris módszerek. [Tudj meg többet](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) az ilyen típusú adatok elemzésének számos módjáról.

🎓 **Idősor-előrejelzés**

Az idősorok előrejelzése olyan modell használata, amely a korábban gyűjtött adatok múltbeli mintázatai alapján jósolja meg a jövőbeli értékeket. Bár az idősoradatok vizsgálatához regressziós modellek is használhatók, ahol az ábrán az időindexek szerepelnek x változóként, az ilyen adatokat célszerű speciális modellekkel elemezni.

Az idősoradatok rendezett megfigyelések listáját alkotják, eltérően a lineáris regresszióval elemezhető adatoktól. A leggyakoribb modell az ARIMA, amely az „Autoregressive Integrated Moving Average” rövidítése.

[Az ARIMA-modellek](https://online.stat.psu.edu/stat510/Lesson01) „az idősor aktuális értékét a korábbi értékekhez és a múltbeli előrejelzési hibákhoz kapcsolják”. Az időtartománybeli adatok elemzésére a legalkalmasabbak, mivel az adatok időrendbe vannak rendezve.

> Többféle ARIMA-modell létezik, ezekről [itt](https://people.duke.edu/~rnau/411arim.htm) olvashatsz, és a következő leckében is szó lesz róluk.

A következő leckében ARIMA-modellt készítesz az [Egyváltozós idősor](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm)adathalmazával, amely egyetlen, idővel változó értékű változóra összpontosít. Ilyen adatokra példa [ez az adathalmaz](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , amely a Mauna Loa Obszervatóriumban mért havi CO2-koncentrációt rögzíti:

|  CO2   | ÉvHónap | Év  | Hónap |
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

✅ Azonosítsd az adathalmazban az idővel változó változót

## Az idősoradatok figyelembe veendő jellemzői

Az idősoradatokat vizsgálva észreveheted, hogy [bizonyos jellemzőkkel](https://online.stat.psu.edu/stat510/Lesson01) rendelkeznek, amelyeket figyelembe kell venned és kezelned kell a mintázataik jobb megértéséhez. Ha az idősoradatokra elemzendő „jelként” tekintesz, ezeket a jellemzőket „zajnak” tekintheted. Ezt a „zajt” gyakran csökkenteni kell: statisztikai módszerekkel ellensúlyozhatod e jellemzők egy részét.

Íme néhány fogalom, amelyet érdemes ismerned az idősorok kezeléséhez:

🎓 **Trendek**

A trendek az időbeli, mérhető növekedést és csökkenést jelentik. [További információ](https://machinelearningmastery.com/time-series-trends-in-python). Az idősorok esetében arról van szó, hogyan használhatod fel a trendeket, és szükség esetén hogyan távolíthatod el őket az idősorból.

🎓 **[Szezonalitás](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

A szezonalitás periodikus ingadozásokat jelent, például az ünnepi időszakokban tapasztalható forgalomnövekedést, amely hatással lehet az értékesítésre. [Nézd meg](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) hogyan jelenítik meg a különböző ábratípusok az adatok szezonalitását.

🎓 **Kiugró értékek**

A kiugró értékek jelentősen eltérnek az adatok szokásos szóródásától.

🎓 **Hosszú távú ciklus**

A szezonalitástól függetlenül az adatok hosszú távú ciklust is mutathatnak, például egy egy évnél tovább tartó gazdasági visszaesést.

🎓 **Állandó variancia**

Egyes adatok idővel állandó ingadozást mutatnak, például a nappali és éjszakai energiafogyasztás.

🎓 **Hirtelen változások**

Az adatok hirtelen változást mutathatnak, amely további elemzést igényelhet. Például a COVID miatt bekövetkezett hirtelen vállalkozásbezárások változásokat okoztak az adatokban.

✅ Íme egy [idősorpélda-ábra](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) , amely néhány évnyi napi, játékbeli pénznemben mért költést mutat. Felismered az adatokban a fent felsorolt jellemzők valamelyikét?

![Játékbeli pénznem költése](../../../../translated_images/hu/currency.e7429812bfc8c608.webp)

## Gyakorlat – ismerkedés az energiafogyasztási adatokkal

Keressünk mintázatokat a korábbi energiafogyasztásban, amelyek segíthetnek megjósolni a jövőbeli fogyasztást.

> Az ebben a példában szereplő adatok a GEFCom2014 előrejelzési versenyből származnak. A 2012 és 2014 közötti időszak három évének óránkénti villamosenergia-terhelési és hőmérsékleti értékeit tartalmazzák.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli és Rob J. Hyndman: „Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, 32. kötet, 3. szám, 896–913. o., 2016. július–szeptember.

1. A `working` lecke _notebook.ipynb_ fájlt. Kezdd az adatok betöltését és megjelenítését segítő könyvtárak hozzáadásával

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Megjegyzés: a mellékelt `common` mappa fájljait használod; ezek beállítják a környezetedet, és gondoskodnak az adatok letöltéséről.

2. Ezután adatkeretként vizsgáld meg az adatokat a(z) `load_data()` és `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Láthatod, hogy két oszlop tartalmazza a dátumot és a terhelést:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Most ábrázold az adatokat a(z) `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![energiaábra](../../../../translated_images/hu/energy-plot.5fdac3f397a910bc.webp)

4. Most ábrázold 2014 júliusának első hetét úgy, hogy bemenetként megadod a(z) `energy` a(z) `[from date]: [to date]` mintában:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![július](../../../../translated_images/hu/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

A következő leckében ARIMA-modellt készítesz az előrejelzésekhez.

---

## 🚀 Kihívás

Készíts listát azokról az iparágakról és kutatási területekről, amelyek szerinted hasznot húzhatnak az idősorok előrejelzéséből. Eszedbe jut olyan művészeti alkalmazás, ahol használhatók ezek a módszerek? És az ökonometria, az ökológia, a kiskereskedelem, az ipar vagy a pénzügyek területén? Hol máshol?

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Ismétlés és önálló tanulás

Bár ebben a leckében nem foglalkozunk velük, az idősorok előrejelzésének klasszikus módszereit néha neurális hálózatokkal egészítik ki. Bővebben olvashatsz róluk [ebben a cikkben](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Feladat

[További idősorok ábrázolása](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->