# Kezdj bele a Python és a Scikit-learn használatába regressziós modellekhez

![A regressziók összefoglalója egy sketchnote-ban](../../../../translated_images/hu/ml-regression.4e4f70e3b3ed446e.webp)

> A sketchnote készítője: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Előadás előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Ez a lecke R-ben is elérhető!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Bevezetés

Ebben a négy leckében megtudhatod, hogyan építhetsz regressziós modelleket. Rövidesen arról is szó lesz, hogy mire valók. Mielőtt azonban bármihez hozzákezdenél, gondoskodj róla, hogy minden szükséges eszköz a rendelkezésedre álljon!

Ebben a leckében megtanulod, hogyan kell:

- Beállítani a számítógépedet helyi gépi tanulási feladatokhoz.
- Jupyter Notebookokkal dolgozni.
- Használni a Scikit-learnt, beleértve a telepítését is.
- Lineáris regressziót felfedezni egy gyakorlati feladaton keresztül.

## Telepítés és konfigurálás

[![Gépi tanulás kezdőknek – Készítsd elő az eszközeidet gépi tanulási modellek építéséhez](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Kattints a fenti képre, és nézd meg a rövid videót, amely végigvezet a számítógéped gépi tanuláshoz való beállításán.

1. **A Python telepítése**. Győződj meg arról, hogy a [Python](https://www.python.org/downloads/) telepítve van a számítógépeden. A Pythont számos adattudományi és gépi tanulási feladathoz fogod használni. A legtöbb számítógépen már telepítve van a Python. A telepítéshez kövesd a [Python-oktatóanyagot Visual Studio Code-hoz](https://code.visualstudio.com/docs/python/python-tutorial).

   Egyes Python-alkalmazások azonban a szoftver egyik verzióját igénylik, míg mások egy másikat. Ezért hasznos, ha egy [virtuális környezetben](https://docs.python.org/3/library/venv.html).

2. **A Visual Studio Code telepítése**. Győződj meg róla, hogy telepítve van a Visual Studio Code a számítógépeden. Az alapvető telepítéshez kövesd ezeket az utasításokat a [Visual Studio Code telepítéséhez](https://code.visualstudio.com/) . A tanfolyamon Pythont fogsz használni a Visual Studio Code-ban, ezért érdemes lehet megtanulnod, hogyan kell [Pythont használni a Visual Studio Code-ban](https://code.visualstudio.com/docs/python/python-tutorial).

   > Ismerkedj meg a Pythonnal ezen a gyűjteményen keresztül: [Tanulási modulok](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![A Python beállítása a Visual Studio Code-ban](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Kattints a fenti képre, és nézd meg a videót a Python VS Code-ban való használatáról.

3. **A Scikit-learn telepítése**, a következők szerint: [ezek az utasítások](https://scikit-learn.org/stable/install.html). Mivel a Python 3 használatáról kell gondoskodnod, virtuális környezet használata ajánlott. Megjegyzés: ha ezt a könyvtárat M1-es Macre telepíted, a fenti linken található oldalon külön útmutatót találsz.

1. **A Jupyter Notebook telepítése**. Ehhez szükséged lesz a [Jupyter-csomag telepítésére](https://pypi.org/project/jupyter/).

## Gépi tanulási fejlesztőkörnyezeted

A következőket fogod használni: **jegyzetfüzeteket** Python-kódod fejlesztéséhez és gépi tanulási modellek létrehozásához. Ez a fájltípus az adattudósok gyakori eszköze, és a fájlkiterjesztéséről ismerhető fel `.ipynb`.

A jegyzetfüzetek interaktív környezetet biztosítanak, ahol a fejlesztő kódolhat, megjegyzéseket fűzhet hozzá, és dokumentációt írhat a kód mellé. Ez különösen hasznos kísérleti vagy kutatásorientált projektek esetén.

[![Gépi tanulás kezdőknek – Jupyter Notebookok beállítása regressziós modellek építésének megkezdéséhez](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Kattints a fenti képre, és nézd meg a rövid videót, amely végigvezet ezen a gyakorlaton.

### Gyakorlat – munka egy jegyzetfüzettel

Ebben a mappában találod a következő fájlt: _notebook.ipynb_.

1. Nyisd meg a _notebook.ipynb_ fájlt a Visual Studio Code-ban.

   Elindul egy Jupyter-szerver Python 3 vagy újabb verzióval. A jegyzetfüzetben olyan cellákat találsz, amelyeket `run`kódrészletek. A kódcellákat a lejátszás gombhoz hasonló ikonra kattintva futtathatod.

1. Válaszd ki a `md` ikont, adj hozzá egy kis Markdown-szöveget, majd írd be a következő szöveget: **# Üdvözlünk a jegyzetfüzetedben**.

   Ezután adj hozzá egy kis Python-kódot.

1. Írd be ezt: **print('hello notebook')** a kódcellába.
1. Kattints a nyílra a kód futtatásához.

   A következő kiírt szöveget kell látnod:

    ```output
    hello notebook
    ```

![A VS Code-ban megnyitott jegyzetfüzet](../../../../translated_images/hu/notebook.4a3ee31f396b8832.webp)

A kódot megjegyzésekkel is kiegészítheted, így dokumentálhatod saját magad számára a jegyzetfüzetet.

✅ Gondold át egy percig, mennyire különbözik egy webfejlesztő munkakörnyezete egy adattudósétól.

## Kezdjük el használni a Scikit-learnt

Most, hogy beállítottad a Pythont a helyi környezetedben, és magabiztosan használod a Jupyter Notebookokat, ismerkedjünk meg alaposabban a Scikit-learnnel (ejtsd úgy, `sci` mint `science`). A Scikit-learn egy [átfogó API-t](https://scikit-learn.org/stable/modules/classes.html#api-ref) kínál a gépi tanulási feladatok elvégzéséhez.

A [weboldaluk](https://scikit-learn.org/stable/getting_started.html)szerint: „A Scikit-learn egy nyílt forráskódú gépi tanulási könyvtár, amely támogatja a felügyelt és a felügyelet nélküli tanulást. Emellett különféle eszközöket kínál a modellek illesztéséhez, az adatok előfeldolgozásához, a modellek kiválasztásához és értékeléséhez, valamint számos más célra.”

Ebben a tanfolyamban a Scikit-learnt és más eszközöket használsz majd gépi tanulási modellek létrehozására, az úgynevezett „hagyományos gépi tanulási” feladatok elvégzéséhez. Szándékosan nem foglalkoztunk neurális hálózatokkal és mélytanulással, mivel ezekről a hamarosan megjelenő „AI kezdőknek” tananyagunkban lesz szó.

A Scikit-learn megkönnyíti a modellek létrehozását és használatuk értékelését. Elsősorban numerikus adatok kezelésére összpontosít, és számos használatra kész adatkészletet tartalmaz tanulási segédanyagként. Emellett előre elkészített modelleket is kínál, amelyeket a tanulók kipróbálhatnak. Fedezzük fel, hogyan tölthetünk be előre csomagolt adatokat, és hogyan használhatunk egy beépített becslőt az első Scikit-learn gépi tanulási modell létrehozásához néhány egyszerű adattal.

## Gyakorlat – az első Scikit-learn-jegyzetfüzeted

> Ezt az oktatóanyagot a következő példa ihlette: [lineáris regressziós példa](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) a Scikit-learn weboldalán.


[![Gépi tanulás kezdőknek – Az első lineáris regressziós projekted Pythonban](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Kattints a fenti képre, és nézd meg a rövid videót, amely végigvezet ezen a gyakorlaton.

A leckéhez tartozó _notebook.ipynb_ fájlban töröld az összes cellát a „kuka” ikonra kattintva.

Ebben a részben egy, a Scikit-learnbe tanulási célból beépített, cukorbetegséggel kapcsolatos kis adatkészlettel fogsz dolgozni. Képzeld el, hogy egy cukorbetegeknek szánt kezelést szeretnél tesztelni. A gépi tanulási modellek segíthetnek meghatározni, hogy a változók kombinációi alapján mely betegek reagálnának jobban a kezelésre. Egy nagyon egyszerű regressziós modell vizualizálva akár olyan információkat is feltárhat a változókról, amelyek segítenének a klinikai vizsgálatok elméleti megtervezésében.

✅ Sokféle regressziós módszer létezik, és a választás attól függ, milyen választ keresel. Ha egy adott életkorú személy várható magasságát szeretnéd megjósolni, lineáris regressziót használnál, mivel egy **számértéket**. keresel. Ha azt szeretnéd megtudni, hogy egy ételtípus vegánnak tekinthető-e, akkor **kategóriához rendelésre** van szükséged, ezért logisztikus regressziót használnál. A logisztikus regresszióról később többet is megtudhatsz. Gondolj néhány kérdésre, amelyet feltehetsz az adatokkal kapcsolatban, és arra, hogy ezek közül melyik módszer lenne megfelelőbb.

Kezdjünk hozzá a feladathoz.

### Könyvtárak importálása

Ehhez a feladathoz importálunk néhány könyvtárat:

- **matplotlib**. Ez egy hasznos [grafikonrajzoló eszköz,](https://matplotlib.org/) amellyel vonaldiagramot készítünk.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) hasznos könyvtár a numerikus adatok kezeléséhez Pythonban.
- **sklearn**. Ez a [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) könyvtár.

Importálj néhány könyvtárat a feladatok elvégzéséhez.

1. Add hozzá az importokat a következő kód beírásával:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   A fenti kódban importálod a következőt: `matplotlib`, `numpy` és importálod a következőt: `datasets`, `linear_model` valamint a következőt: `model_selection` innen: `sklearn`. `model_selection` az adatok tanító- és teszthalmazra osztására szolgál.

### A cukorbetegség-adatkészlet

A beépített [cukorbetegség-adatkészlet](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 442 cukorbetegséggel kapcsolatos mintát tartalmaz, 10 jellemzőváltozóval. Ezek közé tartozik például:

- age: életkor években
- bmi: testtömegindex
- bp: átlagos vérnyomás
- s1 tc: T-sejtek (a fehérvérsejtek egyik típusa)

✅ Ez az adatkészlet a „nem” jellemzőváltozót is tartalmazza, amely fontos a cukorbetegséggel kapcsolatos kutatásban. Számos orvosi adatkészlet tartalmaz ilyen típusú bináris besorolást. Gondold át, hogyan zárhatják ki az ilyen kategorizálások a népesség egyes csoportjait a kezelésekből.

Most töltsd be az X és az y adatokat.

> 🎓 Ne feledd, ez felügyelt tanulás, ezért szükségünk van egy „y” nevű célváltozóra.

Egy új kódcellában a következő meghívásával töltsd be a cukorbetegség-adatkészletet: `load_diabetes()`. A bemenet `return_X_y=True` jelzi, hogy az `X` adatmátrix lesz, a `y` pedig a regressziós célváltozó.

1. Adj hozzá néhány print parancsot az adatmátrix méretének és első elemének megjelenítéséhez:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Válaszként egy tuple-t kapsz. A tuple első két értékét hozzárendeled a `X` és a `y` változóhoz. További információ [a tuple-ökről](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Gondold át az adatok és a regressziós célváltozó kapcsolatát. A lineáris regresszió az X jellemző és az y célváltozó közötti kapcsolatot jelzi előre. Meg tudod találni az adatkészlet [célváltozóját](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) a dokumentációban? Mit mutat be az adatkészlet a célváltozó ismeretében?

2. Ezután válaszd ki az adatkészlet egy részét ábrázolásra úgy, hogy kijelölöd az adatkészlet 3. oszlopát. Ehhez használhatod a `:` operátort az összes sor kijelölésére, majd a 3. oszlopot a (2)indexszel választhatod ki. Az adatokat kétdimenziós tömbbé is alakíthatod – ahogy az ábrázoláshoz szükséges – a `reshape(n_rows, n_columns)`segítségével. Ha az egyik paraméter értéke -1, a megfelelő dimenzió automatikusan kiszámításra kerül.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Bármikor kiírhatod az adatokat, hogy ellenőrizd az alakjukat.

3. Most, hogy az ábrázoláshoz szükséges adatok rendelkezésre állnak, megnézheted, hogy egy gép képes-e logikus választóvonalat találni az adatkészlet számai között. Ehhez mind az adatokat (X) mind a célváltozót, azaz a (y) változót fel kell osztanod teszt- és tanítóhalmazra. A Scikit-learn egyszerű módszert kínál erre: egy adott pontnál feloszthatod az adatokat.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Most már készen állsz a modell tanítására! Töltsd be a lineáris regressziós modellt, és tanítsd be az X és az y tanítóhalmazával a következő használatával: `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` olyan függvény, amellyel számos gépi tanulási könyvtárban, például a TensorFlow-ban is találkozhatsz

5. Ezután készíts előrejelzést a tesztadatok felhasználásával, a következő függvénnyel: `predict()`. Ezzel rajzoljuk meg az adatcsoportok közötti vonalat

    ```python
    y_pred = model.predict(X_test)
    ```

6. Most következik az adatok ábrázolása. A Matplotlib nagyon hasznos eszköz ehhez a feladathoz. Készíts szórásdiagramot az összes X- és y-tesztadatról, majd az előrejelzés segítségével húzz egy vonalat a legmegfelelőbb helyre, a modell adatcsoportjai közé.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![szórásdiagram a cukorbetegséggel kapcsolatos adatpontokról](../../../../translated_images/hu/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Gondold át, mi történik itt. Egy egyenes halad át sok apró adatponton, de pontosan mit csinál? Látod, hogyan használhatod ezt a vonalat annak előrejelzésére, hogy egy új, eddig nem látott adatpont hová illeszkedne az ábra y tengelyéhez viszonyítva? Próbáld meg szavakba önteni, mire használható ez a modell a gyakorlatban.

Gratulálunk! Elkészítetted az első lineáris regressziós modelledet, előrejelzést készítettél vele, majd ábrázoltad az eredményt!

---
## 🚀Kihívás

Ábrázolj egy másik változót ebből az adatkészletből. Tipp: módosítsd ezt a sort: `X = X[:,2]`. Mit tudsz meg az adatkészlet célváltozójából a cukorbetegség betegségként való előrehaladásáról?
## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Ismétlés és önálló tanulás

Ebben az oktatóanyagban egyszerű lineáris regresszióval dolgoztál, nem pedig egyváltozós vagy többszörös lineáris regresszióval. Olvass egy kicsit e módszerek közötti különbségekről, vagy nézd meg [ezt a videót](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Olvass tovább a regresszió fogalmáról, és gondold át, milyen kérdések válaszolhatók meg ezzel a technikával. Kövesd ezt a [útmutatót](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) hogy elmélyítsd a tudásodat.

## Feladat

[Egy másik adathalmaz](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->