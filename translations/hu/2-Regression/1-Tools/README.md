# Kezdő lépések a Pythonnal és a Scikit-learnnel regressziós modellek készítéséhez

![A regressziók összefoglalása jegyzetrajzon](../../../../translated_images/hu/ml-regression.4e4f70e3b3ed446e.webp)

> A jegyzetrajz készítője: [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Ez a lecke R-ben is elérhető!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Bevezetés

Ebben a négy leckében megtudhatja, hogyan készíthet regressziós modelleket. Rövidesen megbeszéljük, mire valók. Mielőtt azonban bármihez hozzáfogna, győződjön meg róla, hogy a folyamat megkezdéséhez minden szükséges eszköz a rendelkezésére áll!

Ebben a leckében megtanulja, hogyan:

- Állítsa be számítógépét a helyi gépi tanulási feladatokhoz.
- Dolgozzon Jupyter-jegyzetfüzetekkel.
- Használja a Scikit-learnt, beleértve annak telepítését is.
- Fedezze fel a lineáris regressziót egy gyakorlati feladaton keresztül.

## Telepítés és beállítás

[![Gépi tanulás kezdőknek – Állítsa be az eszközeit, hogy készen álljanak gépi tanulási modellek készítésére](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 A számítógép gépi tanuláshoz való beállítását bemutató rövid videóért kattintson a fenti képre.

1. **A Python telepítése**. Győződjön meg arról, hogy a [Python](https://www.python.org/downloads/) telepítve van a számítógépén. A Pythont számos adattudományi és gépi tanulási feladathoz fogja használni. A legtöbb számítógépen már telepítve van a Python. Vannak hasznos [Python-kódolási csomagok](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) is, amelyek megkönnyítik a beállítást egyes felhasználók számára.

   A Python egyes felhasználási módjaihoz azonban a szoftver egyik verziójára van szükség, másokhoz pedig egy másikra. Emiatt érdemes [virtuális környezetben](https://docs.python.org/3/library/venv.html).

2. **telepíteni a Visual Studio Code-ot**. Győződjön meg róla, hogy a Visual Studio Code telepítve van a számítógépén. Kövesse ezeket az útmutatásokat a [Visual Studio Code telepítéséhez](https://code.visualstudio.com/) az alapvető telepítéshez. Ebben a kurzusban a Pythont a Visual Studio Code-ban fogja használni, ezért érdemes felfrissítenie, hogyan kell [beállítani a Visual Studio Code-ot](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) Python-fejlesztéshez.

   > Ismerkedjen meg a Pythonnal ezen gyűjtemény segítségével: [Tanulási modulok](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![A Python beállítása a Visual Studio Code-ban](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 A videó megtekintéséhez kattintson a fenti képre: Python használata a VS Code-ban.

3. **A Scikit-learn telepítése**, a következő útmutató [követésével](https://scikit-learn.org/stable/install.html). Mivel a Python 3 használatára van szüksége, virtuális környezet használata ajánlott. Megjegyzés: ha ezt a könyvtárat M1-es Macre telepíti, a fent hivatkozott oldalon külön útmutatást talál.

1. **A Jupyter Notebook telepítése**. Szüksége lesz a következőre: [telepítse a Jupyter-csomagot](https://pypi.org/project/jupyter/).

## A gépi tanuláshoz szükséges fejlesztői környezet

A következőt fogja használni: **jegyzetfüzeteket** a Python-kód fejlesztéséhez és gépi tanulási modellek készítéséhez. Ez a fájltípus az adattudósok gyakori eszköze, és a fájlnév utótagjáról vagy kiterjesztéséről ismerhető fel `.ipynb`.

A jegyzetfüzetek interaktív környezetet biztosítanak, amelyben a fejlesztő kódot írhat, megjegyzéseket fűzhet hozzá, és dokumentációt készíthet a kód köré. Ez kifejezetten hasznos kísérleti vagy kutatásorientált projektek esetén.

[![Gépi tanulás kezdőknek – A Jupyter-jegyzetfüzetek beállítása regressziós modellek készítésének megkezdéséhez](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 A gyakorlatot végigvezető rövid videóért kattintson a fenti képre.

### Gyakorlat – munka egy jegyzetfüzettel

Ebben a mappában találja a következő fájlt: _notebook.ipynb_.

1. Nyissa meg a _notebook.ipynb_ fájlt a Visual Studio Code-ban.

   Elindul egy Jupyter-kiszolgáló Python 3+-szal. A jegyzetfüzetben olyan részeket talál, amelyeket `run`, kódrészletek. Egy kódblokkot a lejátszás gombhoz hasonló ikon kiválasztásával futtathat.

1. Válassza ki a `md` ikont, adjon hozzá egy kis Markdown-szöveget, majd írja be a következő szöveget: **# Üdvözli a jegyzetfüzet**.

   Ezután adjon hozzá egy kis Python-kódot.

1. Írja be ezt: **print('hello notebook')** a kódblokkba.
1. Válassza ki a nyilat a kód futtatásához.

   Ezt a kiírt szöveget kell látnia:

    ```output
    hello notebook
    ```

![VS Code megnyitott jegyzetfüzettel](../../../../translated_images/hu/notebook.4a3ee31f396b8832.webp)

A jegyzetfüzet önálló dokumentálásához megjegyzésekkel tagolhatja a kódot.

✅ Gondolkodjon el egy percig azon, mennyire különbözik egy webfejlesztő munkakörnyezete egy adattudósétól.

## Kezdő lépések a Scikit-learnnel

Most, hogy a Python be van állítva a helyi környezetében, és már magabiztosan használja a Jupyter-jegyzetfüzeteket, ismerkedjünk meg ugyanilyen alaposan a Scikit-learnnel (ejtse úgy, hogy `sci` mint az `science`). A Scikit-learn egy [kiterjedt API-t](https://scikit-learn.org/stable/modules/classes.html#api-ref) biztosít a gépi tanulási feladatok elvégzéséhez.

A [weboldaluk](https://scikit-learn.org/stable/getting_started.html)szerint: „A Scikit-learn egy nyílt forráskódú gépi tanulási könyvtár, amely felügyelt és felügyelet nélküli tanulást is támogat. Emellett különféle eszközöket kínál a modellek illesztéséhez, az adatok előfeldolgozásához, a modellválasztáshoz és -értékeléshez, valamint számos más feladathoz.”

Ebben a kurzusban a Scikit-learnt és más eszközöket fog használni gépi tanulási modellek készítéséhez, hogy úgynevezett „hagyományos gépi tanulási” feladatokat végezzen. Szándékosan nem foglalkoztunk neurális hálózatokkal és mélytanulással, mivel ezekkel a hamarosan megjelenő „Mesterséges intelligencia kezdőknek” tananyag foglalkozik részletesebben.

A Scikit-learn megkönnyíti a modellek létrehozását és használatuk értékelését. Elsősorban numerikus adatokkal való munkára összpontosít, és számos előre elkészített adatkészletet kínál tanulási célokra. Emellett előre elkészített modelleket is tartalmaz, amelyeket a tanulók kipróbálhatnak. Fedezzük fel, hogyan lehet előre csomagolt adatokat betölteni, majd egy beépített becslővel létrehozni az első Scikit-learn-alapú gépi tanulási modellt néhány egyszerű adat felhasználásával.

## Gyakorlat – az első Scikit-learn-jegyzetfüzet

> Ezt az útmutatót a következő példa ihlette: [lineáris regressziós példa](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) a Scikit-learn weboldalán.


[![Gépi tanulás kezdőknek – Az első lineáris regressziós projekt Pythonban](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 A gyakorlatot végigvezető rövid videóért kattintson a fenti képre.

A leckéhez tartozó _notebook.ipynb_ fájlban törölje az összes cellát a „kuka” ikonra kattintva.

Ebben a részben egy, a Scikit-learnbe tanulási célból beépített, cukorbetegséggel kapcsolatos kis adatkészlettel fog dolgozni. Képzelje el, hogy egy cukorbetegek kezelésére szolgáló terápiát szeretne tesztelni. A gépi tanulási modellek segíthetnek annak meghatározásában, hogy a változók kombinációi alapján mely betegek reagálnának jobban a kezelésre. Még egy nagyon egyszerű regressziós modell is megmutathatja vizualizáláskor azokat a változók közötti összefüggéseket, amelyek segítenének az elméleti klinikai vizsgálatok megtervezésében.

✅ Sokféle regressziós módszer létezik, és hogy melyiket választja, az attól függ, milyen választ keres. Ha egy adott életkorú személy várható magasságát szeretné megjósolni, lineáris regressziót használna, mivel egy **numerikus értéket**. keres. Ha azt szeretné kideríteni, hogy egy adott ételtípus vegánnak tekinthető-e vagy sem, akkor **kategóriába sorolást** keres, ezért logisztikus regressziót használna. Később többet is megtud a logisztikus regresszióról. Gondolkodjon el azon, milyen kérdéseket tehet fel az adatokkal kapcsolatban, és melyik módszer lenne megfelelőbb ezek megválaszolására.

Kezdjünk hozzá a feladathoz.

### Könyvtárak importálása

Ehhez a feladathoz néhány könyvtárat fogunk importálni:

- **matplotlib**. Ez egy hasznos [grafikus eszköz,](https://matplotlib.org/) amelyet vonaldiagram készítéséhez fogunk használni.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) hasznos könyvtár a numerikus adatok Pythonban történő kezeléséhez.
- **sklearn**. Ez a [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) könyvtár.

Importáljon néhány könyvtárat a feladatok elvégzésének megkönnyítéséhez.

1. Adja hozzá az importálásokat a következő kód beírásával:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Fent importálja a következőt: `matplotlib`, `numpy` és ezt is importálja: `datasets`, `linear_model` valamint `model_selection` a következőtől `sklearn`. `model_selection` az adatok tanító- és teszthalmazokra osztására szolgál.

### A cukorbetegség-adatkészlet

A beépített [cukorbetegség-adatkészlet](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) 442, cukorbetegséggel kapcsolatos adatmintát tartalmaz 10 jellemzőváltozóval, amelyek közé tartozik többek között:

- age: életkor években
- bmi: testtömegindex
- bp: átlagos vérnyomás
- s1 tc: T-sejtek (a fehérvérsejtek egyik típusa)

✅ Ez az adatkészlet a „sex” fogalmát kutatási szempontból fontos jellemzőváltozóként tartalmazza a cukorbetegséggel kapcsolatban. Számos orvosi adatkészlet alkalmaz ilyen típusú bináris osztályozást. Gondolkodjon el azon, hogy az ehhez hasonló kategorizálás miként zárhatja ki a népesség bizonyos csoportjait a kezelésekből.

Most töltse be az X és az y adatokat.

> 🎓 Ne feledje, hogy ez felügyelt tanulás, ezért szükségünk van egy „y” nevű célváltozóra.

Egy új kódcellában töltse be a cukorbetegség-adatkészletet a következő meghívásával: `load_diabetes()`. A bemenet `return_X_y=True` azt jelzi, hogy `X` adatmátrix lesz, a `y` pedig a regressziós célérték.

1. Adjon hozzá néhány print parancsot az adatmátrix alakjának és az első elemének megjelenítéséhez:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Visszatérési értékként egy rendezett párt kap. A rendezett pár első két értékét a következő változókhoz rendeli: `X` és `y` megfelelően. Tudjon meg többet [a rendezett párokról](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Gondolkodjon el az adatok és a regressziós célváltozó közötti kapcsolaton. A lineáris regresszió az X jellemző és az y célváltozó közötti kapcsolatokat jósolja meg. Megtalálja a [célértéket](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) a cukorbetegség-adatkészlet dokumentációjában? Mit mutat be ez az adatkészlet a célérték ismeretében?

2. Ezután válassza ki az adatkészlet egy részét ábrázolás céljából: válassza ki az adatkészlet 3. oszlopát. Ehhez használhatja a `:` operátort az összes sor kiválasztásához, majd a 3. oszlopot a (2)index segítségével. Az adatokat 2D tömbbé is alakíthatja – ahogyan az ábrázoláshoz szükséges – a következő használatával: `reshape(n_rows, n_columns)`. Ha valamelyik paraméter értéke -1, a rendszer automatikusan kiszámítja a megfelelő dimenziót.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Bármikor kiírhatja az adatokat, hogy ellenőrizze az alakjukat.

3. Most, hogy az adatok készen állnak az ábrázolásra, megnézheti, segíthet-e egy gép logikus választóvonalat találni az adatkészlet számai között. Ehhez az adatokat (X) és a célértéket, vagyis (y) is fel kell osztania teszt- és tanítóhalmazokra. A Scikit-learn ezt egyszerűen lehetővé teszi: egy adott ponton feloszthatja az adatokat.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Most már készen áll a modell tanítására! Töltse be a lineáris regressziós modellt, majd tanítsa be az X és az y tanítóhalmazokkal a következő használatával: `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` a gépi tanulási könyvtárakban, például a TensorFlow-ban is gyakran használt függvény

5. Ezután készítsen előrejelzést a tesztadatok felhasználásával, a következő függvény segítségével: `predict()`. Ezzel rajzolhatja meg az adatcsoportok közötti vonalat.

    ```python
    y_pred = model.predict(X_test)
    ```

6. Most már ábrázolhatja az adatokat. A Matplotlib nagyon hasznos eszköz ehhez a feladathoz. Készítsen pontdiagramot az összes X és y tesztadatról, majd az előrejelzéssel rajzoljon egy vonalat a modell adatcsoportjai közötti legmegfelelőbb helyre.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![pontdiagram, amely a cukorbetegséggel kapcsolatos adatpontokat mutatja](../../../../translated_images/hu/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Gondolkodjon el azon, mi történik itt. Egy egyenes halad át sok apró adatpont között, de pontosan mit csinál? Látja, hogyan használhatja ezt az egyenest annak megjóslására, hogy egy új, korábban nem látott adatpont hová illeszkedne az ábra y tengelyéhez képest? Próbálja megfogalmazni, hogyan használható ez a modell a gyakorlatban.

Gratulálunk! Elkészítette első lineáris regressziós modelljét, előrejelzést készített vele, és ábrázolta azt.!

---
## 🚀Kihívás

Ábrázolja egy másik változót ebből az adatkészletből. Tipp: módosítsa ezt a sort: `X = X[:,2]`. Az adatkészlet célértéke alapján mit tudhat meg a cukorbetegség mint betegség előrehaladásáról?
## [Óra utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Áttekintés és önálló tanulás

Ebben az útmutatóban egyszerű lineáris regresszióval dolgozott, nem pedig egyváltozós vagy többváltozós lineáris regresszióval. Olvasson egy kicsit e módszerek különbségeiről, vagy tekintse meg [ezt a videót](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Olvass tovább a regresszió fogalmáról, és gondold át, milyen kérdésekre lehet választ adni ezzel a módszerrel. Kövesd ezt az [oktatóanyagot](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) hogy elmélyítsd a megértésedet.

## Feladat

[Egy másik adathalmaz](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->