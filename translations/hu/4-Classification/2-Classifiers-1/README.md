# Konyhák osztályozása 1

Ebben a leckében az előző leckéből elmentett, tiszta, kiegyensúlyozatlan, konyhákról szóló adathalmazt fogod használni.

Ezt az adathalmazt különféle klasszifikátorokkal fogod használni, hogy _az összetevők egy csoportja alapján megjósolj egy adott nemzeti konyhát_. Közben többet megtudhatsz arról, hogyan használhatók az algoritmusok osztályozási feladatokra.

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Előkészületek

Feltételezve, hogy elvégezted a [1. leckét](../1-Introduction/README.md), győződj meg arról, hogy egy _megtisztított_cuisines.csv_ fájl létezik a gyökér `/data` mappában ehhez a négy leckéhez.

## Gyakorlat – nemzeti konyha megjóslása

1. A lecke _notebook.ipynb_ mappájában importáld a fájlt a Pandas könyvtárral együtt:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Az adatok így néznek ki:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Most importálj még néhány könyvtárat:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Oszd két adatkeretre az X és y koordinátákat a tanításhoz. `cuisine` lehet a címkék adatkerete:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Így fog kinézni:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Távolítsd el azt az `Unnamed: 0` oszlopot és a `cuisine` oszlopot, és nevezd el `drop()`néven. A többi adatot mentsd el tanítható jellemzőként:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    A jellemzőid így néznek ki:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Most már készen állsz a modell betanítására!

## A klasszifikátor kiválasztása

Most, hogy az adataid tiszták és készen állnak a tanításra, el kell döntened, melyik algoritmust használd a feladathoz. 

A Scikit-learn a klasszifikációt a felügyelt tanulás kategóriájába sorolja, és ebben a kategóriában számos osztályozási módszert találsz. [A választék](https://scikit-learn.org/stable/supervised_learning.html) elsőre meglehetősen zavarba ejtő. Az alábbi módszerek mind tartalmaznak osztályozási technikákat:

- Lineáris modellek
- Támaszvektor-gépek
- Sztochasztikus gradienscsökkentés
- Legközelebbi szomszédok
- Gauss-folyamatok
- Döntési fák
- Együttes módszerek (szavazó klasszifikátor)
- Többosztályos és többkimenetű algoritmusok (többosztályos és többcímkés osztályozás, többosztályos-többkimenetű osztályozás)

> Használhatsz továbbá [neurális hálózatokat az adatok osztályozására](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), de ez kívül esik ennek a leckének a témáján.

### Melyik klasszifikátort válasszuk?

Tehát melyik klasszifikátort válaszd? Gyakran jó megoldás több kipróbálása, majd a jó eredményt adó kiválasztása. A Scikit-learn egy [egymás melletti összehasonlítást](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) kínál egy létrehozott adathalmazon: összehasonlítja a KNeighbors, az SVC két változatát, a GaussianProcessClassifier, a DecisionTreeClassifier, a RandomForestClassifier, az MLPClassifier, az AdaBoostClassifier, a GaussianNB és a QuadraticDiscrinationAnalysis teljesítményét, az eredményeket pedig vizuálisan is megjeleníti: 

![klasszifikátorok összehasonlítása](../../../../translated_images/hu/comparison.edfab56193a85e7f.webp)
> A Scikit-learn dokumentációja alapján készített ábrák

> Az AutoML ezt a problémát egyszerűen megoldja azzal, hogy a felhőben lefuttatja ezeket az összehasonlításokat, így kiválaszthatod az adataidhoz legjobb algoritmust. Próbáld ki [itt](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Jobb megközelítés

A találgatásnál azonban jobb megoldás követni az ezen a letölthető dokumentumon szereplő ötleteket: [ML-puskát](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Ebből megtudhatjuk, hogy többosztályos problémánk esetén néhány lehetőség közül választhatunk:

![puskázó lap többosztályos problémákhoz](../../../../translated_images/hu/cheatsheet.07a475ea444d2223.webp)
> A Microsoft algoritmus-puskázó lapjának egy része a többosztályos osztályozási lehetőségekről

✅ Töltsd le ezt a puskázó lapot, nyomtasd ki, és tedd ki a faladra!

### Gondolatmenet

Nézzük meg, hogy a megadott korlátozások alapján végig tudjuk-e gondolni a különböző megközelítéseket:

- **A neurális hálózatok túl nagy erőforrásigényűek**. A tiszta, de kis méretű adathalmazunkat és azt figyelembe véve, hogy a tanítást helyben, notebookokban futtatjuk, a neurális hálózatok túl nagy erőforrásigényűek ehhez a feladathoz.
- **A kétosztályos klasszifikátorhoz többosztályos stratégia szükséges**. Használhatjuk az egyet-a-többi-ellen módszert, hogy minden egyes konyhához egy bináris klasszifikátort tanítsunk a többi konyhával szemben.
- **A döntési fa vagy a logisztikus regresszió működhet**. Működhet egy döntési fa vagy a többosztályos adatokra alkalmazott logisztikus regresszió. 
- **A többosztályos, megerősített döntési fák más problémát oldanak meg**. A többosztályos, megerősített döntési fa leginkább nemparaméteres feladatokhoz alkalmas, például rangsorok létrehozásához tervezett feladatokhoz, ezért számunkra nem hasznos.

### A Scikit-learn használata 

Az adataink elemzéséhez a Scikit-learnt fogjuk használni. A Scikit-learnben azonban többféleképpen is végezhetünk logisztikus regressziót. Nézd meg a [megadható paramétereket](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Ki kell választanunk egy többosztályos stratégiát és egy `solver` paramétert, amikor a Scikit-learnnel logisztikus regressziót végeztetünk. A solver határozza meg, hogy melyik algoritmus illeszti a modellt. A `multi_class` paraméter a Scikit-learn 1.5-ben elavulttá vált, majd eltávolították, ezért a `OneVsRestClassifier` paramétert használjuk az egyet-a-többi-ellen stratégia kifejezett kiválasztására.

A dokumentáció szerint többosztályos esetben a tanítóalgoritmus:

- **Az egyet-a-többi-ellen (OvR) sémát használja,** ha a `LogisticRegression` be van csomagolva ebbe: [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Ez osztályonként egy bináris klasszifikátort tanít, és lehetővé teszi a `liblinear` solver használatát, amely csak bináris osztályozást támogat.
- **A multinomiális keresztentrópia-veszteséget használja,** ha a `LogisticRegression` közvetlenül olyan solverrel használjuk, amely támogatja a többosztályos osztályozást, például a `lbfgs`, `sag`, `saga`vagy a `newton-cg`.

> 🎓 Az itt szereplő „scheme” lehet „ovr” ((egyet-a-többi-ellen)) vagy „multinomial”. Mivel a logisztikus regressziót valójában bináris osztályozás támogatására tervezték, ezek a sémák segítenek abban, hogy jobban kezelje a többosztályos osztályozási feladatokat. [forrás](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 A „solver” meghatározása: „az optimalizálási feladatban használandó algoritmus”. [forrás](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

A Scikit-learn ezt a táblázatot kínálja annak bemutatására, hogyan kezelik a solverek a különböző adatszerkezetek által támasztott kihívásokat:

![solverek](../../../../translated_images/hu/solvers.5fc648618529e627.webp)

## Gyakorlat – az adatok felosztása

Az első tanítási próbához a logisztikus regresszióra összpontosíthatunk, mivel az előző leckében nemrég tanultál róla.
Oszd fel az adatokat tanító- és tesztcsoportokra a következő meghívásával: `train_test_split()`, megőrizve az osztályok arányát a `stratify`segítségével. Ezután csak a tanítóadatokra alkalmazd a SMOTE-ot:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Soha ne mintavételezd újra a teszthalmazt: csak eredeti recepteket és azok természetes osztályeloszlását tartalmazhatja. Ha a felosztás előtt alkalmazod a SMOTE-ot, információ szivárog a tanító- és a teszthalmaz között, ami felfelé torzíthatja az értékelési pontszámokat.

## Gyakorlat – logisztikus regresszió alkalmazása

Mivel többosztályos esettel dolgozol, ki kell választanod, hogy milyen _sémát_ használj, és milyen _solvert_ állíts be. Csomagold a LogisticRegressiont OneVsRestClassifierbe, és a **liblinear** solvert használd a tanításhoz.

1. Hozz létre egy egyet-a-többi-ellen logisztikus regressziót, a solvert pedig állítsd erre: `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Próbálj ki egy másik solvert, például a `lbfgs`értéket, amelyet gyakran alapértelmezettként állítanak be

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. A modellt működés közben is megtekintheted, ha kipróbálod az adatok egy sorával (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Az eredmény kiírása:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Próbálj ki egy másik sorszámot, és ellenőrizd az eredményt

1. Ha mélyebbre szeretnél ásni, ellenőrizheted ennek az előrejelzésnek a pontosságát:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Az eredmény kiírása – a modell szerint a koreai konyha a legvalószínűbb, jó valószínűséggel:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Részletesebb képet kaphatsz, ha kiíratod a klasszifikációs jelentést, ahogyan a regressziós leckékben is tetted:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precizitás | felidézés | F1-mérték | elemszám |
    | ------------ | --------- | ------ | -------- | ------- |
    | kínai      | 0.72      | 0.71   | 0.72     | 133     |
    | indiai       | 0.92      | 0.95   | 0.94     | 179     |
    | japán     | 0.62      | 0.68   | 0.65     | 96      |
    | koreai       | 0.85      | 0.77   | 0.81     | 240     |
    | thai         | 0.70      | 0.77   | 0.73     | 87      |
    | pontosság     |           |        | 0.79     | 735     |
    | makroátlag    | 0.76      | 0.78   | 0.77     | 735     |
    | súlyozott átlag | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Kihívás

Ebben a leckében a megtisztított adataidat használtad egy olyan gépi tanulási modell felépítéséhez, amely az összetevők listája alapján képes megjósolni egy nemzeti konyhát. Szánj időt a Scikit-learn által az adatok osztályozásához kínált számos lehetőség áttekintésére. Járj utána alaposabban a „solver” fogalmának, hogy megértsd, mi történik a háttérben.

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Áttekintés és önálló tanulás

Merülj el egy kicsit jobban a logisztikus regresszió matematikai hátterében [ebben a leckében](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Feladat 

[Tanulmányozd a solvereket](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->