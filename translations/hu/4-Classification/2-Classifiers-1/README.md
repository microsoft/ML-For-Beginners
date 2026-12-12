# Konyhaosztályozók 1

Ebben a leckében az előző leckében elmentett, tiszta, de kiegyensúlyozatlan, konyhákról szóló adatkészletet fogod használni.

Ezt az adatkészletet különféle osztályozókkal fogod használni, hogy _az összetevők egy csoportja alapján előre jelezd egy adott nemzeti konyha típusát_. Közben többet megtudhatsz arról, hogyan használhatók fel az algoritmusok osztályozási feladatokra.

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Előkészület

Ha elvégezted a [1. leckét](../1-Introduction/README.md), győződj meg arról, hogy a _megtisztított_cuisines.csv_ fájl megtalálható a `/data` négy leckét tartalmazó gyökérmappában.

## Gyakorlat – egy nemzeti konyha előrejelzése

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

1. Oszd két adatkeretre az X és y értékeket a betanításhoz. `cuisine` lehet a címkéket tartalmazó adatkeret:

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

1. Távolítsd el azt a `Unnamed: 0` oszlopot, valamint a `cuisine` oszlopot, és nevezd el `drop()`. A többi adatot mentsd el betanítható jellemzőként:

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

## Az osztályozó kiválasztása

Most, hogy az adataid tiszták és készen állnak a betanításra, el kell döntened, melyik algoritmust használd. 

A Scikit-learn a felügyelt tanulás kategóriájába sorolja az osztályozást, és ebben a kategóriában számos osztályozási módszer közül választhatsz. [A választék](https://scikit-learn.org/stable/supervised_learning.html) elsőre meglehetősen zavarba ejtő. Az alábbi módszerek mindegyike tartalmaz osztályozási technikákat:

- Lineáris modellek
- Támaszvektor-gépek
- Sztochasztikus gradienscsökkenés
- Legközelebbi szomszédok
- Gauss-folyamatok
- Döntési fák
- Együttes módszerek (szavazó osztályozó)
- Többosztályos és többkimenetű algoritmusok (többosztályos és többcímkés osztályozás, többosztályos-többkimenetű osztályozás)

> Az adatok osztályozására [neurális hálózatokat is használhatsz](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), de ez túlmutat e lecke keretein.

### Melyik osztályozót válasszuk?

Melyik osztályozót válaszd tehát? Gyakran jó módszer több kipróbálása és az eredmények összehasonlítása. A Scikit-learn egy létrehozott adatkészleten végzett [egymás melletti összehasonlítást](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) kínál, amely a KNeighbors, az SVC két változata, a GaussianProcessClassifier, a DecisionTreeClassifier, a RandomForestClassifier, az MLPClassifier, az AdaBoostClassifier, a GaussianNB és a QuadraticDiscrinationAnalysis eredményeit hasonlítja össze, és az eredményeket ábrázolja: 

![osztályozók összehasonlítása](../../../../translated_images/hu/comparison.edfab56193a85e7f.webp)
> A Scikit-learn dokumentációjából származó ábrák

> Az AutoML ezt a problémát egyszerűen megoldja azzal, hogy a felhőben elvégzi ezeket az összehasonlításokat, így kiválaszthatod az adataidhoz legjobban illő algoritmust. Próbáld ki [itt](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Jobb megközelítés

A találomra történő választás helyett jobb, ha követed az innen letölthető [ML-puskázó](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)ötleteit. Ebből kiderül, hogy többosztályos problémánkhoz néhány lehetőség közül választhatunk:

![puskázó többosztályos problémákhoz](../../../../translated_images/hu/cheatsheet.07a475ea444d2223.webp)
> Részlet a Microsoft algoritmus-puskázójából, amely a többosztályos osztályozás lehetőségeit részletezi

✅ Töltsd le ezt a puskázót, nyomtasd ki, és tedd ki a faladra!

### Indoklás

Nézzük meg, hogy a megadott korlátok alapján végig tudjuk-e gondolni a különböző megközelítéseket:

- **A neurális hálózatok túl erőforrás-igényesek**. A tiszta, de kisméretű adatkészletünket és a jegyzetfüzetekben helyben futó betanítást figyelembe véve a neurális hálózatok túl nagy erőforrásigényűek ehhez a feladathoz.
- **Egy kétosztályos osztályozónak többosztályos stratégiára van szüksége**. Az egyet-a-többihez módszerrel minden konyhára betaníthatunk egy bináris osztályozót, amely azt az összes többi konyhával hasonlítja össze.
- **A döntési fa vagy a logisztikus regresszió működhet**. Működhet egy döntési fa, de a többosztályos adatokhoz a logisztikus regresszió is megfelelő lehet. 
- **A többosztályos, fokozatosan tanuló döntési fák más problémát oldanak meg**. A többosztályos, fokozatosan tanuló döntési fa nemparaméteres feladatokhoz a legalkalmasabb, például rangsorok létrehozására tervezett feladatokhoz, ezért számunkra nem hasznos.

### A Scikit-learn használata 

Az adataink elemzéséhez a Scikit-learnt fogjuk használni. A Scikit-learnben azonban többféleképpen is alkalmazható a logisztikus regresszió. Tekintsd meg az [átadandó paramétereket](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Ki kell választanunk egy többosztályos stratégiát és egy `solver` értéket, amikor arra kérjük a Scikit-learnt, hogy logisztikus regressziót hajtson végre. A solver határozza meg, melyik algoritmust használja a modell illesztéséhez. A `multi_class` paraméter elavulttá vált a Scikit-learn 1.5-ös verziójában, azóta pedig el is távolították, ezért az `OneVsRestClassifier` értékkel kifejezetten kiválasztjuk az egyet-a-többihez stratégiát.

A dokumentáció szerint többosztályos esetben a betanító algoritmus:

- **Az egyet-a-többihez (OvR) sémát használja,** ha a `LogisticRegression` érték egy [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)osztályba van csomagolva. Ez minden osztályhoz egy bináris osztályozót tanít be, és lehetővé teszi az `liblinear` solver használatát, amely csak a bináris osztályozást támogatja.
- **A multinomiális keresztentrópia-veszteséget használja,** ha a `LogisticRegression` értéket közvetlenül egy többosztályos osztályozást támogató solverrel használjuk, például a `lbfgs`, `sag`, `saga`vagy a `newton-cg`.

> 🎓 Az itt említett „séma” lehet „ovr” (egyet-a-többihez) vagy „multinomiális”. Mivel a logisztikus regressziót valójában bináris osztályozás támogatására tervezték, ezek a sémák segítik a többosztályos osztályozási feladatok kezelését. [forrás](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 A „solver” meghatározása: „az optimalizálási feladatban használandó algoritmus”. [forrás](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

A Scikit-learn ezzel a táblázattal szemlélteti, hogyan kezelik a solverk a különböző adatstruktúrák jelentette kihívásokat:

![solverk](../../../../translated_images/hu/solvers.5fc648618529e627.webp)

## Gyakorlat – az adatok felosztása

Az első betanítási próbához összpontosíthatunk a logisztikus regresszióra, hiszen az előző leckében nemrég tanultál róla.
Oszd fel az adataidat tanító- és tesztcsoportokra a `train_test_split()`hívásával, az osztályarányok megőrzéséhez pedig használd a `stratify`paramétert. Ezután alkalmazd a SMOTE-ot kizárólag a tanítóadatokra:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Soha ne mintavételezd újra a teszthalmazt: annak csak eredeti recepteket kell tartalmaznia, a természetes osztályeloszlásukkal. Ha az adatok felosztása előtt alkalmazod a SMOTE-ot, információ szivárog a tanító- és teszthalmaz között, ami mesterségesen megnövelheti az értékelési pontszámokat.

## Gyakorlat – a logisztikus regresszió alkalmazása

Mivel többosztályos esettel dolgozol, ki kell választanod, hogy melyik _sémát_ használod, és milyen _értéket_ állítasz be. Csomagold a LogisticRegressiont a OneVsRestClassifierbe, és a betanításhoz használd a **liblinear** solvert.

1. Hozz létre egy egyet-a-többihez logisztikus regressziót, és állítsd be a solvert erre: `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Próbálj ki egy másik solvert, például a `lbfgs`értéket, amelyet gyakran alapértelmezettként állítanak be

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Ezt a modellt működés közben is kipróbálhatod egy adatsor tesztelésével (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Az eredmény megjelenik:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Próbálj ki egy másik sorszámot, és ellenőrizd az eredményeket

1. Ha mélyebbre szeretnél ásni, ellenőrizheted ennek az előrejelzésnek a pontosságát:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Az eredmény megjelenik – a legjobb tippje a koreai konyha, meglehetősen nagy valószínűséggel:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. További részletekért jeleníts meg egy osztályozási jelentést, ahogyan a regressziós leckékben is tetted:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precizitás | visszahívás | F1-pontszám | támogatás |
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

Ebben a leckében a megtisztított adataidat használtad egy olyan gépi tanulási modell felépítéséhez, amely összetevők sora alapján képes megjósolni egy nemzeti konyhát. Szánj egy kis időt arra, hogy átnézd a Scikit-learn által az adatok osztályozásához kínált számos lehetőséget. Járj utána alaposabban a „solver” fogalmának, hogy megértsd, mi történik a háttérben.

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Ismétlés és önálló tanulás

Mélyedj el egy kicsit jobban a logisztikus regresszió matematikai hátterében [ebben a leckében](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Feladat 

[Ismerkedj meg a megoldóalgoritmusokkal](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->