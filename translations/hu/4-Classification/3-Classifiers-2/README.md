# Konyhaosztályozók 2

Ebben a második osztályozási leckében további módszereket ismerhetsz meg a numerikus adatok osztályozására. Azt is megtudhatod, milyen következményekkel jár, ha az egyik osztályozót választod a másik helyett.

## [Előadás előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Előfeltétel

Feltételezzük, hogy elvégezted az előző leckéket, és van egy megtisztított adatkészleted a `data` nevű mappádban: _megtisztított_cuisines.csv_ ennek a négy leckét tartalmazó mappának a gyökerében.

### Előkészületek

Betöltöttük a _notebook.ipynb_ fájlt a megtisztított adatkészlettel, és X, illetve y adatkeretekre osztottuk, így készen állnak a modell felépítésére.

## Osztályozási térkép

Korábban megismerted a Microsoft súgólapján szereplő különböző lehetőségeket az adatok osztályozására. A Scikit-learn egy hasonló, de részletesebb súgólapot kínál, amely segíthet tovább szűkíteni a becslők körét (az osztályozók másik elnevezése):

![ML-térkép a Scikit-learntől](../../../../translated_images/hu/map.e963a6a51349425a.webp)
> Tipp: [nézd meg ezt a térképet online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) és kattints végig az útvonalon a dokumentáció elolvasásához.

### A terv

Ez a térkép nagyon hasznos, ha már világosan átlátod az adataidat: az útvonalakon „végighaladva” eljuthatsz egy döntéshez:

- Van >50 mintánk
- Egy kategóriát szeretnénk megjósolni
- Címkézett adataink vannak
- Kevesebb mint 100 ezer mintánk van
- ✨ Választhatunk egy Linear SVC-t
- Ha ez nem működik, mivel numerikus adataink vannak
    - Kipróbálhatunk egy ✨ KNeighbors osztályozót 
      - Ha ez sem működik, próbáljuk ki az ✨ SVC-t és az ✨ Ensemble Classifiers osztályozókat

Ez egy nagyon hasznos útvonal, amelyen érdemes végighaladni.

## Gyakorlat – az adatok felosztása

Ezt az útvonalat követve néhány könyvtár importálásával kell kezdenünk.

1. Importáld a szükséges könyvtárakat:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Oszd fel a tanító- és tesztadatokat:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

A teszthalmazt hagyd mintavételezéssel nem módosítva, hogy csak az eredeti recepteket tartalmazza, azok természetes osztályeloszlásával. Az információszivárgás elkerülése érdekében a SMOTE-ot csak a felosztás után, kizárólag a tanítóadatokon alkalmazd. Az alábbi eredmények példák; a pontszámok a könyvtárverzióktól és az osztályozó véletlenszerűségétől függően eltérhetnek.

## Linear SVC osztályozó

Support-Vector klaszterezés (SVC) a Support-Vector gépek ML-technikacsalád egyik tagja (ezekről alább tudhatsz meg többet). Ennél a módszernél kiválaszthatsz egy „kernelt”, amely meghatározza, hogyan történjen a címkék csoportosítása. A „C” paraméter a „regularizációra” utal, amely szabályozza a paraméterek hatását. A kernel többféle lehet, például [többféle](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); itt „linear” értékre állítjuk, hogy a Linear SVC-t használjuk. A „probability” alapértelmezett értéke „false”; itt „true” értékre állítjuk, hogy valószínűségi becsléseket kapjunk. A random state értékét „0”-ra állítjuk, hogy az adatok keverésével valószínűségeket kapjunk.

### Gyakorlat – Linear SVC alkalmazása

Kezdésként hozz létre egy osztályozókat tartalmazó tömböt. A tesztelés során fokozatosan bővíteni fogod ezt a tömböt. 

1. Kezdd egy Linear SVC-vel:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Tanítsd be a modellt a Linear SVC használatával, majd jeleníts meg egy jelentést:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Az eredmény elég jó:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## K-Neighbors osztályozó

A K-Neighbors az ML-módszerek „neighbors” családjába tartozik, amelyek felügyelt és felügyelet nélküli tanulásra egyaránt használhatók. Ennél a módszernél előre meghatározott számú pontot hozunk létre, majd ezek körül gyűjtjük össze az adatokat, így általánosított címkéket jósolhatunk meg az adatokhoz.

### Gyakorlat – a K-Neighbors osztályozó alkalmazása

Az előző osztályozó jól teljesített az adatokkal, de talán még pontosabb eredményt is elérhetünk. Próbálj ki egy K-Neighbors osztályozót.

1. Adj hozzá egy sort az osztályozókat tartalmazó tömbhöz (tegyél vesszőt a Linear SVC elem után):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Az eredmény valamivel rosszabb:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ Tudj meg többet a [K-Neighborsről](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

A Support-Vector osztályozók a [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ML-módszercsaládjába tartoznak, amelyet osztályozási és regressziós feladatokra használnak. Az SVM-ek „a tanítópéldákat térbeli pontokká képezik le”, hogy maximalizálják a két kategória közötti távolságot. A további adatokat is ebbe a térbe képezik le, így megjósolható a kategóriájuk.

### Gyakorlat – Support Vector Classifier alkalmazása

Próbáljunk meg valamivel pontosabb eredményt elérni egy Support Vector Classifierrel.

1. Tegyél vesszőt a K-Neighbors elem után, majd add hozzá ezt a sort:

    ```python
    'SVC': SVC(),
    ```

    Az eredmény meglehetősen jó!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ Tudj meg többet a [Support-Vectorsról](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers osztályozók

Haladjunk végig az útvonalon egészen a végéig, annak ellenére, hogy az előző teszt elég jól sikerült. Próbáljunk ki néhány „Ensemble Classifiers” osztályozót, konkrétan Random Forestet és AdaBoostot:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Az eredmények lehetővé teszik, hogy összehasonlítsuk a Random Forestet és az AdaBoostot ugyanazokon az eredeti tesztrecepteken:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ Tudj meg többet az [Ensemble Classifiers osztályozókról](https://scikit-learn.org/stable/modules/ensemble.html)

Ez a gépi tanulási módszer „több alapbecslő előrejelzéseit kombinálja”, hogy javítsa a modell minőségét. A példánkban Random Trees algoritmusokat és AdaBoostot használtunk. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), egy átlagolási módszer, véletlenszerűséggel kiegészített döntési fák „erdőjét” építi fel a túlilleszkedés elkerülésére. Az n_estimators paraméter a fák számát adja meg.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) illeszt egy osztályozót az adatkészletre, majd ennek az osztályozónak a másolatait illeszti ugyanahhoz az adatkészlethez. A hibásan osztályozott elemek súlyaira összpontosít, és módosítja az illesztést, hogy a következő osztályozó kijavítsa a hibát.

---

## 🚀 Kihívás

Ezeknek a technikáknak mindegyike számos módosítható paraméterrel rendelkezik. Nézz utána az alapértelmezett paramétereknek, és gondold át, milyen hatással lehet a módosításuk a modell minőségére.

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Áttekintés és önálló tanulás

Ezekben a leckékben sok a szakkifejezés, ezért szánj egy percet az áttekintésre [ennek a listának](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) a hasznos szakkifejezésekről!

## Feladat 

[Játék a paraméterekkel](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->