# Cuisine-osztályozók 2

Ebben a második osztályozási leckében további módszereket ismerhetsz meg a numerikus adatok osztályozására. Azt is megtudhatod, milyen következményekkel jár az egyik osztályozó választása a másik helyett.

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Előfeltétel

Feltételezzük, hogy elvégezted az előző leckéket, és van egy megtisztított adatkészleted a `data` nevű mappádban: _cleaned_cuisines.csv_ ennek a 4 leckéből álló mappának a gyökérkönyvtárában.

### Előkészület

A _notebook.ipynb_ fájlt betöltöttük a megtisztított adatkészlettel, és X, illetve y adatkeretekre osztottuk, készen a modellépítésre.

## Osztályozási térkép

Korábban megismerted a Microsoft súgólapján az adatok osztályozásához rendelkezésre álló különféle lehetőségeket. A Scikit-learn egy hasonló, de részletesebb súgólapot kínál, amely tovább szűkítheti a szóba jövő becslők körét (az osztályozók másik elnevezése):

![ML-térkép a Scikit-learnből](../../../../translated_images/hu/map.e963a6a51349425a.webp)
> Tipp: [nézd meg ezt a térképet online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) és kattints végig az útvonalon, hogy elolvasd a dokumentációt.

### A terv

Ez a térkép nagyon hasznos, ha már jól ismered az adataidat, mert az útvonalakat követve eljuthatsz egy döntésig:

- Van >50 mintánk
- Egy kategóriát szeretnénk megjósolni
- Címkézett adataink vannak
- Kevesebb mint 100K mintánk van
- ✨ Választhatunk egy Linear SVC-t
- Ha ez nem működik, mivel numerikus adataink vannak
    - Kipróbálhatunk egy ✨ KNeighbors osztályozót 
      - Ha ez nem működik, próbálkozzunk ✨ SVC-vel és ✨ Ensemble osztályozókkal

Ez egy nagyon hasznos útvonal, amelyet érdemes követni.

## Gyakorlat – az adatok felosztása

Ezt az útvonalat követve először importáljunk néhány könyvtárat.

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

A teszthalmazt hagyd változatlanul, hogy csak eredeti recepteket tartalmazzon, azok természetes osztályeloszlásával. Az értékelés adatszivárgásának elkerülésére a SMOTE-ot csak a felosztás után, kizárólag a tanítóadatokon futtasd. Az alábbi eredmények példák; a pontszámok eltérhetnek a könyvtárverzióktól és az osztályozó véletlenszerűségétől függően.

## Linear SVC osztályozó

Support-Vector klaszterezés (SVC) a Support-Vector machines gépi tanulási technikacsalád egyik eleme (ezekről alább tudhatsz meg többet)Ebben a módszerben egy „kernelt” választhatsz ki annak meghatározására, hogyan történjen a címkék klaszterezése. A „C” paraméter a „regularizálásra” utal, amely szabályozza a paraméterek hatását. A kernel lehet egy a [számos lehetőség közül](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); itt „linear” értékre állítjuk, hogy lineáris SVC-t használjunk. A Probability alapértelmezett értéke „false”; itt „true” értékre állítjuk, hogy valószínűségi becsléseket kapjunk. A random state értékét „0”-ra állítjuk, hogy összekeverjük az adatokat a valószínűségek kiszámításához.

### Gyakorlat – lineáris SVC alkalmazása

Kezdésként hozz létre egy osztályozókat tartalmazó tömböt. A tesztelés során fokozatosan bővíteni fogod. 

1. Kezdj egy Linear SVC-vel:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Tanítsd be a modelledet a Linear SVC használatával, majd írasd ki a jelentést:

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

A K-Neighbors az „neighbors” gépitanulásimódszer-családba tartozik, amely felügyelt és felügyelet nélküli tanulásra egyaránt használható. Ezzel a módszerrel előre meghatározott számú pontot hozunk létre, majd ezek köré rendezzük az adatokat, így általánosított címkéket jósolhatunk meg az adatokhoz.

### Gyakorlat – a K-Neighbors osztályozó alkalmazása

Az előző osztályozó jó volt, és jól működött az adatokkal, de talán még pontosabbá tehetjük. Próbálj ki egy K-Neighbors osztályozót.

1. Adj hozzá egy sort az osztályozókat tartalmazó tömbödhöz (tegyél vesszőt a Linear SVC elem után):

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

    ✅ Tudj meg többet a [K-Neighborsról](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

A Support-Vector osztályozók a [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) gépi tanulási módszercsaládjába tartoznak, amely osztályozási és regressziós feladatokhoz használatos. Az SVM-ek „a tanítópéldákat térbeli pontokhoz rendelik”, hogy maximalizálják a két kategória közötti távolságot. A későbbi adatokat ebbe a térbe képezzük le, így megjósolható a kategóriájuk.

### Gyakorlat – Support Vector Classifier alkalmazása

Próbáljunk valamivel pontosabb eredményt elérni egy Support Vector Classifierrel.

1. Tegyél vesszőt a K-Neighbors elem után, majd add hozzá ezt a sort:

    ```python
    'SVC': SVC(),
    ```

    Az eredmény elég jó!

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

## Ensemble osztályozók

Kövessük végig az útvonalat, noha az előző teszt elég jól sikerült. Próbáljunk ki néhány „Ensemble osztályozót”, konkrétan Random Forestet és AdaBoostot:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Az eredmények lehetővé teszik, hogy ugyanazon eredeti tesztrecepteken összehasonlítsuk a Random Forestet és az AdaBoostot:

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

✅ Tudj meg többet az [Ensemble osztályozókról](https://scikit-learn.org/stable/modules/ensemble.html)

Ez a gépi tanulási módszer „több alapbecslő előrejelzéseit egyesíti” a modell minőségének javítása érdekében. A példánkban Random Trees-t és AdaBoostot használtunk. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), egy átlagolási módszer, amely véletlenszerűséggel egészíti ki a döntési fák „erdőjét”, hogy elkerülje a túlillesztést. Az n_estimators n_estimators paraméter a fák számát adja meg.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) illeszt egy osztályozót az adatkészletre, majd ennek az osztályozónak a másolatait illeszti ugyanahhoz az adatkészlethez. A hibásan osztályozott elemek súlyaira összpontosít, és úgy módosítja az illesztést, hogy a következő osztályozó korrigálja a hibát.

---

## 🚀 Kihívás

Mindegyik technikának számos módosítható paramétere van. Nézz utána az egyes technikák alapértelmezett paramétereinek, és gondold át, hogyan befolyásolná a modell minőségét ezek módosítása.

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Ismétlés és önálló tanulás

Sok a szakkifejezés ezekben a leckékben, ezért szánj egy kis időt arra, hogy áttekintsd [ezt a listát](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) a hasznos szakkifejezésekről!

## Feladat 

[Játssz a paraméterekkel](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->