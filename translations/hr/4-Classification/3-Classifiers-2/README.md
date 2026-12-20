# Klasifikatori kuhinja 2

U ovoj drugoj lekciji o klasifikaciji istražit ćete više načina klasifikacije numeričkih podataka. Naučit ćete i kakve posljedice ima odabir jednog klasifikatora umjesto drugoga.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Preduvjeti

Pretpostavljamo da ste dovršili prethodne lekcije i da imate očišćen skup podataka u svojoj `data` mapi pod nazivom _cleaned_cuisines.csv_ u korijenskoj mapi ove cjeline od 4 lekcije.

### Priprema

Učitali smo vašu _notebook.ipynb_ datoteku s očišćenim skupom podataka i podijelili ga u podatkovne okvire X i y, spremne za izgradnju modela.

## Karta klasifikacije

Prethodno ste naučili o raznim mogućnostima koje imate pri klasifikaciji podataka koristeći Microsoftov varalicu. Scikit-learn nudi sličnu, ali detaljniju varalicu koja vam može dodatno pomoći u sužavanju izbora procjenitelja (drugi naziv za klasifikatore):

![ML karta Scikit-learna](../../../../translated_images/hr/map.e963a6a51349425a.webp)
> Savjet: [posjetite ovu kartu na internetu](https://scikit-learn.org/stable/tutorial/machine_learning_map/) i kliknite putanju da biste pročitali dokumentaciju.

### Plan

Ova je karta vrlo korisna kada jasno razumijete svoje podatke jer možete „proći” njezinim putanjama do odluke:

- Imamo >50 uzoraka
- Želimo predvidjeti kategoriju
- Imamo označene podatke
- Imamo manje od 100 tisuća uzoraka
- ✨ Možemo odabrati Linear SVC
- Ako to ne uspije, budući da imamo numeričke podatke
    - Možemo isprobati ✨ KNeighbors Classifier 
      - Ako to ne uspije, isprobajte ✨ SVC i ✨ Ensemble Classifiers

Ovo je vrlo korisna putanja koju možete slijediti.

## Vježba – podjela podataka

Slijedeći ovu putanju, trebali bismo početi uvozom nekih biblioteka.

1. Uvezite potrebne biblioteke:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Podijelite podatke za treniranje i testiranje:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Testni skup ostavite bez ponovnog uzorkovanja kako bi sadržavao samo izvorne recepte s njihovom prirodnom raspodjelom klasa. SMOTE se mora pokrenuti nakon podjele, samo na podacima za treniranje, kako bi se izbjeglo curenje informacija u evaluaciju. Rezultati u nastavku primjeri su; rezultati se mogu razlikovati ovisno o verzijama biblioteka i nasumičnosti klasifikatora.

## Klasifikator Linear SVC

Grupiranje pomoću vektora potpore (SVC) pripada obitelji tehnika strojnog učenja Support-Vector Machines (više o njima saznajte u nastavku). U ovoj metodi možete odabrati „jezgru” koja određuje način grupiranja oznaka. Parametar „C” odnosi se na „regularizaciju”, koja regulira utjecaj parametara. Jezgra može biti jedna od [nekoliko mogućnosti](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); ovdje smo postavili vrijednost „linear” kako bismo koristili Linear SVC. Zadana je vrijednost za vjerojatnost „false”; ovdje smo je postavili na „true” kako bismo prikupili procjene vjerojatnosti. Nasumično stanje postavili smo na „0” kako bismo promiješali podatke i dobili vjerojatnosti.

### Vježba – primjena Linear SVC-a

Najprije stvorite niz klasifikatora. Postupno ćete dodavati klasifikatore u taj niz tijekom testiranja. 

1. Počnite s klasifikatorom Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Trenirajte model pomoću klasifikatora Linear SVC i ispišite izvješće:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Rezultat je prilično dobar:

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

## Klasifikator K-Neighbors

K-Neighbors pripada obitelji metoda strojnog učenja „neighbors”, koje se mogu koristiti za nadzirano i nenadzirano učenje. U ovoj se metodi unaprijed određeni broj točaka raspoređuje, a podaci se prikupljaju oko tih točaka kako bi se za podatke mogle predvidjeti generalizirane oznake.

### Vježba – primjena klasifikatora K-Neighbors

Prethodni je klasifikator bio dobar i dobro je radio s podacima, no možda možemo postići bolju točnost. Isprobajte klasifikator K-Neighbors.

1. Dodajte redak u niz klasifikatora (dodajte zarez nakon stavke Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Rezultat je malo lošiji:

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

    ✅ Saznajte više o [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Klasifikator Support Vector

Klasifikatori Support-Vector dio su obitelji [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) metoda strojnog učenja koje se koriste za klasifikaciju i regresijske zadatke. SVM-ovi „preslikavaju primjere za treniranje u točke u prostoru” kako bi povećali udaljenost između dviju kategorija. Naknadni se podaci preslikavaju u taj prostor kako bi se mogla predvidjeti njihova kategorija.

### Vježba – primjena klasifikatora Support Vector

Pokušajmo postići nešto bolju točnost klasifikatorom Support Vector.

1. Dodajte zarez nakon stavke K-Neighbors, a zatim dodajte ovaj redak:

    ```python
    'SVC': SVC(),
    ```

    Rezultat je prilično dobar!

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

    ✅ Saznajte više o [vektorima potpore](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ansambl klasifikatora

Slijedimo putanju do samoga kraja, iako je prethodni test bio prilično dobar. Isprobajmo neke ansambl klasifikatore, točnije Random Forest i AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Rezultati nam omogućuju usporedbu metoda Random Forest i AdaBoost na istim izvornim testnim receptima:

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

✅ Saznajte više o [ansambl klasifikatorima](https://scikit-learn.org/stable/modules/ensemble.html)

Ova metoda strojnog učenja „kombinira predviđanja nekoliko osnovnih procjenitelja” kako bi poboljšala kvalitetu modela. U našem smo primjeru koristili Random Trees i AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), metoda usrednjavanja, gradi „šumu” „stabala odlučivanja” kojima je dodana nasumičnost kako bi se izbjeglo prenaučavanje. Parametar n_estimators n_estimators

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) prilagođava klasifikator skupu podataka, a zatim prilagođava njegove kopije istom skupu podataka. Usredotočuje se na težine pogrešno klasificiranih stavki i prilagođava uklapanje sljedećeg klasifikatora kako bi ispravio pogreške.

---

## 🚀Izazov

Svaka od ovih tehnika ima velik broj parametara koje možete prilagoditi. Istražite zadane parametre svake od njih i razmislite o tome kako bi njihova prilagodba utjecala na kvalitetu modela.

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Pregled i samostalno učenje

U ovim se lekcijama pojavljuje mnogo stručnih izraza, stoga odvojite minutu i pregledajte [ovaj popis](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) korisnih pojmova!

## Zadatak 

[Igra s parametrima](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->