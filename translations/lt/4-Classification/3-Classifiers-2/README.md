# Virtuvės klasifikatoriai 2

Šioje antroje klasifikavimo pamokoje susipažinsite su daugiau skaitinių duomenų klasifikavimo būdų. Taip pat sužinosite, kokių pasekmių turi vieno klasifikatoriaus pasirinkimas vietoj kito.

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Būtinos žinios

Darome prielaidą, kad baigėte ankstesnes pamokas ir turite išvalytą duomenų rinkinį savo `data` aplanke, pavadintame _cleaned_cuisines.csv_ šio keturių pamokų aplanko šakniniame kataloge.

### Pasiruošimas

Įkėlėme jūsų _notebook.ipynb_ failą su išvalytu duomenų rinkiniu ir padalijome jį į X ir y duomenų kadrus, paruoštus modelio kūrimo procesui.

## Klasifikavimo žemėlapis

Anksčiau sužinojote apie įvairias duomenų klasifikavimo galimybes, naudodamiesi „Microsoft“ atmintine. „Scikit-learn“ siūlo panašią, bet išsamesnę atmintinę, kuri gali padėti dar labiau susiaurinti galimų estimerių pasirinkimą (kitas klasifikatorių pavadinimas):

![ML žemėlapis iš „Scikit-learn“](../../../../translated_images/lt/map.e963a6a51349425a.webp)
> Patarimas: [peržiūrėkite šį žemėlapį internete](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ir spustelėkite kelią, kad perskaitytumėte dokumentaciją.

### Planavimas

Šis žemėlapis labai naudingas, kai jau gerai suprantate savo duomenis, nes galite „eiti“ jo keliu iki sprendimo:

- Turime >50 pavyzdžių
- Norime numatyti kategoriją
- Turime sužymėtus duomenis
- Turime mažiau nei 100 tūkst. pavyzdžių
- ✨ Galime pasirinkti Linear SVC
- Jei tai nepadės, kadangi turime skaitinių duomenų,
    - galime išbandyti ✨ KNeighbors klasifikatorių 
      - Jei tai nepadės, išbandykite ✨ SVC ir ✨ ansamblinius klasifikatorius

Tai labai naudingas kelias, kuriuo verta eiti.

## Praktinė užduotis – padalykite duomenis

Eidami šiuo keliu, pirmiausia turėtume importuoti keletą bibliotekų, kurias naudosime.

1. Importuokite reikiamas bibliotekas:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Padalykite mokymo ir testavimo duomenis:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Testavimo aibę palikite neperimtą, kad joje būtų tik pradiniai receptai su natūraliu klasių pasiskirstymu. Kad išvengtumėte informacijos nutekėjimo į vertinimą, SMOTE vykdykite tik po padalijimo ir tik su mokymo duomenimis. Toliau pateikti rezultatai yra pavyzdžiai; įverčiai gali skirtis priklausomai nuo bibliotekų versijų ir klasifikatoriaus atsitiktinumo.

## Tiesinis SVC klasifikatorius

Atraminių vektorių grupavimas (SVC) yra mašininio mokymosi metodų atraminių vektorių mašinų šeimos dalis (daugiau apie juos sužinosite toliau). Taikant šį metodą galima pasirinkti „branduolį“, kuris nulemia, kaip grupuojamos žymos. Parametras „C“ nurodo „reguliarizaciją“, kuri reguliuoja parametrų įtaką. Branduolys gali būti vienas iš [kelių](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); čia pasirenkame „linear“, kad galėtume naudoti tiesinį SVC. Pagal numatytuosius nustatymus tikimybės nustatymas yra „false“; čia nustatome „true“, kad gautume tikimybių įverčius. Atsitiktinę būseną nustatome į „0“, kad duomenys būtų sumaišyti ir gautume tikimybes.

### Praktinė užduotis – pritaikykite tiesinį SVC

Pradėkite sukurdami klasifikatorių masyvą. Testuodami jį palaipsniui papildysite. 

1. Pradėkite nuo Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Išmokykite modelį naudodami Linear SVC ir išveskite ataskaitą:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Rezultatas gana geras:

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

## K-Neighbors klasifikatorius

K-Neighbors priklauso mašininio mokymosi metodų „kaimynų“ šeimai, kurią galima naudoti tiek prižiūrimajam, tiek neprižiūrimajam mokymuisi. Taikant šį metodą nustatomas iš anksto pasirinktas taškų skaičius, o duomenys sutelkiami aplink šiuos taškus, kad būtų galima numatyti apibendrintas duomenų žymas.

### Praktinė užduotis – pritaikykite K-Neighbors klasifikatorių

Ankstesnis klasifikatorius buvo geras ir puikiai veikė su duomenimis, bet galbūt galime pasiekti didesnį tikslumą. Išbandykite K-Neighbors klasifikatorių.

1. Pridėkite eilutę prie klasifikatorių masyvo (po Linear SVC elemento pridėkite kablelį):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Rezultatas šiek tiek prastesnis:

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

    ✅ Sužinokite apie [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Atraminių vektorių klasifikatorius

Atraminių vektorių klasifikatoriai priklauso [atraminių vektorių mašinų](https://wikipedia.org/wiki/Support-vector_machine) mašininio mokymosi metodų šeimai, naudojamai klasifikavimo ir regresijos užduotims. SVM „susieja mokymo pavyzdžius su taškais erdvėje“, kad maksimaliai padidintų atstumą tarp dviejų kategorijų. Vėlesni duomenys susiejami su šia erdve, kad būtų galima numatyti jų kategoriją.

### Praktinė užduotis – pritaikykite atraminių vektorių klasifikatorių

Pabandykime pasiekti šiek tiek didesnį tikslumą naudodami atraminių vektorių klasifikatorių.

1. Po K-Neighbors elemento pridėkite kablelį, tada įrašykite šią eilutę:

    ```python
    'SVC': SVC(),
    ```

    Rezultatas gana geras!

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

    ✅ Sužinokite apie [atraminius vektorius](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ansambliniai klasifikatoriai

Eikime iki pat kelio pabaigos, nors ankstesnio bandymo rezultatas buvo gana geras. Išbandykime ansamblinius klasifikatorius, konkrečiai „Random Forest“ ir „AdaBoost“:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Rezultatai leidžia palyginti „Random Forest“ ir „AdaBoost“ su tais pačiais pradiniais testavimo receptais:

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

✅ Sužinokite apie [ansamblinius klasifikatorius](https://scikit-learn.org/stable/modules/ensemble.html)

Taikant šį mašininio mokymosi metodą, „sujungiamos kelių bazinių estimerių prognozės“, kad būtų pagerinta modelio kokybė. Mūsų pavyzdyje naudojome atsitiktinius medžius ir „AdaBoost“. 

- [Atsitiktinis miškas](https://scikit-learn.org/stable/modules/ensemble.html#forest), vidurkinimo metodas, sukuria atsitiktinumu papildytą „sprendimų medžių“ „mišką“, kad būtų išvengta persimokymo. Parametro n_estimators reikšmė nustatoma pagal medžių skaičių.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) pritaiko klasifikatorių duomenų rinkiniui, o tada pritaiko to paties klasifikatoriaus kopijas tam pačiam duomenų rinkiniui. Daugiausia dėmesio skiriama neteisingai klasifikuotų elementų svoriams, o kito klasifikatoriaus pritaikymas koreguojamas, kad klaidos būtų ištaisytos.

---

## 🚀Iššūkis

Kiekvienas iš šių metodų turi daugybę parametrų, kuriuos galite koreguoti. Išsiaiškinkite kiekvieno metodo numatytuosius parametrus ir pagalvokite, kaip jų koregavimas paveiktų modelio kokybę.

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Apžvalga ir savarankiškas mokymasis

Šiose pamokose gausu žargono, tad skirkite minutę apžvelgti [šį sąrašą](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) naudingų terminų!

## Užduotis 

[Žaidimas su parametrais](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->