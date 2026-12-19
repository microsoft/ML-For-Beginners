# Köökide klassifitseerijad 2

Selles teises klassifitseerimist käsitlevas õppetunnis tutvud veel võimalustega arvandmete klassifitseerimiseks. Samuti saad teada, millised tagajärjed on ühe klassifitseerija eelistamisel teisele.

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Eeltingimus

Eeldame, et oled eelmised õppetunnid läbinud ja sul on puhastatud andmestik `data` kaustas nimega _puhastatud_cuisines.csv_ selle nelja õppetunni kausta juurkaustas.

### Ettevalmistus

Oleme laadinud sinu _notebook.ipynb_ faili, mis sisaldab puhastatud andmestikku, ja jaganud andmed X- ja y-andmetabeliteks, mis on mudeli loomise protsessiks valmis.

## Klassifitseerimise teekaart

Eelnevalt tutvusid Microsofti spikrilehe abil erinevate andmete klassifitseerimise võimalustega. Scikit-learn pakub sarnast, kuid üksikasjalikumat spikrilehte, mis aitab sobivate hindajate valikut veelgi kitsendada (teine nimetus klassifitseerijate kohta):

![Scikit-learni ML-i teekaart](../../../../translated_images/et/map.e963a6a51349425a.webp)
> Nõuanne: [vaata seda teekaarti veebis](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ja klõpsa dokumentatsiooni lugemiseks teekonnal edasi.

### Plaan

See teekaart on väga kasulik, kui oled oma andmetest juba selge ülevaate saanud, sest saad selle harudel „liikuda” otsuseni:

- Meil on >50 näidist
- Soovime ennustada kategooriat
- Meil on märgendatud andmed
- Meil on vähem kui 100 000 näidist
- ✨ Saame valida Linear SVC
- Kui see ei toimi, siis kuna meil on arvandmed
    - võime proovida ✨ KNeighbors Classifierit 
      - Kui see ei toimi, proovi ✨ SVC-d ja ✨ ansambelklassifitseerijaid

See on väga kasulik teekond, mida järgida.

## Harjutus – andmete jagamine

Seda teekonda järgides peaksime alustama mõne vajaliku teegi importimisest.

1. Impordi vajalikud teegid:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Jaga andmed treening- ja testandmeteks:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Jäta testandmestik ülevalimendamata, nii et see sisaldaks ainult algseid retsepte nende loomuliku klassijaotusega. Teabe lekkimise vältimiseks peab SMOTE käivituma pärast andmete jagamist ja ainult treeningandmetel. Allpool toodud tulemused on näited; skoorid võivad teegi versioonist ja klassifitseerija juhuslikkusest olenevalt erineda.

## Linear SVC klassifitseerija

Tugivektorite klasterdamine (SVC) on masinõppe tehnikate tugivektormasinate perekonna alamhulk (loe nende kohta lähemalt allpool). Selle meetodi puhul saad valida „tuuma”, mis määrab, kuidas märgendeid klasterdada. Parameeter „C” tähistab regulaarimist, mis piirab parameetrite mõju. Tuum võib olla üks [mitmest](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); siin määrame selle väärtuseks „linear”, et kasutada lineaarset SVC-d. Vaikimisi on tõenäosuse arvutamine välja lülitatud; siin lülitame selle sisse, et saada tõenäosushinnangud. Seame juhuarvu algväärtuseks „0”, et andmeid tõenäosuste saamiseks segada.

### Harjutus – kasuta lineaarset SVC-d

Alusta klassifitseerijate massiivi loomisega. Testimise käigus lisad sellesse järk-järgult uusi klassifitseerijaid. 

1. Alusta Linear SVC-ga:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Treeni oma mudelit Linear SVC abil ja väljasta aruanne:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Tulemus on päris hea:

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

## K-Neighborsi klassifitseerija

K-Neighbors kuulub masinõppemeetodite perekonda „neighbors”, mida saab kasutada nii juhendatud kui ka juhendamata õppeks. Selle meetodi puhul määratakse kindlaks punktide arv ning nende ümber koondatakse andmeid, et ennustada andmete üldistatud märgendeid.

### Harjutus – kasuta K-Neighborsi klassifitseerijat

Eelmine klassifitseerija oli hea ja töötas andmetega hästi, kuid ehk saame täpsust veel parandada. Proovi K-Neighborsi klassifitseerijat.

1. Lisa klassifitseerijate massiivi üks rida (lisa Linear SVC üksuse järele koma):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Tulemus on veidi kehvem:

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

    ✅ Loe lähemalt [K-Neighborsi kohta](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Tugivektorklassifitseerijad kuuluvad [tugivektormasinate](https://wikipedia.org/wiki/Support-vector_machine) masinõppemeetodite perekonda, mida kasutatakse klassifitseerimis- ja regressiooniülesannete jaoks. SVM-id „kaardistavad treeningnäited ruumipunktideks”, et kahe kategooria vahelist kaugust maksimeerida. Seejärel paigutatakse uued andmed sellesse ruumi, et nende kategooriat saaks ennustada.

### Harjutus – kasuta Support Vector Classifierit

Proovime Support Vector Classifieriga täpsust veidi parandada.

1. Lisa K-Neighborsi üksuse järele koma ja seejärel lisa see rida:

    ```python
    'SVC': SVC(),
    ```

    Tulemus on üsna hea!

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

    ✅ Loe lähemalt [tugivektorite kohta](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ansambelklassifitseerijad

Jätkame teekonna lõpuni, kuigi eelmine test läks päris hästi. Proovime mõnda ansambelklassifitseerijat, täpsemalt Random Forestit ja AdaBoosti:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Tulemuste põhjal saame võrrelda Random Forestit ja AdaBoosti samade algsete testretseptidega:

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

✅ Loe lähemalt [ansambelklassifitseerijate kohta](https://scikit-learn.org/stable/modules/ensemble.html)

See masinõppemeetod „ühendab mitme põhihindaja ennustused”, et mudeli kvaliteeti parandada. Meie näites kasutasime Random Treesi ja AdaBoosti. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), keskmistamismeetod, loob juhuslikkusega rikastatud „otsustuspuudest” „metsa”, et vältida üleõppimist. Parameetri n_estimators väärtuseks määratakse puude arv.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) sobitab andmestikule klassifitseerija ning seejärel sobitab selle klassifitseerija koopiad samale andmestikule. See keskendub valesti klassifitseeritud üksuste kaaludele ja kohandab sobitust järgmise klassifitseerija jaoks, et vead parandada.

---

## 🚀 Väljakutse

Igal neist tehnikatest on suur hulk parameetreid, mida saad kohandada. Uuri iga tehnika vaikeparameetreid ja mõtle, mida nende kohandamine mudeli kvaliteedile tähendaks.

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Kordamine ja iseseisev õpe

Nendes õppetundides on palju erialatermineid, seega võta hetk aega, et vaadata üle [see loend](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) kasulikest terminitest!

## Ülesanne 

[Parameetrite katsetamine](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->