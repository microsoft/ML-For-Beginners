# Keittiöluokittimet 2

Tällä toisella luokittelua käsittelevällä oppitunnilla tutustut muihin tapoihin luokitella numeerista dataa. Opit myös, mitä seurauksia yhden luokittimen valitsemisella toisen sijaan on.

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Edellytykset

Oletamme, että olet suorittanut edelliset oppitunnit ja että sinulla on siivottu tietojoukko `data` kansiossasi nimeltä _siivotut_cuisines.csv_ tämän neljän oppitunnin kansion juuressa.

### Valmistautuminen

Olemme ladanneet _notebook.ipynb_ tiedoston siivotulla tietojoukolla ja jakaneet sen X- ja y-datakehyksiin, jotka ovat valmiina mallin rakentamista varten.

## Luokittelukartta

Aiemmin opit eri vaihtoehdoista, joita sinulla on datan luokitteluun Microsoftin pikaoppaan avulla. Scikit-learn tarjoaa samankaltaisen mutta yksityiskohtaisemman pikaoppaan, joka voi auttaa rajaamaan estimaattorien valikoimaa entisestään (toinen luokittimista käytettävä termi):

![Scikit-learnin ML-kartta](../../../../translated_images/fi/map.e963a6a51349425a.webp)
> Vinkki: [tutustu tähän karttaan verkossa](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ja napsauta reittiä pitkin lukeaksesi dokumentaatiota.

### Suunnitelma

Tästä kartasta on paljon apua, kun tunnet datasi hyvin, sillä voit kulkea sen reittejä pitkin kohti päätöstä:

- Meillä on >50 näytettä
- Haluamme ennustaa luokan
- Meillä on luokiteltua dataa
- Meillä on alle 100 000 näytettä
- ✨ Voimme valita Linear SVC:n
- Jos se ei toimi, koska meillä on numeerista dataa
    - Voimme kokeilla ✨ KNeighbors-luokitinta 
      - Jos se ei toimi, kokeile ✨ SVC:tä ja ✨ ensemble-luokittimia

Tätä reittiä on erittäin hyödyllistä seurata.

## Harjoitus – jaa data

Tätä reittiä seuraten meidän kannattaa aloittaa tuomalla käyttöön joitakin kirjastoja.

1. Tuo tarvittavat kirjastot:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Jaa koulutus- ja testidata:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Älä tasapainota testijoukkoa uudelleen, jotta se sisältää vain alkuperäisiä reseptejä niiden luonnollisessa luokkajakaumassa. SMOTEa tulee käyttää jaon jälkeen vain koulutusdataan, jotta arviointiin ei vuoda tietoa. Alla olevat tulokset ovat esimerkkejä; pisteet voivat vaihdella kirjastoversioiden ja luokittimen satunnaisuuden mukaan.

## Linear SVC -luokitin

Tukivektoriryvästys (SVC) on koneoppimisen menetelmien tukivektorikoneperheen alaluokka (lue lisää näistä alla). Tässä menetelmässä voit valita ytimen, joka määrittää, miten luokat ryhmitellään. C-parametri viittaa regularisointiin, joka säätelee parametrien vaikutusta. Ydin voi olla jokin [useista vaihtoehdoista](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); tässä asetamme sen arvoon 'linear' varmistaaksemme, että käytämme lineaarista SVC:tä. Probability-asetuksen oletusarvo on 'false'; tässä asetamme sen arvoon 'true' todennäköisyysarvioiden keräämiseksi. Asetamme satunnaistustilaksi '0', jotta data sekoitetaan todennäköisyyksien saamiseksi.

### Harjoitus – käytä lineaarista SVC:tä

Aloita luomalla luokittimien taulukko. Lisäät siihen luokittimia vähitellen testauksen edetessä. 

1. Aloita Linear SVC:llä:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Kouluta mallisi Linear SVC:llä ja tulosta raportti:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Tulos on varsin hyvä:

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

## K-Neighbors-luokitin

K-Neighbors kuuluu koneoppimismenetelmien naapuriperheeseen, jota voidaan käyttää sekä ohjattuun että ohjaamattomaan oppimiseen. Tässä menetelmässä luodaan ennalta määritetty määrä pisteitä, joiden ympäriltä kerätään dataa, jotta datan luokkia voidaan ennustaa yleistetysti.

### Harjoitus – käytä K-Neighbors-luokitinta

Edellinen luokitin oli hyvä ja toimi datan kanssa hyvin, mutta ehkä tarkkuutta voisi parantaa. Kokeile K-Neighbors-luokitinta.

1. Lisää rivi luokittimien taulukkoon (lisää pilkku Linear SVC -kohdan perään):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Tulos on hieman huonompi:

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

    ✅ Lue lisää aiheesta [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Tukivektoriluokitin

Tukivektoriluokittimet kuuluvat [tukivektorikoneiden](https://wikipedia.org/wiki/Support-vector_machine) perheeseen. Näitä koneoppimismenetelmiä käytetään luokittelu- ja regressiotehtäviin. SVM:t ”kuvaavat koulutusesimerkit avaruuden pisteiksi” maksimoidakseen kahden luokan välisen etäisyyden. Myöhempi data kuvataan tähän avaruuteen, jotta sen luokka voidaan ennustaa.

### Harjoitus – käytä tukivektoriluokitinta

Yritetään parantaa tarkkuutta hieman tukivektoriluokittimella.

1. Lisää pilkku K-Neighbors-kohdan perään ja lisää sitten tämä rivi:

    ```python
    'SVC': SVC(),
    ```

    Tulos on varsin hyvä!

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

    ✅ Lue lisää aiheesta [tukivektorit](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble-luokittimet

Seurataan reitti loppuun asti, vaikka edellinen testi oli varsin hyvä. Kokeillaan ensemble-luokittimia, erityisesti Random Forestia ja AdaBoostia:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Tulosten avulla voimme vertailla Random Forestia ja AdaBoostia samoilla alkuperäisillä testiresepteillä:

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

✅ Lue lisää aiheesta [ensemble-luokittimet](https://scikit-learn.org/stable/modules/ensemble.html)

Tässä koneoppimismenetelmässä ”yhdistetään useiden perusestimaattorien ennusteet” mallin laadun parantamiseksi. Esimerkissämme käytimme Random Trees -menetelmää ja AdaBoostia. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), keskiarvoistava menetelmä, rakentaa satunnaisuudella höystetyn ”päätöspuiden” ”metsän” ylisovittamisen välttämiseksi. n_estimators parametrin arvoksi asetetaan puiden määrä.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) sovittaa luokittimen tietojoukkoon ja sovittaa sitten sen kopioita samaan tietojoukkoon. Se keskittyy väärin luokiteltujen kohteiden painoihin ja muuttaa sovitusta seuraavaa luokitinta varten, jotta virhe voidaan korjata.

---

## 🚀Haaste

Kaikissa näissä menetelmissä on paljon säädettäviä parametreja. Tutki kunkin menetelmän oletusparametreja ja pohdi, miten niiden säätäminen vaikuttaisi mallin laatuun.

## [Jälkikysely](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Kertaus ja itseopiskelu

Näillä oppitunneilla on paljon erikoistermejä, joten käytä hetki kertaamiseen [tämä luettelo](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) hyödyllisistä termeistä!

## Tehtävä 

[Parametrien kokeilu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->