# Klassifikatorer for matkategorier 2

I denne andre leksjonen om klassifisering skal du utforske flere måter å klassifisere numeriske data på. Du vil også lære om konsekvensene av å velge én klassifikator fremfor en annen.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Forutsetning

Vi antar at du har fullført de forrige leksjonene og har et renset datasett i `data` mappen som heter _cleaned_cuisines.csv_ i roten av denne mappen med fire leksjoner.

### Forberedelse

Vi har lastet inn _notebook.ipynb_ -filen din med det rensede datasettet og delt den inn i dataframmene X og y, klare for modellbyggingsprosessen.

## Et klassifiseringskart

Tidligere lærte du om de ulike alternativene du har når du klassifiserer data, ved hjelp av Microsofts jukseark. Scikit-learn tilbyr et lignende, men mer detaljert jukseark som kan hjelpe deg med å snevre inn valget av estimater ytterligere (et annet ord for klassifikatorer):

![ML-kart fra Scikit-learn](../../../../translated_images/no/map.e963a6a51349425a.webp)
> Tips: [besøk dette kartet på nettet](https://scikit-learn.org/stable/tutorial/machine_learning_map/) og klikk deg gjennom stien for å lese dokumentasjonen.

### Planen

Dette kartet er svært nyttig når du har god oversikt over dataene dine, siden du kan «gå» langs stiene for å komme fram til en beslutning:

- Vi har >50 prøver
- Vi vil forutsi en kategori
- Vi har merkede data
- Vi har færre enn 100K prøver
- ✨ Vi kan velge en lineær SVC
- Hvis det ikke fungerer, siden vi har numeriske data
    - kan vi prøve en ✨ KNeighbors-klassifikator 
      - Hvis det ikke fungerer, kan du prøve ✨ SVC og ✨ ensembleklassifikatorer

Dette er en svært nyttig sti å følge.

## Øvelse – del opp dataene

Når vi følger denne stien, bør vi begynne med å importere noen biblioteker vi skal bruke.

1. Importer de nødvendige bibliotekene:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Del opp trenings- og testdataene dine:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

La testsettet være uendret, slik at det bare inneholder opprinnelige oppskrifter med sin naturlige klassefordeling. SMOTE må kjøres etter delingen, kun på treningsdataene, for å unngå datalekkasje i evalueringen. Resultatene nedenfor er eksempler; poengsummene kan variere med bibliotekversjoner og tilfeldighetene i klassifikatoren.

## Lineær SVC-klassifikator

Støttevektorklynging (SVC) er en undergruppe av familien av maskinlæringsteknikker for støttevektormaskiner (les mer om disse nedenfor). Med denne metoden kan du velge en «kjerne» for å bestemme hvordan etikettene skal grupperes. Parameteren «C» viser til «regularisering», som regulerer hvor stor innflytelse parameterne har. Kjernen kan være én av [flere](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); her setter vi den til «linear» for å sikre at vi bruker lineær SVC. Sannsynlighet er som standard satt til «false»; her setter vi den til «true» for å hente sannsynlighetsestimater. Vi setter random_state til «0» for å stokke dataene og få sannsynligheter.

### Øvelse – bruk en lineær SVC

Begynn med å opprette en matrise med klassifikatorer. Du legger gradvis til flere i denne matrisen mens vi tester. 

1. Begynn med en lineær SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Tren modellen med den lineære SVC-en, og skriv ut en rapport:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Resultatet er ganske bra:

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

## K-Neighbors-klassifikator

K-Neighbors tilhører ML-metodenes «neighbors»-familie, som kan brukes både til overvåket og ikke-overvåket læring. Med denne metoden opprettes et forhåndsdefinert antall punkter, og data samles rundt disse punktene slik at generaliserte etiketter kan forutsies for dataene.

### Øvelse – bruk K-Neighbors-klassifikatoren

Den forrige klassifikatoren var god og fungerte bra med dataene, men kanskje vi kan få bedre treffsikkerhet. Prøv en K-Neighbors-klassifikator.

1. Legg til en linje i klassifikatormatrisen (sett et komma etter elementet for lineær SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Resultatet er litt dårligere:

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

    ✅ Les mer om [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Støttevektorklassifikator

Støttevektorklassifikatorer er en del av familien av ML-metoder som kalles [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) og brukes til klassifiserings- og regresjonsoppgaver. SVM-er «avbilder treningseksempler som punkter i et rom» for å maksimere avstanden mellom to kategorier. Senere data avbildes i dette rommet, slik at kategorien deres kan forutsies.

### Øvelse – bruk en støttevektorklassifikator

La oss prøve å få litt bedre treffsikkerhet med en støttevektorklassifikator.

1. Legg til et komma etter K-Neighbors-elementet, og legg deretter til denne linjen:

    ```python
    'SVC': SVC(),
    ```

    Resultatet er ganske bra!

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

    ✅ Les mer om [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensembleklassifikatorer

La oss følge stien helt til enden, selv om den forrige testen var ganske god. La oss prøve noen ensembleklassifikatorer, nærmere bestemt Random Forest og AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Resultatene lar oss sammenligne Random Forest og AdaBoost på de samme opprinnelige testoppskriftene:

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

✅ Les mer om [ensembleklassifikatorer](https://scikit-learn.org/stable/modules/ensemble.html)

Denne metoden innen maskinlæring «kombinerer prediksjonene fra flere grunnestimatorer» for å forbedre modellens kvalitet. I eksemplet vårt brukte vi Random Trees og AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), en gjennomsnittsmetode, bygger en «skog» av «beslutningstrær» tilsatt tilfeldighet for å unngå overtilpasning. Parameteren n_estimators er satt til antallet trær.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) tilpasser en klassifikator til et datasett og tilpasser deretter kopier av klassifikatoren til det samme datasettet. Den legger vekt på elementer som er feilklassifisert, og justerer tilpasningen for den neste klassifikatoren slik at den korrigerer dette.

---

## 🚀Utfordring

Hver av disse teknikkene har mange parametere du kan justere. Undersøk standardverdiene for parameterne i hver teknikk, og tenk over hva det vil bety for modellens kvalitet å justere dem.

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Repetisjon og selvstudium

Det er mye fagspråk i disse leksjonene, så bruk et øyeblikk på å gå gjennom [denne listen](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) med nyttig terminologi!

## Oppgave 

[Lek med parametere](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->