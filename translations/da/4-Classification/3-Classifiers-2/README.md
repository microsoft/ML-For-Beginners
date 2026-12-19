# Køkkenklassifikatorer 2

I denne anden lektion om klassifikation kan du udforske flere måder at klassificere numeriske data på. Du lærer også om konsekvenserne af at vælge én klassifikator frem for en anden.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Forudsætninger

Vi går ud fra, at du har gennemført de foregående lektioner og har et renset datasæt i din `data` mappe kaldet _cleaned_cuisines.csv_ i roden af denne mappe med 4 lektioner.

### Forberedelse

Vi har indlæst din _notebook.ipynb_ fil med det rensede datasæt og har opdelt det i dataframesene X og y, klar til modelopbygningsprocessen.

## Et klassifikationskort

Tidligere lærte du om de forskellige muligheder, du har, når du klassificerer data ved hjælp af Microsofts snydeark. Scikit-learn tilbyder et lignende, men mere detaljeret snydeark, som yderligere kan hjælpe med at indsnævre valget af estimatorer (et andet ord for klassifikatorer):

![ML-kort fra Scikit-learn](../../../../translated_images/da/map.e963a6a51349425a.webp)
> Tip: [besøg dette kort online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) og klik dig gennem stien for at læse dokumentationen.

### Planen

Dette kort er meget nyttigt, når du har et klart overblik over dine data, da du kan 'gå' ad stierne frem til en beslutning:

- Vi har >50 eksempler
- Vi vil forudsige en kategori
- Vi har mærkede data
- Vi har færre end 100.000 eksempler
- ✨ Vi kan vælge en Linear SVC
- Hvis det ikke virker, da vi har numeriske data
    - kan vi prøve en ✨ KNeighbors Classifier 
      - Hvis det ikke virker, så prøv ✨ SVC og ✨ Ensemble Classifiers

Dette er en meget nyttig sti at følge.

## Øvelse – opdel dataene

Når vi følger denne sti, bør vi starte med at importere nogle biblioteker, vi kan bruge.

1. Importér de nødvendige biblioteker:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Opdel dine trænings- og testdata:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Behold testsættet uden resampling, så det kun indeholder originale opskrifter med deres naturlige klassefordeling. SMOTE skal køres efter opdelingen og kun på træningsdataene for at undgå datalækage i evalueringen. Resultaterne nedenfor er eksempler; resultaterne kan variere afhængigt af biblioteksversioner og klassifikatorens tilfældighed.

## Linear SVC-klassifikator

Support-Vector-klyngedannelse (SVC) er en underkategori af familien af ML-teknikker kaldet Support-Vector Machines (læs mere om disse nedenfor). Med denne metode kan du vælge en 'kernel' for at bestemme, hvordan etiketterne skal grupperes. Parameteren 'C' henviser til 'regularisering', som regulerer parametrenes indflydelse. Kernen kan være en af [flere](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); her indstiller vi den til 'linear' for at sikre, at vi udnytter Linear SVC. Sandsynlighed er som standard 'false'; her indstiller vi den til 'true' for at indsamle sandsynlighedsestimater. Vi indstiller random state til '0' for at blande dataene og få sandsynligheder.

### Øvelse – anvend en Linear SVC

Start med at oprette et array af klassifikatorer. Du føjer løbende flere til dette array, mens vi tester. 

1. Start med en Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Træn din model med Linear SVC, og udskriv en rapport:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Resultatet er ret godt:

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

K-Neighbors hører til familien af ML-metoder kaldet "neighbors", som kan bruges til både overvåget og ikke-overvåget læring. Med denne metode oprettes et foruddefineret antal punkter, og data indsamles omkring disse punkter, så der kan forudsiges generaliserede etiketter for dataene.

### Øvelse – anvend K-Neighbors-klassifikatoren

Den foregående klassifikator var god og fungerede fint med dataene, men måske kan vi opnå en bedre nøjagtighed. Prøv en K-Neighbors-klassifikator.

1. Føj en linje til dit array af klassifikatorer (tilføj et komma efter Linear SVC-elementet):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Resultatet er lidt dårligere:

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

    ✅ Læs om [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector-klassifikatorer er en del af familien af ML-metoder kaldet [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) som bruges til klassifikations- og regressionsopgaver. SVM'er "afbilder træningseksempler som punkter i et rum" for at maksimere afstanden mellem to kategorier. Efterfølgende data afbildes i dette rum, så kategorien kan forudsiges.

### Øvelse – anvend en Support Vector Classifier

Lad os prøve at opnå en lidt bedre nøjagtighed med en Support Vector Classifier.

1. Tilføj et komma efter K-Neighbors-elementet, og tilføj derefter denne linje:

    ```python
    'SVC': SVC(),
    ```

    Resultatet er ganske godt!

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

    ✅ Læs om [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble-klassifikatorer

Lad os følge stien helt til enden, selvom den foregående test var ganske god. Lad os prøve nogle 'Ensemble Classifiers', specifikt Random Forest og AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Resultaterne gør det muligt for os at sammenligne Random Forest og AdaBoost på de samme originale testopskrifter:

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

✅ Læs om [Ensemble-klassifikatorer](https://scikit-learn.org/stable/modules/ensemble.html)

Denne metode inden for maskinlæring "kombinerer forudsigelserne fra flere grundlæggende estimatorer" for at forbedre modellens kvalitet. I vores eksempel brugte vi Random Trees og AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), en gennemsnitsmetode, opbygger en 'skov' af 'beslutningstræer' med tilfældighed for at undgå overtilpasning. Parameteren n_estimators angiver antallet af træer.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) tilpasser en klassifikator til et datasæt og tilpasser derefter kopier af denne klassifikator til det samme datasæt. Den fokuserer på vægtene for elementer, der er klassificeret forkert, og justerer tilpasningen for den næste klassifikator, så fejlen rettes.

---

## 🚀Udfordring

Hver af disse teknikker har et stort antal parametre, som du kan justere. Undersøg standardværdierne for parametrene i hver teknik, og overvej, hvad det vil betyde for modellens kvalitet at justere dem.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Gennemgang og selvstudium

Der er mange fagudtryk i disse lektioner, så brug et øjeblik på at gennemgå [denne liste](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) med nyttige begreber!

## Opgave 

[Afprøvning af parametre](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->