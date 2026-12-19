# Küche-Klassifikatoren 2

In dieser zweiten Lektion zur Klassifikation lernst du weitere Möglichkeiten kennen, numerische Daten zu klassifizieren. Außerdem erfährst du, welche Auswirkungen die Wahl des einen oder anderen Klassifikators hat.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Voraussetzungen

Wir gehen davon aus, dass du die vorherigen Lektionen abgeschlossen hast und über einen bereinigten Datensatz in deinem `data` Ordner namens _cleaned_cuisines.csv_ im Stammverzeichnis dieses Ordners mit 4 Lektionen verfügst.

### Vorbereitung

Wir haben deine _notebook.ipynb_ Datei mit dem bereinigten Datensatz geladen und ihn in die DataFrames X und y aufgeteilt, die für die Modellerstellung bereitstehen.

## Eine Klassifikationsübersicht

Zuvor hast du die verschiedenen Möglichkeiten kennengelernt, Daten mithilfe des Spickzettels von Microsoft zu klassifizieren. Scikit-learn bietet einen ähnlichen, aber detaillierteren Spickzettel, der dir dabei helfen kann, die Auswahl deiner Schätzer weiter einzugrenzen (ein anderer Begriff für Klassifikatoren):

![ML-Übersicht von Scikit-learn](../../../../translated_images/de/map.e963a6a51349425a.webp)
> Tipp: [sieh dir diese Übersicht online an](https://scikit-learn.org/stable/tutorial/machine_learning_map/) und klicke dich durch den Pfad, um die Dokumentation zu lesen.

### Der Plan

Diese Übersicht ist sehr hilfreich, sobald du deine Daten gut kennst. Du kannst den Pfaden folgen, um zu einer Entscheidung zu gelangen:

- Wir haben >50 Stichproben
- Wir möchten eine Kategorie vorhersagen
- Wir haben beschriftete Daten
- Wir haben weniger als 100.000 Stichproben
- ✨ Wir können einen Linear SVC wählen
- Wenn das nicht funktioniert, können wir es mit unseren numerischen Daten mit Folgendem versuchen:
    - Wir können einen ✨ KNeighbors-Klassifikator ausprobieren 
      - Wenn das nicht funktioniert, probiere ✨ SVC und ✨ Ensemble-Klassifikatoren aus

Diesem hilfreichen Pfad kannst du folgen.

## Übung – Daten aufteilen

Wenn wir diesem Pfad folgen, sollten wir zunächst einige Bibliotheken importieren, die wir verwenden werden.

1. Importiere die benötigten Bibliotheken:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Teile deine Trainings- und Testdaten auf:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Führe kein Resampling für den Testsatz durch, damit er nur Originalrezepte mit ihrer natürlichen Klassenverteilung enthält. SMOTE muss nach der Aufteilung ausschließlich auf die Trainingsdaten angewendet werden, um zu verhindern, dass Informationen in die Auswertung einfließen. Die folgenden Ergebnisse sind Beispiele; die Werte können je nach Bibliotheksversion und Zufälligkeit des Klassifikators variieren.

## Linearer SVC-Klassifikator

Support-Vector-Clustering (SVC) ist eine Untergruppe der Familie der Support-Vector-Machines, einer Gruppe von ML-Techniken (mehr dazu erfährst du weiter unten). Bei dieser Methode kannst du einen „Kernel“ auswählen, der festlegt, wie die Labels gruppiert werden. Der Parameter „C“ steht für „Regularisierung“, die den Einfluss der Parameter reguliert. Der Kernel kann einer von [mehreren](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)sein; hier setzen wir ihn auf „linear“, um einen linearen SVC zu verwenden. Der Standardwert für Probability ist „false“; hier setzen wir ihn auf „true“, um Wahrscheinlichkeitsschätzungen zu erhalten. Wir setzen den Zufallszustand auf „0“, um die Daten zu mischen und Wahrscheinlichkeiten zu erhalten.

### Übung – einen linearen SVC anwenden

Erstelle zunächst ein Array von Klassifikatoren. Du wirst dieses Array beim Testen nach und nach ergänzen. 

1. Beginne mit einem Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Trainiere dein Modell mit dem Linear SVC und gib einen Bericht aus:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Das Ergebnis ist ziemlich gut:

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

## K-Neighbors-Klassifikator

K-Neighbors gehört zur Familie der ML-Methoden für „Nachbarn“, die sowohl für überwachtes als auch für unüberwachtes Lernen verwendet werden können. Bei dieser Methode wird eine vorgegebene Anzahl von Punkten erstellt und es werden Daten um diese Punkte herum gesammelt, sodass verallgemeinerte Labels für die Daten vorhergesagt werden können.

### Übung – den K-Neighbors-Klassifikator anwenden

Der vorherige Klassifikator war gut und funktionierte mit den Daten recht gut, aber vielleicht können wir eine höhere Genauigkeit erzielen. Probiere einen K-Neighbors-Klassifikator aus.

1. Füge deinem Klassifikator-Array eine Zeile hinzu (füge nach dem Linear-SVC-Eintrag ein Komma ein):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Das Ergebnis ist etwas schlechter:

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

    ✅ Erfahre mehr über [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support-Vector-Klassifikator

Support-Vector-Klassifikatoren gehören zur Familie der [Support-Vector-Machines](https://wikipedia.org/wiki/Support-vector_machine) ML-Methoden, die für Klassifikations- und Regressionsaufgaben eingesetzt werden. SVMs „bilden Trainingsbeispiele auf Punkte im Raum ab“, um den Abstand zwischen zwei Kategorien zu maximieren. Nachfolgende Daten werden ebenfalls auf diesen Raum abgebildet, sodass ihre Kategorie vorhergesagt werden kann.

### Übung – einen Support-Vector-Klassifikator anwenden

Versuchen wir, mit einem Support-Vector-Klassifikator eine etwas höhere Genauigkeit zu erreichen.

1. Füge nach dem K-Neighbors-Eintrag ein Komma und anschließend diese Zeile hinzu:

    ```python
    'SVC': SVC(),
    ```

    Das Ergebnis ist ziemlich gut!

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

    ✅ Erfahre mehr über [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble-Klassifikatoren

Folgen wir dem Pfad bis ganz zum Ende, obwohl der vorherige Test recht gut war. Probieren wir einige Ensemble-Klassifikatoren aus, insbesondere Random Forest und AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Mit den Ergebnissen können wir Random Forest und AdaBoost anhand derselben ursprünglichen Testrezepte vergleichen:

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

✅ Erfahre mehr über [Ensemble-Klassifikatoren](https://scikit-learn.org/stable/modules/ensemble.html)

Bei dieser Methode des maschinellen Lernens werden „die Vorhersagen mehrerer Basisschätzer kombiniert“, um die Qualität des Modells zu verbessern. In unserem Beispiel haben wir Random Trees und AdaBoost verwendet. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), ein Durchschnittsverfahren, erstellt einen „Wald“ aus „Entscheidungsbäumen“, die mit Zufälligkeit versehen sind, um eine Überanpassung zu vermeiden. Der n_estimators Parameter gibt die Anzahl der Bäume an.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) passt einen Klassifikator an einen Datensatz an und erstellt anschließend Kopien dieses Klassifikators, die ebenfalls an denselben Datensatz angepasst werden. Dabei liegt der Schwerpunkt auf den Gewichten falsch klassifizierter Elemente; die Anpassung für den nächsten Klassifikator wird verändert, um diese Fehler zu korrigieren.

---

## 🚀 Herausforderung

Jede dieser Techniken verfügt über zahlreiche Parameter, die du anpassen kannst. Informiere dich über die Standardparameter jeder Technik und überlege, was eine Anpassung dieser Parameter für die Qualität des Modells bedeuten würde.

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Wiederholung und Selbststudium

In diesen Lektionen werden viele Fachbegriffe verwendet. Nimm dir also einen Moment Zeit, um [diese Liste](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) nützlicher Begriffe!

## Aufgabe 

[Mit Parametern experimentieren](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->