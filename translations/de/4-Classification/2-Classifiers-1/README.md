# Klassifikatoren für Küchen 1

In dieser Lektion verwenden Sie den Datensatz, den Sie in der letzten Lektion gespeichert haben und der aus bereinigten, unausgewogenen Daten zu Küchen besteht.

Sie verwenden diesen Datensatz mit einer Vielzahl von Klassifikatoren, um _eine bestimmte Landesküche anhand einer Gruppe von Zutaten vorherzusagen_. Dabei erfahren Sie mehr darüber, wie Algorithmen für Klassifizierungsaufgaben eingesetzt werden können.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Vorbereitung

Vorausgesetzt, Sie haben [Lektion 1](../1-Introduction/README.md), stellen Sie sicher, dass eine _cleaned_cuisines.csv_ Datei im Stamm `/data` ordner dieser vier Lektionen vorhanden ist.

## Übung – eine Landesküche vorhersagen

1. Arbeiten Sie im Ordner _notebook.ipynb_ dieser Lektion und importieren Sie die Datei zusammen mit der Pandas-Bibliothek:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Die Daten sehen folgendermaßen aus:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Importieren Sie nun mehrere weitere Bibliotheken:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Teilen Sie die X- und y-Koordinaten für das Training in zwei DataFrames auf. `cuisine` kann der DataFrame mit den Labels sein:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Das sieht dann so aus:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Entfernen Sie diese `Unnamed: 0` Spalte und die `cuisine` Spalte und nennen Sie sie `drop()`. Speichern Sie die übrigen Daten als trainierbare Merkmale:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Ihre Merkmale sehen folgendermaßen aus:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Nun können Sie Ihr Modell trainieren!

## Auswahl des Klassifikators

Nachdem Ihre Daten nun bereinigt und für das Training vorbereitet sind, müssen Sie entscheiden, welcher Algorithmus für diese Aufgabe verwendet werden soll. 

Scikit-learn ordnet die Klassifizierung dem überwachten Lernen zu. In dieser Kategorie finden Sie viele Möglichkeiten zur Klassifizierung. [Die Vielfalt](https://scikit-learn.org/stable/supervised_learning.html) ist auf den ersten Blick ziemlich überwältigend. Alle folgenden Methoden umfassen Klassifizierungstechniken:

- Lineare Modelle
- Support Vector Machines
- Stochastischer Gradientenabstieg
- Nächste Nachbarn
- Gaußsche Prozesse
- Entscheidungsbäume
- Ensemble-Methoden (Voting Classifier)
- Multiklassen- und Mehrfachausgabealgorithmen (Multiklassen- und Multilabel-Klassifizierung, Multiklassen-Mehrfachausgabe-Klassifizierung)

> Sie können auch [neuronale Netze zur Klassifizierung von Daten verwenden](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), aber das geht über den Rahmen dieser Lektion hinaus.

### Welchen Klassifikator sollten Sie wählen?

Welchen Klassifikator sollten Sie also wählen? Oft ist es sinnvoll, mehrere auszuprobieren und nach einem guten Ergebnis zu suchen. Scikit-learn bietet einen [direkten Vergleich](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) anhand eines erstellten Datensatzes. Dabei werden KNeighbors, SVC auf zwei Arten, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB und QuadraticDiscrinationAnalysis verglichen und die Ergebnisse visualisiert: 

![Vergleich von Klassifikatoren](../../../../translated_images/de/comparison.edfab56193a85e7f.webp)
> Diagramme aus der Dokumentation von Scikit-learn

> AutoML löst dieses Problem elegant, indem es diese Vergleiche in der Cloud durchführt und Ihnen so ermöglicht, den besten Algorithmus für Ihre Daten auszuwählen. Probieren Sie es [hier](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Ein besserer Ansatz

Besser als wildes Raten ist es jedoch, sich an den Empfehlungen dieses herunterladbaren [ML-Spickzettels](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)zu orientieren. Hier sehen wir, dass es für unser Multiklassenproblem mehrere Möglichkeiten gibt:

![Spickzettel für Multiklassenprobleme](../../../../translated_images/de/cheatsheet.07a475ea444d2223.webp)
> Ein Ausschnitt aus Microsofts Algorithmus-Spickzettel mit Optionen für die Multiklassen-Klassifizierung

✅ Laden Sie diesen Spickzettel herunter, drucken Sie ihn aus und hängen Sie ihn an die Wand!

### Überlegungen

Sehen wir uns an, ob wir anhand der gegebenen Einschränkungen verschiedene Ansätze durchdenken können:

- **Neuronale Netze sind zu aufwendig**. Angesichts unseres sauberen, aber kleinen Datensatzes und der Tatsache, dass wir das Training lokal in Notebooks ausführen, sind neuronale Netze für diese Aufgabe zu aufwendig.
- **Ein Zweiklassen-Klassifikator benötigt eine Multiklassenstrategie**. Wir können One-vs-Rest verwenden, um für jede Küche einen binären Klassifikator gegen alle anderen zu trainieren.
- **Entscheidungsbaum oder logistische Regression könnten funktionieren**. Ein Entscheidungsbaum oder eine logistische Regression für Multiklassendaten könnte funktionieren. 
- **Multiklassen-Boosting-Entscheidungsbäume lösen ein anderes Problem**. Der Multiklassen-Boosting-Entscheidungsbaum eignet sich am besten für nichtparametrische Aufgaben, z. B. zum Erstellen von Rangfolgen, und ist daher für uns nicht geeignet.

### Scikit-learn verwenden 

Wir verwenden Scikit-learn, um unsere Daten zu analysieren. Es gibt jedoch viele Möglichkeiten, die logistische Regression in Scikit-learn einzusetzen. Sehen Sie sich die [zu übergebenden Parameter](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Wir müssen eine Multiklassenstrategie und einen `solver` auswählen, wenn wir Scikit-learn mit der logistischen Regression beauftragen. Der Solver bestimmt, welcher Algorithmus zum Anpassen des Modells verwendet wird. Der `multi_class` Parameter wurde in Scikit-learn 1.5 als veraltet markiert und inzwischen entfernt. Daher verwenden wir `OneVsRestClassifier` zur expliziten Auswahl der One-vs-Rest-Strategie.

Laut Dokumentation verwendet der Trainingsalgorithmus im Multiklassenfall:

- **das One-vs-Rest- (OvR-) Schema** wenn `LogisticRegression` in [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)eingebettet ist. Dabei wird ein binärer Klassifikator pro Klasse trainiert, sodass wir den `liblinear` Solver verwenden können, der nur die binäre Klassifizierung unterstützt.
- **den multinomialen Kreuzentropieverlust** wenn `LogisticRegression` direkt mit einem Solver verwendet wird, der die Multiklassen-Klassifizierung unterstützt, etwa `lbfgs`, `sag`, `saga`oder `newton-cg`.

> 🎓 Das „Schema“ kann hier entweder „ovr“ ( (One-vs-Rest) ) oder „multinomial“ sein. Da die logistische Regression eigentlich für die binäre Klassifizierung ausgelegt ist, ermöglichen diese Schemata eine bessere Verarbeitung von Multiklassen-Klassifizierungsaufgaben. [Quelle](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 Der „Solver“ ist definiert als „der im Optimierungsproblem zu verwendende Algorithmus“. [Quelle](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn bietet diese Tabelle, um zu erläutern, wie Solver mit unterschiedlichen Herausforderungen umgehen, die sich aus verschiedenen Arten von Datenstrukturen ergeben:

![Solver](../../../../translated_images/de/solvers.5fc648618529e627.webp)

## Übung – Daten aufteilen

Für unseren ersten Trainingsversuch können wir uns auf die logistische Regression konzentrieren, da Sie diese kürzlich in einer vorherigen Lektion kennengelernt haben.
Teilen Sie Ihre Daten in Trainings- und Testgruppen auf, indem Sie `train_test_split()`aufrufen und mit `stratify`die Klassenverhältnisse beibehalten. Wenden Sie SMOTE anschließend nur auf die Trainingsdaten an:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Nehmen Sie niemals eine Neuabtastung des Testsatzes vor: Er sollte nur Originalrezepte mit ihrer natürlichen Klassenverteilung enthalten. Wird SMOTE vor der Aufteilung angewendet, gelangen Informationen zwischen Trainings- und Testsatz hinüber, was die Bewertungswerte künstlich erhöhen kann.

## Übung – logistische Regression anwenden

Da Sie den Multiklassenfall verwenden, müssen Sie auswählen, welches _Schema_ und welchen _Solver_ Sie verwenden möchten. Betten Sie LogisticRegression in OneVsRestClassifier ein und verwenden Sie den **liblinear-** Solver für das Training.

1. Erstellen Sie eine One-vs-Rest-logistische-Regression mit dem Solver `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Probieren Sie einen anderen Solver aus, zum Beispiel `lbfgs`, der häufig standardmäßig eingestellt ist.

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Du kannst dieses Modell in Aktion erleben, indem du eine Datenzeile testest (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Das Ergebnis wird ausgegeben:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Probiere eine andere Zeilennummer aus und überprüfe die Ergebnisse

1. Wenn du tiefer einsteigen möchtest, kannst du die Genauigkeit dieser Vorhersage überprüfen:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Das Ergebnis wird ausgegeben – koreanische Küche ist die beste Schätzung des Modells, und die Wahrscheinlichkeit ist hoch:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Weitere Details erhältst du, indem du wie in den Lektionen zur Regression einen Klassifizierungsbericht ausgibst:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | Präzision | Trefferquote | F1-Wert | Anzahl |
    | ------------ | --------- | ------ | -------- | ------- |
    | chinesisch      | 0.72      | 0.71   | 0.72     | 133     |
    | indisch       | 0.92      | 0.95   | 0.94     | 179     |
    | japanisch     | 0.62      | 0.68   | 0.65     | 96      |
    | koreanisch       | 0.85      | 0.77   | 0.81     | 240     |
    | thailändisch         | 0.70      | 0.77   | 0.73     | 87      |
    | Genauigkeit     |           |        | 0.79     | 735     |
    | Makro-Durchschnitt    | 0.76      | 0.78   | 0.77     | 735     |
    | gewichteter Durchschnitt | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Herausforderung

In dieser Lektion hast du deine bereinigten Daten verwendet, um ein Machine-Learning-Modell zu erstellen, das anhand einer Reihe von Zutaten eine nationale Küche vorhersagen kann. Nimm dir etwas Zeit, um die zahlreichen Optionen von Scikit-learn zur Klassifizierung von Daten durchzusehen. Beschäftige dich näher mit dem Konzept des „Solver“, um zu verstehen, was im Hintergrund geschieht.

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Wiederholung und Selbststudium

Befasse dich etwas näher mit der Mathematik hinter der logistischen Regression in [dieser Lektion](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Aufgabe 

[Untersuche die Solver](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->