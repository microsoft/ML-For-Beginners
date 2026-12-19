# Logistische Regression zur Vorhersage von Kategorien

![Infografik zu logistischer und linearer Regression](../../../../translated_images/de/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Diese Lektion ist in R verfügbar!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Einführung

In dieser abschließenden Lektion zur Regression, einer der grundlegenden _klassischen_ ML-Techniken werfen wir einen Blick auf die logistische Regression. Mit dieser Technik lassen sich Muster erkennen, um binäre Kategorien vorherzusagen. Ist diese Süßigkeit Schokolade oder nicht? Ist diese Krankheit ansteckend oder nicht? Wird sich dieser Kunde für dieses Produkt entscheiden oder nicht? 

In dieser Lektion lernst du:

- Eine neue Bibliothek zur Datenvisualisierung
- Techniken für die logistische Regression

✅ Vertiefe dein Verständnis für die Arbeit mit dieser Art von Regression in diesem [Lernmodul](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Voraussetzungen

Nachdem wir mit den Kürbisdaten gearbeitet haben, kennen wir sie gut genug, um zu erkennen, dass es eine binäre Kategorie gibt, mit der wir arbeiten können: `Color`.

Erstellen wir ein logistisches Regressionsmodell, um anhand einiger Variablen vorherzusagen, _welche Farbe ein bestimmter Kürbis wahrscheinlich hat_ (orange 🎃 oder weiß 👻).

> Warum sprechen wir in einer Lektion über Regression über binäre Klassifikation? Nur der sprachlichen Bequemlichkeit halber, denn die logistische Regression ist [eigentlich ein Klassifikationsverfahren](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), wenn auch ein lineares. In der nächsten Lektionsgruppe lernst du weitere Möglichkeiten zur Klassifizierung von Daten kennen.

## Die Fragestellung festlegen

Für unsere Zwecke formulieren wir dies binär: „Weiß“ oder „Nicht weiß“. In unserem Datensatz gibt es auch die Kategorie „gestreift“, aber sie kommt nur selten vor, daher verwenden wir sie nicht. Sobald wir fehlende Werte aus dem Datensatz entfernen, verschwindet sie ohnehin.

> 🎃 Eine lustige Tatsache: Weiße Kürbisse werden manchmal „Geisterkürbisse“ genannt. Sie lassen sich nicht besonders gut schnitzen und sind deshalb nicht so beliebt wie die orangefarbenen, sehen aber cool aus! Wir könnten unsere Frage also auch so umformulieren: „Geist“ oder „kein Geist“. 👻

## Über die logistische Regression

Die logistische Regression unterscheidet sich in einigen wichtigen Punkten von der linearen Regression, die du zuvor kennengelernt hast.

[![ML für Anfänger – Logistische Regression für die Klassifizierung mit maschinellem Lernen verstehen](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Klicke auf das Bild oben, um eine kurze Videoübersicht zur logistischen Regression anzusehen.

### Binäre Klassifikation

Die logistische Regression bietet nicht dieselben Funktionen wie die lineare Regression. Erstere liefert eine Vorhersage zu einer binären Kategorie („weiß oder nicht weiß“) während Letztere kontinuierliche Werte vorhersagen kann, zum Beispiel anhand des Ursprungs eines Kürbisses und des Erntezeitpunkts, _wie stark sein Preis steigen wird_.

![Kürbis-Klassifizierungsmodell](../../../../translated_images/de/pumpkin-classifier.562771f104ad5436.webp)
> Infografik von [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Weitere Klassifikationen

Es gibt weitere Arten der logistischen Regression, darunter die multinomiale und die ordinale Regression:

- **Multinomial**, Dabei gibt es mehr als eine Kategorie – „Orange, Weiß und Gestreift“.
- **Ordinal**, Dabei werden Kategorien geordnet. Das ist nützlich, wenn wir unsere Ergebnisse logisch ordnen möchten, etwa unsere Kürbisse nach einer begrenzten Anzahl von Größen (mini,sm,med,lg,xl,xxl).

![Multinomiale und ordinale Regression](../../../../translated_images/de/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Variablen müssen NICHT korrelieren

Erinnerst du dich daran, dass die lineare Regression mit stärker korrelierten Variablen besser funktionierte? Bei der logistischen Regression ist es umgekehrt – die Variablen müssen nicht zusammenhängen. Das passt zu diesen Daten, die eher schwache Korrelationen aufweisen.

### Du benötigst viele saubere Daten

Die logistische Regression liefert genauere Ergebnisse, wenn du mehr Daten verwendest. Unser kleiner Datensatz ist für diese Aufgabe nicht optimal – behalte das im Hinterkopf.

[![ML für Anfänger – Datenanalyse und -aufbereitung für die logistische Regression](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Klicke auf das Bild oben, um eine kurze Videoübersicht zur Aufbereitung von Daten für die lineare Regression anzusehen

✅ Überlege, welche Datentypen sich gut für die logistische Regression eignen würden

## Übung – Daten bereinigen

Bereinige zunächst die Daten ein wenig, indem du fehlende Werte entfernst und nur einige der Spalten auswählst:

1. Füge den folgenden Code hinzu:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Du kannst jederzeit einen Blick auf deinen neuen DataFrame werfen:

    ```python
    pumpkins.info
    ```

### Visualisierung – kategoriales Diagramm

Inzwischen hast du das [Start-Notebook](./notebook.ipynb) wieder mit Kürbisdaten geladen und bereinigt, sodass ein Datensatz mit einigen Variablen erhalten bleibt, darunter `Color`. Visualisieren wir den DataFrame im Notebook mit einer anderen Bibliothek: [Seaborn](https://seaborn.pydata.org/index.html), das auf Matplotlib aufbaut, das wir zuvor verwendet haben. 

Seaborn bietet einige praktische Möglichkeiten, deine Daten zu visualisieren. Du kannst zum Beispiel die Verteilungen der Daten für jede einzelne `Variety` und `Color` in einem kategorialen Diagramm vergleichen.

1. Erstelle ein solches Diagramm mit der `catplot` Funktion und unseren Kürbisdaten `pumpkins`, und gib für jede Kürbiskategorie eine Farbzuordnung an (orange oder weiß):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Ein Raster visualisierter Daten](../../../../translated_images/de/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Datenvorverarbeitung: Feature- und Label-Kodierung
Unser Kürbisdataset enthält in allen Spalten Zeichenfolgen. Der Umgang mit kategorialen Daten ist für Menschen intuitiv, für Maschinen jedoch nicht. Algorithmen des maschinellen Lernens funktionieren gut mit Zahlen. Deshalb ist die Kodierung ein sehr wichtiger Schritt in der Datenvorverarbeitung: Sie ermöglicht es uns, kategoriale Daten in numerische Daten umzuwandeln, ohne Informationen zu verlieren. Eine gute Kodierung trägt dazu bei, ein gutes Modell zu erstellen.

Für die Feature-Kodierung gibt es zwei Haupttypen von Encodern:

1. Ordinaler Encoder: Er eignet sich für ordinale Variablen, also kategoriale Variablen, deren Daten einer logischen Reihenfolge folgen, wie die `Item Size` Spalte in unserem Datensatz. Er erstellt eine Zuordnung, bei der jede Kategorie durch eine Zahl dargestellt wird, die ihrer Position in der Spalte entspricht.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorialer Encoder: Er eignet sich für nominale Variablen, also kategoriale Variablen, deren Daten keiner logischen Reihenfolge folgen, wie alle Features außer `Item Size` in unserem Datensatz. Dabei wird One-Hot-Encoding verwendet, das heißt, jede Kategorie wird durch eine binäre Spalte dargestellt: Die kodierte Variable hat den Wert 1, wenn der Kürbis zu dieser Variety gehört, andernfalls den Wert 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Anschließend `ColumnTransformer` werden mehrere Encoder in einem einzigen Schritt zusammengeführt und auf die entsprechenden Spalten angewendet.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Für die Kodierung des Labels verwenden wir dagegen die scikit-learn- `LabelEncoder` Klasse, eine Hilfsklasse, die Labels so normalisiert, dass sie nur Werte zwischen 0 und n_classes-1 (hier also 0 und 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
enthalten. Sobald wir die Features und das Label kodiert haben, können wir sie in einem neuen DataFrame zusammenführen `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Welche Vorteile bietet ein ordinaler Encoder für die `Item Size` Spalte?

### Beziehungen zwischen Variablen analysieren

Nachdem wir unsere Daten vorverarbeitet haben, können wir die Beziehungen zwischen den Features und dem Label analysieren, um einen Eindruck davon zu gewinnen, wie gut das Modell das Label anhand der Features vorhersagen kann.
Diese Art der Analyse lässt sich am besten durch die Darstellung der Daten durchführen. Wir verwenden erneut die Seaborn- `catplot` Funktion, um die Beziehungen zwischen `Item Size`,  `Variety` und `Color` in einem kategorialen Diagramm zu visualisieren. Für eine bessere Darstellung der Daten verwenden wir die kodierte `Item Size` Spalte und die nicht kodierte `Variety` Spalte.

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Ein Catplot mit visualisierten Daten](../../../../translated_images/de/pumpkins_catplot_2.87a354447880b388.webp)

### Ein Swarmplot

Da Color eine binäre Kategorie ist (Weiß oder nicht weiß), braucht es einen [speziellen Ansatz](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) zur Visualisierung. Es gibt weitere Möglichkeiten, die Beziehung dieser Kategorie zu anderen Variablen darzustellen. 

Mit Seaborn-Diagrammen kannst du Variablen nebeneinander visualisieren.

1. Probiere einen Swarmplot aus, um die Werteverteilung darzustellen:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Ein Schwarm visualisierter Daten](../../../../translated_images/de/swarm_2.efeacfca536c2b57.webp)

**Achtung**: Der obige Code kann eine Warnung ausgeben, da Seaborn eine so große Anzahl von Datenpunkten nicht in einem Swarmplot darstellen kann. Eine mögliche Lösung ist, die Markergröße mithilfe des Parameters „size“ zu verringern. Beachte jedoch, dass sich dies auf die Lesbarkeit des Diagramms auswirkt.


> **🧮 Zeig mir die Mathematik**
>
> Die logistische Regression beruht auf dem Konzept der „Maximum-Likelihood-Schätzung“ unter Verwendung von [Sigmoidfunktionen](https://wikipedia.org/wiki/Sigmoid_function). Eine „Sigmoidfunktion“ sieht in einem Diagramm wie ein „S“ aus. Sie nimmt einen Wert und bildet ihn auf einen Wert zwischen 0 und 1 ab. Ihre Kurve wird auch „logistische Kurve“ genannt. Ihre Formel sieht so aus:
>
> ![logistische Funktion](../../../../translated_images/de/sigmoid.8b7ba9d095c789cf.webp)
>
> Der Mittelpunkt der Sigmoidfunktion liegt bei x = 0, L ist der maximale Wert der Kurve und k gibt ihre Steilheit an. Ist das Ergebnis der Funktion größer als 0,5, erhält das betreffende Label die Klasse „1“ der binären Auswahl. Andernfalls wird es als „0“ klassifiziert.

## Erstelle dein Modell

Ein Modell für diese binäre Klassifikation zu erstellen, ist in Scikit-learn überraschend einfach.

[![ML für Anfänger – Logistische Regression zur Klassifizierung von Daten](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Klicke auf das Bild oben, um eine kurze Videoübersicht zur Erstellung eines linearen Regressionsmodells anzusehen

1. Wähle die Variablen aus, die du in deinem Klassifikationsmodell verwenden möchtest, und teile die Trainings- und Testdaten auf, indem du Folgendes aufrufst `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Nun kannst du dein Modell trainieren, indem du `fit()` mit deinen Trainingsdaten aufrufst und das Ergebnis ausgibst:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Wirf einen Blick auf die Ergebnisübersicht deines Modells. Dafür ist sie gar nicht schlecht, wenn man bedenkt, dass du nur etwa 1000 Datenzeilen hast:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Besseres Verständnis mithilfe einer Konfusionsmatrix

Du kannst dir zwar eine Ergebnisübersicht [Begriffe](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) ausgeben lassen, indem du die obigen Elemente ausgibst, aber vielleicht lässt sich dein Modell mit einer [Konfusionsmatrix](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) leichter verstehen, denn sie hilft uns dabei, die Leistung des Modells einzuschätzen.

> 🎓 Eine „[Konfusionsmatrix](https://wikipedia.org/wiki/Confusion_matrix)' (oder „Fehlermatrix“) ist eine Tabelle, die die echten und falschen positiven und negativen Vorhersagen deines Modells darstellt und so die Genauigkeit der Vorhersagen beurteilen lässt.

1. Um eine Konfusionsmatrix zu verwenden, rufe `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Wirf einen Blick auf die Konfusionsmatrix deines Modells:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

In Scikit-learn entsprechen die Zeilen der Konfusionsmatrix (Achse 0) den tatsächlichen Labels und die Spalten der (Achse 1) den vorhergesagten Labels.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Was passiert hier? Nehmen wir an, unser Modell soll Kürbisse einer von zwei binären Kategorien zuordnen: „weiß“ und „nicht weiß“.

- Wenn dein Modell einen Kürbis als nicht weiß vorhersagt und er tatsächlich zur Kategorie „nicht weiß“ gehört, nennen wir das ein richtig-negatives Ergebnis. Es wird durch die Zahl oben links dargestellt.
- Wenn dein Modell einen Kürbis als weiß vorhersagt und er tatsächlich zur Kategorie „nicht weiß“ gehört, nennen wir das ein falsch-negatives Ergebnis. Es wird durch die Zahl unten links dargestellt. 
- Wenn dein Modell einen Kürbis als nicht weiß vorhersagt und er tatsächlich zur Kategorie „weiß“ gehört, nennen wir das ein falsch-positives Ergebnis. Es wird durch die Zahl oben rechts dargestellt. 
- Wenn dein Modell einen Kürbis als weiß vorhersagt und er tatsächlich zur Kategorie „weiß“ gehört, nennen wir das ein richtig-positives Ergebnis. Es wird durch die Zahl unten rechts dargestellt.

Wie du dir vielleicht schon gedacht hast, sind möglichst viele richtig-positive und richtig-negative sowie möglichst wenige falsch-positive und falsch-negative Ergebnisse wünschenswert. Das bedeutet, dass das Modell besser abschneidet.

Wie hängt die Konfusionsmatrix mit Präzision und Trefferquote zusammen? Denk daran: Der oben ausgegebene Klassifizierungsbericht zeigte die Präzision (0.85) und die Trefferquote (0.67).

Präzision = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Trefferquote = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ F: Wie hat sich das Modell laut der Konfusionsmatrix geschlagen? A: Nicht schlecht; es gibt viele richtig negative Vorhersagen, aber auch einige falsch negative. 

Sehen wir uns mithilfe der Zuordnung der Konfusionsmatrix noch einmal die Begriffe TP/TN und FP/FN an:

🎓 Präzision: TP/(TP + FP) Der Anteil relevanter Instanzen unter den abgerufenen Instanzen (z. B. welche Labels korrekt klassifiziert wurden)

🎓 Trefferquote: TP/(TP + FN) Der Anteil relevanter Instanzen, die abgerufen wurden, unabhängig davon, ob sie korrekt klassifiziert wurden

🎓 F1-Wert: (2 * Präzision * Trefferquote)/(Präzision + Trefferquote) Ein gewichteter Mittelwert aus Präzision und Trefferquote; der beste Wert ist 1, der schlechteste 0

🎓 Support: Die Anzahl der Vorkommen jedes abgerufenen Labels

🎓 Genauigkeit: (TP + TN)/(TP + TN + FP + FN) Der prozentuale Anteil der Labels, die für eine Stichprobe korrekt vorhergesagt wurden.

🎓 Makro-Durchschnitt: Der ungewichtete Mittelwert der Kennzahlen für jedes Label, ohne das Ungleichgewicht der Labels zu berücksichtigen.

🎓 Gewichteter Durchschnitt: Der Mittelwert der Kennzahlen für jedes Label, wobei das Ungleichgewicht der Labels berücksichtigt wird, indem die Werte nach ihrem Support gewichtet werden (die Anzahl der tatsächlichen Instanzen für jedes Label).

✅ Welche Kennzahl solltest du deiner Meinung nach beobachten, wenn dein Modell weniger falsch negative Vorhersagen machen soll?

## Die ROC-Kurve dieses Modells visualisieren

[![ML für Anfänger – Analyse der Leistung einer logistischen Regression mit ROC-Kurven](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Klicke auf das Bild oben, um eine kurze Videoübersicht zu ROC-Kurven anzusehen

Erstellen wir noch eine Visualisierung, um die sogenannte „ROC“-Kurve zu betrachten:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Zeichne mit Matplotlib die [Receiver-Operating-Characteristic](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) des Modells, kurz ROC. ROC-Kurven werden häufig verwendet, um die Ausgabe eines Klassifikators anhand seiner richtig und falsch positiven Vorhersagen zu betrachten. „ROC-Kurven zeigen typischerweise die Trefferquote auf der Y-Achse und die Falsch-Positiv-Rate auf der X-Achse.“ Daher sind die Steilheit der Kurve und der Abstand zwischen der Mittellinie und der Kurve wichtig: Die Kurve sollte schnell ansteigen und über die Linie hinausgehen. In unserem Fall gibt es zunächst falsch positive Vorhersagen, dann steigt die Linie ordnungsgemäß an und verläuft über der Linie:

![ROC](../../../../translated_images/de/ROC_2.777f20cdfc4988ca.webp)

Verwende abschließend die [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) von Scikit-learn, um die tatsächliche „Fläche unter der Kurve“ zu berechnen (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Das Ergebnis ist `0.9749908725812341`. Da die AUC zwischen 0 und 1 liegt, sollte der Wert möglichst hoch sein: Ein Modell, das zu 100 % korrekte Vorhersagen trifft, hat eine AUC von 1; in diesem Fall ist das Modell _ziemlich gut_. 

In zukünftigen Lektionen zu Klassifikationen lernst du, wie du die Werte deines Modells schrittweise verbessern kannst. Aber fürs Erste: herzlichen Glückwunsch! Du hast diese Lektionen zur Regression abgeschlossen!

---
## 🚀Herausforderung

Bei der logistischen Regression gibt es noch viel mehr zu entdecken! Am besten lernt man jedoch durch Experimentieren. Finde einen Datensatz, der sich für diese Art der Analyse eignet, und erstelle damit ein Modell. Was lernst du dabei? Tipp: Probiere [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) für interessante Datensätze aus.

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Wiederholung und Selbststudium

Lies die ersten Seiten von [dieser Arbeit von Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) über einige praktische Anwendungen der logistischen Regression. Überlege, welche Aufgaben sich besser für den einen oder den anderen Typ der bisher behandelten Regressionsaufgaben eignen. Was wäre am besten geeignet?

## Aufgabe 

[Diese Regression erneut bearbeiten](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->