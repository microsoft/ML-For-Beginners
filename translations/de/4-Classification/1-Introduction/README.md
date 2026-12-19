# Einführung in die Klassifikation

In diesen vier Lektionen erkundest du einen grundlegenden Schwerpunkt des klassischen maschinellen Lernens – _Klassifikation_. Wir zeigen dir anhand eines Datensatzes zu all den großartigen Küchen Asiens und Indiens, wie verschiedene Klassifikationsalgorithmen eingesetzt werden. Hoffentlich hast du Hunger!

![nur eine Prise!](../../../../translated_images/de/pinch.1b035ec9ba7e0d40.webp)

> Feiere in diesen Lektionen die Küchen Asiens! Bild von [Jen Looper](https://twitter.com/jenlooper)

Klassifikation ist eine Form des [überwachten Lernens](https://wikipedia.org/wiki/Supervised_learning) und hat viel mit Regressionstechniken gemeinsam. Wenn es beim maschinellen Lernen darum geht, mithilfe von Datensätzen Werte oder Bezeichnungen für Dinge vorherzusagen, fällt die Klassifikation im Allgemeinen in zwei Gruppen: _binäre Klassifikation_ und _Mehrklassenklassifikation_.

[![Einführung in die Klassifikation](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Klicke auf das Bild oben, um ein Video anzusehen: John Guttag vom MIT führt in die Klassifikation ein

Zur Erinnerung:

- **Lineare Regression** half dir dabei, Beziehungen zwischen Variablen vorherzusagen und genau zu bestimmen, wo ein neuer Datenpunkt im Verhältnis zu dieser Linie liegen würde. So könntest du zum Beispiel vorhersagen, _wie viel ein Kürbis im September im Vergleich zum Dezember kosten würde_, zum Beispiel.
- **Logistische Regression** half dir dabei, „binäre Kategorien“ zu entdecken: Bei diesem Preis, _ist dieser Kürbis orange oder nicht orange_?

Bei der Klassifikation werden verschiedene Algorithmen eingesetzt, um auf andere Weise die Bezeichnung oder Klasse eines Datenpunkts zu bestimmen. Arbeiten wir mit diesen Küchendaten und finden wir heraus, ob wir anhand einer Gruppe von Zutaten die Herkunftsküche bestimmen können.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Diese Lektion ist in R verfügbar!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Einführung

Klassifikation gehört zu den grundlegenden Tätigkeiten von Machine-Learning-Forschenden und Data Scientists. Von der einfachen Klassifikation eines binären Werts („Ist diese E-Mail Spam oder nicht?“), bis hin zu komplexer Bildklassifikation und -segmentierung mithilfe von Computer Vision ist es immer nützlich, Daten in Klassen einteilen und Fragen dazu stellen zu können.

Wissenschaftlicher ausgedrückt erstellt deine Klassifikationsmethode ein Vorhersagemodell, mit dem du die Beziehung zwischen Eingabevariablen und Ausgabevariablen abbilden kannst.

![binäre Klassifikation vs. Mehrklassenklassifikation](../../../../translated_images/de/binary-multiclass.b56d0c86c81105a6.webp)

> Binäre und Mehrklassenprobleme, mit denen Klassifikationsalgorithmen umgehen müssen. Infografik von [Jen Looper](https://twitter.com/jenlooper)

Bevor wir damit beginnen, unsere Daten zu bereinigen, zu visualisieren und für unsere Aufgaben des maschinellen Lernens aufzubereiten, wollen wir uns ansehen, auf welche Weise maschinelles Lernen zur Klassifikation von Daten eingesetzt werden kann.

Abgeleitet aus der [Statistik](https://wikipedia.org/wiki/Statistical_classification), bei der Klassifikation mit klassischem maschinellem Lernen werden Merkmale verwendet, etwa `smoker`, `weight`, und `age` um die _Wahrscheinlichkeit, an Krankheit X zu erkranken_. Als überwachte Lerntechnik, ähnlich den Regressionsübungen, die du zuvor durchgeführt hast, verwendet der ML-Algorithmus deine beschrifteten Daten, um Klassen zu klassifizieren und vorherzusagen (oder „Merkmale“) eines Datensatzes und sie einer Gruppe oder einem Ergebnis zuzuordnen.

✅ Stell dir einen Moment lang einen Datensatz zu verschiedenen Küchen vor. Welche Frage könnte ein Mehrklassenmodell beantworten? Und welche ein binäres Modell? Was wäre, wenn du herausfinden möchtest, ob Bockshornklee wahrscheinlich in einer bestimmten Küche verwendet wird? Oder ob du aus einem Einkaufskorb voller Sternanis, Artischocken, Blumenkohl und Meerrettich ein typisches indisches Gericht zubereiten könntest?

[![Verrückte geheimnisvolle Körbe](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Klicke auf das Bild oben, um ein Video anzusehen. Das ganze Konzept der Sendung „Chopped“ dreht sich um den „Mystery Basket“, in dem Köchinnen und Köche aus einer zufälligen Auswahl an Zutaten ein Gericht zubereiten müssen. Ein ML-Modell hätte dabei sicher geholfen!

## Hallo, „Klassifikator“

Die Frage, die wir zu diesem Küchendatensatz stellen möchten, ist eigentlich eine **Mehrklassenfrage**, da wir mit mehreren möglichen nationalen Küchen arbeiten. Zu welcher dieser vielen Klassen passt ein bestimmter Satz von Zutaten?

Scikit-learn bietet verschiedene Algorithmen zur Klassifikation von Daten, je nachdem, welche Art von Problem du lösen möchtest. In den nächsten beiden Lektionen lernst du einige dieser Algorithmen kennen.

## Übung – Daten bereinigen und ausbalancieren

Die erste Aufgabe vor Beginn dieses Projekts besteht darin, deine Daten zu bereinigen und herauszufinden, wie du sie **ausbalancieren** kannst. Beginne mit der leeren Datei _notebook.ipynb_ im Stammverzeichnis dieses Ordners.

Als Erstes musst du [imblearn](https://imbalanced-learn.org/stable/)installieren. Dies ist ein Scikit-learn-Paket, mit dem du die Daten besser ausbalancieren kannst (Mehr über diese Aufgabe erfährst du gleich).

1. Um `imblearn`zu installieren, führe Folgendes aus `pip install`:

    ```python
    pip install imblearn
    ```

1. Importiere die Pakete, die du zum Importieren und Visualisieren deiner Daten benötigst, und importiere außerdem `SMOTE` aus `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Jetzt bist du bereit, die Daten als Nächstes zu importieren und einzulesen.

1. Als Nächstes importierst du die Daten:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Mit `read_csv()` wird der Inhalt der CSV-Datei eingelesen _cusines.csv_ und in der Variablen `df`.

1. Überprüfe die Form der Daten:

    ```python
    df.head()
    ```

   Die ersten fünf Zeilen sehen so aus:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Rufe die Informationen zu diesen Daten ab, indem du Folgendes aufrufst `info()`:

    ```python
    df.info()
    ```

    Deine Ausgabe sieht ungefähr so aus:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Übung – Küchen kennenlernen

Jetzt wird es interessanter. Finden wir heraus, wie die Daten auf die verschiedenen Küchen verteilt sind 

1. Stelle die Daten als Balkendiagramm dar, indem du Folgendes aufrufst `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![Verteilung der Küchendaten](../../../../translated_images/de/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Finde heraus, wie viele Daten für jede Küche verfügbar sind, und gib sie aus:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    Die Ausgabe sieht etwa so aus:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Zutaten entdecken

Jetzt kannst du tiefer in die Daten eintauchen und herausfinden, welche Zutaten für die verschiedenen Küchen typisch sind. Du solltest wiederkehrende Daten entfernen, die die Küchen schwer unterscheidbar machen. Sehen wir uns dieses Problem also genauer an.

1. Erstelle eine Funktion `create_ingredient()` in Python, um einen Zutaten-DataFrame zu erstellen. Diese Funktion entfernt zunächst eine nicht hilfreiche Spalte und sortiert die Zutaten nach ihrer Häufigkeit:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Jetzt kannst du diese Funktion verwenden, um dir einen Überblick über die zehn beliebtesten Zutaten je Küche zu verschaffen.

1. Rufe `create_ingredient()` auf und erstelle ein Diagramm mit dem Aufruf von `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thailändische Küche](../../../../translated_images/de/thai.0269dbab2e78bd38.webp)

1. Gehe genauso mit den Daten zur japanischen Küche vor:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japanische Küche](../../../../translated_images/de/japanese.30260486f2a05c46.webp)

1. Nun zu den chinesischen Zutaten:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![chinesische Küche](../../../../translated_images/de/chinese.e62cafa5309f111a.webp)

1. Stelle die indischen Zutaten als Diagramm dar:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indische Küche](../../../../translated_images/de/indian.2c4292002af1a1f9.webp)

1. Erstelle schließlich ein Diagramm der koreanischen Zutaten:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![koreanische Küche](../../../../translated_images/de/korean.4a4f0274f3d9805a.webp)

1. Entferne nun die häufigsten Zutaten, die verschiedene Küchen schwer unterscheidbar machen, indem du Folgendes aufrufst `drop()`: 

   Alle lieben Reis, Knoblauch und Ingwer!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Datensatz ausbalancieren

Nachdem du die Daten bereinigt hast, verwende [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) – „Synthetic Minority Over-sampling Technique“ (synthetisches Oversampling der Minderheitsklasse) –, um sie auszubalancieren.

Dies ist nur eine Demonstration: Wir speichern die bereinigten Originaldaten, nicht diese synthetischen Stichproben. In den nächsten Lektionen teilst du die Daten zuerst auf und wendest SMOTE nur auf den Trainingsdatensatz an. Ein Resampling vor der Aufteilung führt zu einem Informationsleck zwischen Trainings- und Teststichproben und kann die Bewertungswerte künstlich erhöhen. Der Testdatensatz sollte ausschließlich Originalstichproben mit ihrer natürlichen Klassenverteilung enthalten. Verwende für die Kreuzvalidierung eine `imblearn` Pipeline, damit SMOTE nur innerhalb jedes Trainings-Folds ausgeführt wird.

1. Rufe `fit_resample()`auf. Mit dieser Strategie werden durch Interpolation neue Stichproben erzeugt.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Wenn du deine Daten ausbalancierst, erzielst du bei der Klassifikation bessere Ergebnisse. Betrachte einmal eine binäre Klassifikation. Wenn die meisten deiner Daten zu einer Klasse gehören, wird ein ML-Modell diese Klasse häufiger vorhersagen, einfach weil dafür mehr Daten vorhanden sind. Durch das Ausbalancieren der Daten kannst du Schieflagen ausgleichen und dieses Ungleichgewicht verringern. 

1. Jetzt kannst du die Anzahl der Bezeichnungen pro Zutat überprüfen:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Deine Ausgabe sieht etwa so aus:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Die Daten sind schön sauber, ausbalanciert und sehr lecker! 

1. Als letzten Schritt fügst du die ursprünglichen Bezeichnungen und die bereinigten Merkmale zusammen und bewahrst dabei die unausbalancierten Daten für spätere Lektionen auf:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Du kannst dir die Daten noch einmal ansehen, indem du `cleaned_df.head()` und `cleaned_df.info()`verwendest. Speichere eine Kopie dieser Daten für spätere Lektionen:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Diese frische CSV-Datei findest du jetzt im Stammverzeichnis des Datenordners.

---

## 🚀Herausforderung

Dieser Lehrplan enthält mehrere interessante Datensätze. Durchsuche die `data` Ordner und schau nach, ob sie Datensätze enthalten, die sich für eine binäre oder Mehrklassenklassifikation eignen würden. Welche Fragen würdest du zu diesem Datensatz stellen?

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Wiederholung und Selbststudium

Sieh dir die API von SMOTE an. Für welche Anwendungsfälle eignet sie sich am besten? Welche Probleme löst sie?

## Aufgabe 

[Klassifikationsmethoden erkunden](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->