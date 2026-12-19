# Erste Schritte mit Python und Scikit-learn für Regressionsmodelle

![Zusammenfassung von Regressionen in einer Sketchnote](../../../../translated_images/de/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote von [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Diese Lektion ist auf R verfügbar!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Einführung

In diesen vier Lektionen erfahren Sie, wie Sie Regressionsmodelle erstellen. Wir werden gleich besprechen, wofür sie verwendet werden. Bevor Sie jedoch loslegen, stellen Sie sicher, dass Sie die richtigen Werkzeuge zur Hand haben, um den Prozess zu beginnen!

In dieser Lektion lernen Sie, wie Sie:

- Ihren Computer für lokale Aufgaben des maschinellen Lernens konfigurieren.
- Mit Jupyter Notebooks arbeiten.
- Scikit-learn verwenden und installieren.
- Lineare Regression anhand einer praktischen Übung erkunden.

## Installationen und Konfigurationen

[![ML für Anfänger – Richten Sie Ihre Werkzeuge ein, um Machine-Learning-Modelle zu erstellen](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Klicken Sie auf das Bild oben, um ein kurzes Video anzusehen, in dem die Konfiguration Ihres Computers für ML erklärt wird.

1. **Python installieren**. Stellen Sie sicher, dass [Python](https://www.python.org/downloads/) auf Ihrem Computer installiert ist. Sie werden Python für viele Aufgaben in den Bereichen Data Science und maschinelles Lernen verwenden. Auf den meisten Computersystemen ist Python bereits installiert. Eine Schritt-für-Schritt-Anleitung zur Einrichtung finden Sie im [Python-Tutorial für Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Einige Anwendungen von Python erfordern jedoch eine bestimmte Version der Software, während andere eine andere Version benötigen. Deshalb ist es sinnvoll, in einer [virtuellen Umgebung](https://docs.python.org/3/library/venv.html).

2. **Visual Studio Code installieren**. Stellen Sie sicher, dass Visual Studio Code auf Ihrem Computer installiert ist. Folgen Sie dieser Anleitung, um [Visual Studio Code zu installieren](https://code.visualstudio.com/) für die grundlegende Installation. In diesem Kurs werden Sie Python in Visual Studio Code verwenden. Vielleicht möchten Sie daher lernen, wie Sie [Python in Visual Studio Code verwenden](https://code.visualstudio.com/docs/python/python-tutorial).

   > Machen Sie sich mit Python vertraut, indem Sie diese Sammlung von [Lernmodulen](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Python mit Visual Studio Code einrichten](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Klicken Sie auf das Bild oben, um ein Video anzusehen: Python in VS Code verwenden.

3. **Scikit-learn installieren**, indem Sie [diese Anweisungen](https://scikit-learn.org/stable/install.html). Da Sie Python 3 verwenden müssen, wird die Nutzung einer virtuellen Umgebung empfohlen. Hinweis: Wenn Sie diese Bibliothek auf einem M1 Mac installieren, finden Sie auf der oben verlinkten Seite spezielle Anweisungen.

1. **Jupyter Notebook installieren**. Sie müssen das [Jupyter-Paket installieren](https://pypi.org/project/jupyter/).

## Ihre Entwicklungsumgebung für ML

Sie werden **Notebooks** verwenden, um Ihren Python-Code zu entwickeln und Machine-Learning-Modelle zu erstellen. Dieser Dateityp ist ein gängiges Werkzeug für Data Scientists und lässt sich anhand seines Suffixes oder seiner Dateiendung erkennen `.ipynb`.

Notebooks sind eine interaktive Umgebung, in der Entwickler sowohl programmieren als auch Notizen hinzufügen und den Code dokumentieren können. Das ist besonders hilfreich bei experimentellen oder forschungsorientierten Projekten.

[![ML für Anfänger – Jupyter Notebooks einrichten, um mit der Erstellung von Regressionsmodellen zu beginnen](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Klicken Sie auf das Bild oben, um ein kurzes Video zu dieser Übung anzusehen.

### Übung – mit einem Notebook arbeiten

In diesem Ordner finden Sie die Datei _notebook.ipynb_.

1. Öffnen Sie _notebook.ipynb_ in Visual Studio Code.

   Ein Jupyter-Server wird gestartet und Python 3+ ausgeführt. Im Notebook finden Sie Bereiche, die Sie `run`können – Codeabschnitte. Sie können einen Codeblock ausführen, indem Sie das Symbol auswählen, das wie eine Wiedergabeschaltfläche aussieht.

1. Wählen Sie das `md` Symbol aus, fügen Sie etwas Markdown hinzu und geben Sie den folgenden Text ein: **# Willkommen in Ihrem Notebook**.

   Fügen Sie als Nächstes etwas Python-Code hinzu.

1. Geben Sie **print('hello notebook')** in den Codeblock ein.
1. Wählen Sie den Pfeil aus, um den Code auszuführen.

   Die ausgegebene Anweisung sollte angezeigt werden:

    ```output
    hello notebook
    ```

![VS Code mit geöffnetem Notebook](../../../../translated_images/de/notebook.4a3ee31f396b8832.webp)

Sie können Ihren Code mit Kommentaren ergänzen, um das Notebook selbst zu dokumentieren.

✅ Überlegen Sie kurz, wie sich die Arbeitsumgebung eines Webentwicklers von der eines Data Scientists unterscheidet.

## Mit Scikit-learn loslegen

Nachdem Python nun in Ihrer lokalen Umgebung eingerichtet ist und Sie mit Jupyter Notebooks vertraut sind, machen wir uns auch mit Scikit-learn vertraut (spricht man `sci` wie `science`). Scikit-learn bietet eine [umfangreiche API](https://scikit-learn.org/stable/modules/classes.html#api-ref) , mit der Sie ML-Aufgaben ausführen können.

Laut der [Website](https://scikit-learn.org/stable/getting_started.html)ist „Scikit-learn eine Open-Source-Bibliothek für maschinelles Lernen, die überwachtes und unüberwachtes Lernen unterstützt. Sie bietet außerdem verschiedene Werkzeuge zur Modellanpassung, Datenvorverarbeitung, Modellauswahl und -bewertung sowie viele weitere Hilfsfunktionen.“

In diesem Kurs verwenden Sie Scikit-learn und weitere Werkzeuge, um Machine-Learning-Modelle für Aufgaben zu erstellen, die wir als „traditionelles maschinelles Lernen“ bezeichnen. Neuronale Netze und Deep Learning haben wir bewusst ausgelassen, da diese Themen in unserem kommenden Lehrplan „KI für Anfänger“ besser behandelt werden.

Mit Scikit-learn lassen sich Modelle unkompliziert erstellen und für den Einsatz bewerten. Der Schwerpunkt liegt auf der Verwendung numerischer Daten; außerdem enthält die Bibliothek mehrere vorgefertigte Datensätze, die als Lernwerkzeuge dienen. Darüber hinaus umfasst sie vorgefertigte Modelle, die Lernende ausprobieren können. Sehen wir uns an, wie man vorgefertigte Daten lädt und mit einem integrierten Schätzer anhand einfacher Daten sein erstes ML-Modell mit Scikit-learn erstellt.

## Übung – Ihr erstes Scikit-learn-Notebook

> Dieses Tutorial wurde inspiriert durch das [Beispiel zur linearen Regression](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) auf der Scikit-learn-Website.


[![ML für Anfänger – Ihr erstes lineares Regressionsprojekt in Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Klicken Sie auf das Bild oben, um ein kurzes Video zu dieser Übung anzusehen.

Löschen Sie in der zu dieser Lektion gehörenden Datei _notebook.ipynb_ alle Zellen, indem Sie auf das Papierkorbsymbol klicken.

In diesem Abschnitt arbeiten Sie mit einem kleinen Diabetes-Datensatz, der zu Lernzwecken in Scikit-learn enthalten ist. Stellen Sie sich vor, Sie möchten eine Behandlung für Diabetespatienten testen. Machine-Learning-Modelle könnten Ihnen helfen, anhand von Kombinationen verschiedener Variablen zu bestimmen, welche Patienten besser auf die Behandlung ansprechen würden. Selbst ein sehr einfaches Regressionsmodell könnte bei der Visualisierung Informationen über Variablen offenbaren, die Ihnen bei der Planung Ihrer theoretischen klinischen Studien helfen würden.

✅ Es gibt viele Arten von Regressionsverfahren. Welches Sie wählen, hängt davon ab, nach welcher Antwort Sie suchen. Wenn Sie die wahrscheinliche Körpergröße einer Person eines bestimmten Alters vorhersagen möchten, würden Sie die lineare Regression verwenden, da Sie einen **numerischen Wert**. ermitteln möchten. Wenn Sie herausfinden möchten, ob eine bestimmte Küche als vegan gelten sollte oder nicht, suchen Sie nach einer **Klassenzuordnung** und würden daher die logistische Regression verwenden. Mehr über logistische Regression erfahren Sie später. Überlegen Sie kurz, welche Fragen Sie an Daten stellen können und welches dieser Verfahren dafür am besten geeignet wäre.

Legen wir mit dieser Aufgabe los.

### Bibliotheken importieren

Für diese Aufgabe importieren wir einige Bibliotheken:

- **matplotlib**. ist ein nützliches [Diagrammwerkzeug](https://matplotlib.org/) und wir werden damit ein Liniendiagramm erstellen.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) ist eine nützliche Bibliothek zur Verarbeitung numerischer Daten in Python.
- **sklearn**. Das ist die [Scikit-learn-](https://scikit-learn.org/stable/user_guide.html) Bibliothek.

Importieren Sie einige Bibliotheken, die Sie bei Ihren Aufgaben unterstützen.

1. Fügen Sie die Importe hinzu, indem Sie den folgenden Code eingeben:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Oben importieren Sie `matplotlib`, `numpy` und außerdem importieren Sie `datasets`, `linear_model` sowie `model_selection` aus `sklearn`. `model_selection` wird verwendet, um Daten in Trainings- und Testdatensätze aufzuteilen.

### Der Diabetes-Datensatz

Der integrierte [Diabetes-Datensatz](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) umfasst 442 Datenproben zum Thema Diabetes mit 10 Merkmalvariablen, darunter:

- age: Alter in Jahren
- bmi: Body-Mass-Index
- bp: durchschnittlicher Blutdruck
- s1 tc: T-Zellen (eine Art weißer Blutkörperchen)

✅ Dieser Datensatz enthält das Geschlecht als Merkmalvariable, die für die Diabetesforschung wichtig ist. Viele medizinische Datensätze enthalten diese Art binärer Klassifizierung. Überlegen Sie kurz, wie solche Kategorisierungen bestimmte Teile der Bevölkerung von Behandlungen ausschließen könnten.

Laden Sie nun die Daten X und y.

> 🎓 Denken Sie daran: Dies ist überwachtes Lernen, und wir benötigen ein benanntes Ziel „y“.

Laden Sie in einer neuen Codezelle den Diabetes-Datensatz, indem Sie `load_diabetes()`aufrufen. Die Eingabe `return_X_y=True` signalisiert, dass `X` eine Datenmatrix und `y` das Regressionsziel ist.

1. Fügen Sie einige print-Befehle hinzu, um die Form der Datenmatrix und ihr erstes Element anzuzeigen:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Als Antwort erhalten Sie ein Tupel. Dabei weisen Sie die beiden ersten Werte des Tupels `X` und `y` zu. Erfahren Sie mehr [über Tupel](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Überlegen Sie kurz, wie die Daten mit dem Regressionsziel zusammenhängen. Die lineare Regression sagt Beziehungen zwischen dem Merkmal X und der Zielvariablen y voraus. Können Sie in der Dokumentation das [Ziel](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) für den Diabetes-Datensatz finden? Was zeigt dieser Datensatz angesichts dieses Ziels?

2. Wählen Sie als Nächstes einen Teil dieses Datensatzes aus, den Sie darstellen möchten, indem Sie die dritte Spalte des Datensatzes auswählen. Dazu können Sie den `:` Operator verwenden, um alle Zeilen auszuwählen, und anschließend mithilfe des Index die dritte Spalte auswählen (2). Sie können die Daten auch mit `reshape(n_rows, n_columns)`in ein 2D-Array umformen, wie es für die Darstellung erforderlich ist. Wenn einer der Parameter -1 ist, wird die entsprechende Dimension automatisch berechnet.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Geben Sie jederzeit die Daten aus, um ihre Form zu überprüfen.

3. Da Sie nun Daten für die Darstellung vorbereitet haben, können Sie prüfen, ob eine Maschine dabei helfen kann, eine sinnvolle Trennlinie zwischen den Zahlen in diesem Datensatz zu bestimmen. Dazu müssen Sie sowohl die Daten (X) als auch das Ziel (y) in Test- und Trainingsdatensätze aufteilen. Scikit-learn bietet dafür eine unkomplizierte Möglichkeit: Sie können Ihre Testdaten an einem bestimmten Punkt aufteilen.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Nun können Sie Ihr Modell trainieren! Laden Sie das lineare Regressionsmodell und trainieren Sie es mit Ihren Trainingsdatensätzen X und y, indem Sie `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` ist eine Funktion, die Sie in vielen ML-Bibliotheken wie TensorFlow finden werden

5. Erstellen Sie anschließend mithilfe von Testdaten mit der Funktion eine Vorhersage `predict()`. Diese wird verwendet, um die Linie zwischen den Datengruppen einzuzeichnen

    ```python
    y_pred = model.predict(X_test)
    ```

6. Nun ist es an der Zeit, die Daten in einem Diagramm darzustellen. Matplotlib ist dafür ein sehr nützliches Werkzeug. Erstellen Sie ein Streudiagramm mit allen Testdaten für X und y und verwenden Sie die Vorhersage, um eine Linie an der passendsten Stelle zwischen den Datengruppen des Modells einzuzeichnen.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![ein Streudiagramm mit Datenpunkten zum Thema Diabetes](../../../../translated_images/de/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Überlegen Sie kurz, was hier passiert. Eine gerade Linie verläuft durch viele kleine Datenpunkte – aber was genau bewirkt sie? Können Sie erkennen, wie Sie mithilfe dieser Linie vorhersagen können, wo ein neuer, bisher ungesehener Datenpunkt im Verhältnis zur y-Achse des Diagramms liegen sollte? Versuchen Sie, den praktischen Nutzen dieses Modells in eigenen Worten zu beschreiben.

Herzlichen Glückwunsch! Sie haben Ihr erstes lineares Regressionsmodell erstellt, damit eine Vorhersage erzeugt und diese in einem Diagramm dargestellt!

---
## 🚀 Herausforderung

Stellen Sie eine andere Variable aus diesem Datensatz grafisch dar. Hinweis: Bearbeiten Sie diese Zeile: `X = X[:,2]`. Was können Sie angesichts des Ziels dieses Datensatzes über den Krankheitsverlauf von Diabetes herausfinden?
## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Wiederholung und Selbststudium

In diesem Tutorial haben Sie mit einfacher linearer Regression gearbeitet, nicht mit univariater oder multipler linearer Regression. Lesen Sie etwas über die Unterschiede zwischen diesen Verfahren oder sehen Sie sich [dieses Video an](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Lesen Sie mehr über das Konzept der Regression und überlegen Sie, welche Arten von Fragen mit dieser Technik beantwortet werden können. Bearbeiten Sie dieses [Tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) zur Vertiefung Ihres Verständnisses.

## Aufgabe

[Ein anderer Datensatz](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->