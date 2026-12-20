# Eine Web-App zur Nutzung eines ML-Modells erstellen

In dieser Lektion trainierst du ein ML-Modell mit einem Datensatz, der nicht von dieser Welt ist: _UFO-Sichtungen im vergangenen Jahrhundert_, aus der Datenbank von NUFORC stammen.

Du lernst:

- Wie man ein trainiertes Modell „pickelt“
- Wie man dieses Modell in einer Flask-App verwendet

Wir verwenden weiterhin Notebooks, um Daten zu bereinigen und unser Modell zu trainieren. Du kannst noch einen Schritt weiter gehen und erkunden, wie man ein Modell sozusagen „in freier Wildbahn“ einsetzt: in einer Web-App.

Dazu musst du eine Web-App mit Flask erstellen.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Eine App erstellen

Es gibt verschiedene Möglichkeiten, Web-Apps zu erstellen, die Machine-Learning-Modelle verwenden. Deine Webarchitektur kann beeinflussen, wie dein Modell trainiert wird. Stell dir vor, du arbeitest in einem Unternehmen, in dem die Data-Science-Gruppe ein Modell trainiert hat, das du in einer App verwenden sollst.

### Überlegungen

Es gibt viele Fragen, die du dir stellen musst:

- **Ist es eine Web-App oder eine mobile App?** Wenn du eine mobile App entwickelst oder das Modell in einem IoT-Kontext verwenden musst, kannst du [TensorFlow Lite](https://www.tensorflow.org/lite/) verwenden und das Modell in einer Android- oder iOS-App einsetzen.
- **Wo wird sich das Modell befinden?** In der Cloud oder lokal?
- **Offline-Unterstützung.** Muss die App offline funktionieren?
- **Mit welcher Technologie wurde das Modell trainiert?** Die gewählte Technologie kann beeinflussen, welche Tools du verwenden musst.
    - **TensorFlow verwenden.** Wenn du beispielsweise ein Modell mit TensorFlow trainierst, bietet dieses Ökosystem die Möglichkeit, ein TensorFlow-Modell für die Verwendung in einer Web-App zu konvertieren, indem du [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch verwenden.** Wenn du ein Modell mit einer Bibliothek wie [PyTorch](https://pytorch.org/), hast du die Möglichkeit, es im [ONNX](https://onnx.ai/) (Open Neural Network Exchange) -Format für JavaScript-Web-Apps zu exportieren, die [Onnx Runtime](https://www.onnxruntime.ai/)verwenden können. Diese Option wird in einer zukünftigen Lektion anhand eines mit Scikit-learn trainierten Modells behandelt.
    - **Lobe.ai oder Azure Custom Vision verwenden.** Wenn du ein ML-SaaS-System verwendest (Software as a Service) wie [Lobe.ai](https://lobe.ai/) oder [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) zum Trainieren eines Modells verwendest, bietet diese Art von Software Möglichkeiten, das Modell für viele Plattformen zu exportieren. Dazu gehört auch die Erstellung einer maßgeschneiderten API, die deine Online-Anwendung in der Cloud abfragen kann.

Du kannst auch eine vollständige Flask-Web-App erstellen, die das Modell selbst in einem Webbrowser trainieren kann. Das lässt sich auch mit TensorFlow.js in einer JavaScript-Umgebung umsetzen.

Da wir für unsere Zwecke mit Python-basierten Notebooks gearbeitet haben, sehen wir uns die Schritte an, mit denen du ein trainiertes Modell aus einem solchen Notebook in ein Format exportierst, das eine mit Python erstellte Web-App lesen kann.

## Werkzeuge

Für diese Aufgabe benötigst du zwei Werkzeuge: Flask und Pickle. Beide laufen unter Python.

✅ Was ist [Flask](https://palletsprojects.com/p/flask/)? Flask wird von seinen Entwicklern als „Microframework“ bezeichnet und bietet grundlegende Funktionen für Web-Frameworks mit Python sowie eine Template-Engine zum Erstellen von Webseiten. Sieh dir [dieses Learn-Modul](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) an, um das Erstellen von Anwendungen mit Flask zu üben.

✅ Was ist [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 ist ein Python-Modul, das die Struktur eines Python-Objekts serialisiert und deserialisiert. Wenn du ein Modell „pickelst“, serialisierst oder verflachst du seine Struktur, damit es im Web verwendet werden kann. Sei vorsichtig: Pickle ist nicht grundsätzlich sicher. Gehe also umsichtig vor, wenn du aufgefordert wirst, eine Datei zu „unpickeln“. Eine Pickle-Datei hat die Dateiendung `.pkl`.

## Übung – Daten bereinigen

In dieser Lektion verwendest du Daten zu 80.000 UFO-Sichtungen, die gesammelt wurden von [NUFORC](https://nuforc.org) (dem National UFO Reporting Center). Diese Daten enthalten einige interessante Beschreibungen von UFO-Sichtungen, zum Beispiel:

- **Lange Beispielbeschreibung.** „Ein Mann tritt aus einem Lichtstrahl hervor, der nachts auf eine grasbewachsene Fläche scheint, und läuft auf den Parkplatz von Texas Instruments zu.“
- **Kurze Beispielbeschreibung.** „Die Lichter haben uns verfolgt.“

Die [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) -Tabelle enthält Spalten zu `city`, `state` und `country` dem Ort, an dem die Sichtung stattfand, dem `shape` des Objekts und seiner `latitude` und `longitude`.

Im leeren [Notebook](notebook.ipynb) dieser Lektion:

1. importieren `pandas`, `matplotlib`, und `numpy` wie in vorherigen Lektionen und importiere die UFO-Tabelle. Du kannst dir einen Beispieldatensatz ansehen:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Wandle die UFO-Daten in einen kleinen DataFrame mit neuen Spaltennamen um. Überprüfe die eindeutigen Werte im `Country` -Feld.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Jetzt kannst du die Datenmenge reduzieren, mit der wir arbeiten müssen: Entferne alle Nullwerte und importiere nur Sichtungen mit einer Dauer von 1 bis 60 Sekunden:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importiere die `LabelEncoder` -Bibliothek von Scikit-learn, um die Textwerte für Länder in Zahlen umzuwandeln:

    ✅ LabelEncoder kodiert die Daten in alphabetischer Reihenfolge

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Deine Daten sollten so aussehen:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Übung – Modell erstellen

Jetzt kannst du dich auf das Trainieren eines Modells vorbereiten, indem du die Daten in eine Trainings- und eine Testgruppe aufteilst.

1. Wähle die drei Merkmale aus, mit denen du trainieren möchtest, als deinen X-Vektor. Der y-Vektor ist der `Country`. Du möchtest `Seconds`, `Latitude` und `Longitude` eingeben und eine Länder-ID zurückerhalten können.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Trainiere dein Modell mit logistischer Regression:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

Die Genauigkeit ist nicht schlecht **(etwa 95 %)**, was nicht überraschend ist, da `Country` und `Latitude/Longitude` korrelieren.

Das erstellte Modell ist nicht besonders revolutionär, denn du solltest eine `Country` aus dessen `Latitude` und `Longitude`ableiten können. Trotzdem ist es eine gute Übung, ein Modell mit Rohdaten zu trainieren, die du bereinigt und exportiert hast, und dieses Modell anschließend in einer Web-App zu verwenden.

## Übung – Modell „pickeln“

Jetzt ist es an der Zeit, dein Modell zu _pickeln_ und! Das geht mit wenigen Zeilen Code. Sobald es _serialisiert ist,_, lade dein serialisiertes Modell und teste es mit einem Beispieldaten-Array, das Werte für Sekunden, Breiten- und Längengrad enthält.

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Das Modell gibt **'3'**, zurück – das ist der Ländercode für das Vereinigte Königreich. Unglaublich! 👽! 👽

Lade nur Pickle-Dateien, die du selbst erstellt oder aus einer vertrauenswürdigen Quelle bezogen hast: Beim Laden einer Pickle-Datei kann Python-Code ausgeführt werden. Trainiere und speichere das Modell in derselben Python-Umgebung, die du für Flask verwendest, damit die Bibliotheksversionen übereinstimmen.

> **Nutze dies als lokales Lernbeispiel.** Die App setzt `debug=False`, aber Flasks integrierter Entwicklungsserver ist weiterhin für lokale Übungen gedacht, nicht für den Produktiveinsatz. Stelle ihn nicht als öffentlichen Dienst bereit. Folge für die Bereitstellung den [Flask-Empfehlungen für den Produktiveinsatz](https://flask.palletsprojects.com/en/stable/deploying/).

## Übung – Flask-App erstellen

Jetzt kannst du eine Flask-App erstellen, die dein Modell aufruft und ähnliche Ergebnisse zurückgibt, aber auf ansprechendere Weise.

1. Erstelle zunächst einen Ordner namens **web-app** neben der _notebook.ipynb_ Datei, in der sich deine _ufo-model.pkl_ Datei befindet.

1. Erstelle in diesem Ordner drei weitere Ordner: **static**, mit einem Ordner namens **css** darin sowie **templates**. Du solltest jetzt folgende Dateien und Verzeichnisse haben:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Sieh dir den Lösungsordner an, um dir die fertige App anzusehen

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Die erste Datei, die du im _web-app_ -Ordner erstellen musst, ist die Datei **requirements.txt** . Wie _package.json_ in einer JavaScript-App listet diese Datei die von der App benötigten Abhängigkeiten auf. Füge in **requirements.txt** folgende Zeilen ein:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Führe diese Datei nun aus, indem du zum Verzeichnis _web-app_:

    ```bash
    cd web-app
    ```

1. Navigiere in deinem Terminal zu `pip install`, um die in _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. aufgeführten Bibliotheken zu installieren.

    1. Erstelle **app.py** im Stammverzeichnis.
    2. Erstelle **index.html** im _templates_ -Verzeichnis.
    3. Erstelle **styles.css** im Verzeichnis _static/css_ .

1. Ergänze die Datei _styles.css_ um einige Formatierungen:

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. Ergänze als Nächstes die Datei _index.html_ :

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    Sieh dir die Template-Syntax in dieser Datei an. Beachte die „Mustache“-Syntax um Variablen, die von der App bereitgestellt werden, zum Beispiel den Vorhersagetext: `{{}}`. Außerdem gibt es ein Formular, das eine Vorhersage an die Route `/predict` sendet.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Füge in `app.py` Folgendes hinzu:

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 Tipp: Lass den Debug-Modus für dieses Beispiel ausgeschaltet. Flasks integrierter Server ist zum lokalen Lernen gedacht, nicht für das Hosting im Produktivbetrieb.

Wenn du `python app.py` oder `python3 app.py` ausführst, wird dein Webserver lokal gestartet. Du kannst dann ein kurzes Formular ausfüllen und eine Antwort auf deine brennende Frage erhalten: Wo wurden UFOs gesichtet?!

Bevor du das tust, sieh dir die Bestandteile von `app.py`:

1. Zuerst werden die Abhängigkeiten geladen und die App gestartet.
1. Dann wird das Modell importiert.
1. Anschließend wird index.html auf der Startseite gerendert.

Auf der `/predict` Route geschieht beim Absenden des Formulars Folgendes:

1. Die App prüft, ob das Formular genau einen Wert für jedes benannte Feld enthält. Die Anzahl der Sekunden muss zwischen 1 und 60 liegen, passend zu den Trainingsdaten; der Breitengrad muss zwischen -90 und 90 Grad und der Längengrad zwischen -180 und 180 Grad liegen. Dezimalwerte sind zulässig. Bei fehlenden, zusätzlichen, mehrfach angegebenen, nicht numerischen, nicht endlichen oder außerhalb des zulässigen Bereichs liegenden Werten wird das Formular mit einer Erklärung und dem HTTP-Status `400` (Bad Request).
1. Gültige Werte werden in einem einzeiligen DataFrame mit denselben Spaltennamen und in derselben Reihenfolge wie in den Trainingsdaten abgelegt: `Seconds`, `Latitude`, `Longitude`. Die Reihenfolge der übermittelten Formularfelder ändert nicht die Bedeutung der Merkmale.
2. Die anzuzeigenden Länder werden anhand ihres vorhergesagten Ländercodes wieder als lesbarer Text ausgegeben. Dieser Wert wird an index.html zurückgegeben und dort im Template gerendert.

Ein Modell auf diese Weise mit Flask und einem serialisierten Modell zu verwenden, ist relativ einfach. Am schwierigsten ist es zu verstehen, welche Form die Daten haben müssen, die an das Modell übergeben werden, um eine Vorhersage zu erhalten. Das hängt ganz davon ab, wie das Modell trainiert wurde. Bei diesem Modell müssen drei Datenpunkte eingegeben werden, um eine Vorhersage zu erhalten.

Um das fertige Beispiel zu überprüfen, führe `python -m unittest discover -s solution/web-app -p test_app.py -v` im Verzeichnis dieser Lektion aus. Die Tests führen die Python-Zellen des Lösungsnotebooks in einer temporären Kopie aus, erzeugen ein eigenes Modell und prüfen gültige Vorhersagen, die Reihenfolge der Felder, ungültige Eingaben, den Speicherort des Modells und die Debug-Einstellung. Sie überschreiben weder dein Modell noch das Notebook.

Im professionellen Umfeld zeigt sich, wie wichtig eine gute Kommunikation zwischen den Personen ist, die das Modell trainieren, und denen, die es in einer Web- oder mobilen App verwenden. In unserem Fall ist es nur eine Person: du!

---

## 🚀 Herausforderung

Anstatt in einem Notebook zu arbeiten und das Modell in die Flask-App zu importieren, könntest du das Modell direkt in der Flask-App trainieren! Versuche, deinen Python-Code im Notebook – vielleicht nachdem deine Daten bereinigt wurden – so umzuwandeln, dass das Modell innerhalb der App über eine Route namens `train`. Welche Vor- und Nachteile hat dieser Ansatz?

## [Quiz nach der Vorlesung](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Wiederholung & Selbststudium

Es gibt viele Möglichkeiten, eine Web-App zu erstellen, die ML-Modelle nutzt. Erstelle eine Liste der Möglichkeiten, wie du JavaScript oder Python verwenden könntest, um eine Web-App zu entwickeln, die maschinelles Lernen nutzt. Berücksichtige dabei die Architektur: Soll das Modell in der App bleiben oder in der Cloud gehostet werden? Wenn Letzteres, wie würdest du darauf zugreifen? Skizziere ein Architekturmodell für eine Weblösung mit angewandtem maschinellem Lernen.

## Aufgabe

[Probiere ein anderes Modell aus](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->