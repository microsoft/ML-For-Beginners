# Eine Cuisine-Recommender-Web-App erstellen

In dieser Lektion erstellst du ein Klassifizierungsmodell mit einigen Techniken, die du in vorherigen Lektionen kennengelernt hast, und dem köstlichen Cuisine-Datensatz, der in dieser Reihe verwendet wird. Außerdem baust du eine kleine Web-App, die ein gespeichertes Modell mit der Web-Runtime von Onnx verwendet.

Eine der nützlichsten praktischen Anwendungen des maschinellen Lernens ist die Erstellung von Empfehlungssystemen, und heute kannst du den ersten Schritt in diese Richtung machen!

[![Diese Web-App in Aktion](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Klicke auf das Bild oben, um ein Video anzusehen: Jen Looper erstellt eine Web-App mit klassifizierten Cuisine-Daten

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/25)

In dieser Lektion lernst du:

- Wie du ein Modell erstellst und als Onnx-Modell speicherst
- Wie du Netron verwendest, um das Modell zu untersuchen
- Wie du dein Modell in einer Web-App für Inferenz verwendest

## Erstelle dein Modell

Die Entwicklung angewandter ML-Systeme ist ein wichtiger Bestandteil, wenn du diese Technologien für deine Geschäftssysteme einsetzen möchtest. Du kannst Modelle in deinen Webanwendungen verwenden (und sie damit bei Bedarf offline nutzen) indem du Onnx verwendest.

In einer [vorherigen Lektion](../../3-Web-App/1-Web-App/README.md), hast du ein Regressionsmodell zu UFO-Sichtungen erstellt, „gepicklelt“ und in einer Flask-App verwendet. Diese Architektur ist zwar sehr nützlich, aber es handelt sich um eine Full-Stack-Python-App, und deine Anforderungen können den Einsatz einer JavaScript-Anwendung vorsehen. 

In dieser Lektion kannst du ein einfaches JavaScript-basiertes Inferenzsystem erstellen. Zuerst musst du jedoch ein Modell trainieren und für die Verwendung mit Onnx konvertieren.

## Übung – Klassifizierungsmodell trainieren

Trainiere zunächst ein Klassifizierungsmodell mit dem bereinigten Cuisine-Datensatz, den wir verwendet haben. 

1. Importiere zunächst die benötigten Bibliotheken:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Du benötigst '[skl2onnx](https://onnx.ai/sklearn-onnx/)' zur Konvertierung deines Scikit-learn-Modells in das Onnx-Format.

1. Arbeite dann mit deinen Daten wie in vorherigen Lektionen, indem du eine CSV-Datei mit `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Entferne die ersten beiden unnötigen Spalten und speichere die übrigen Daten als 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Speichere die Labels als 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Starte den Trainingsablauf

Wir verwenden die Bibliothek 'SVC', die eine gute Genauigkeit bietet.

1. Importiere die entsprechenden Bibliotheken aus Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Teile die Daten unter Beibehaltung der Klassenanteile in Trainings- und Testdatensätze auf und gleiche dann nur den Trainingsdatensatz aus:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Wenn du SMOTE vor der Aufteilung anwendest, können Informationen durchsickern und die Auswertungswerte künstlich erhöht werden. Lass den Testdatensatz unverändert: Er sollte nur Originalrezepte mit ihrer natürlichen Klassenverteilung enthalten.

1. Erstelle wie in der vorherigen Lektion ein SVC-Klassifizierungsmodell:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Teste nun dein Modell mit `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Gib einen Klassifizierungsbericht aus, um die Qualität des Modells zu überprüfen:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Hier ist ein Beispielbericht für die ursprünglichen Testrezepte (Die Ergebnisse können je nach Bibliotheksversion variieren):

    ```output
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

### Konvertiere dein Modell in Onnx

Achte darauf, die richtige Tensor-Anzahl für die Konvertierung anzugeben. Dieser Datensatz enthält 380 aufgelistete Zutaten, daher musst du diese Zahl in `FloatTensorType`:

1. Konvertiere das Modell mit einer Tensor-Anzahl von 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Erstelle das onx und speichere es als Datei **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Beachte, dass du [options](https://onnx.ai/sklearn-onnx/parameterized.html) in deinem Konvertierungsskript übergeben kannst. In diesem Fall haben wir 'nocl' auf True und 'zipmap' auf False gesetzt. Da es sich um ein Klassifizierungsmodell handelt, kannst du ZipMap entfernen, das eine Liste von Dictionaries erzeugt (nicht erforderlich). `nocl` bezieht sich darauf, dass Klasseninformationen im Modell enthalten sind. Verkleinere dein Modell, indem du `nocl` auf 'True' setzt. 

Wenn du jetzt das gesamte Notebook ausführst, wird ein Onnx-Modell erstellt und in diesem Ordner gespeichert.

## Zeige dein Modell an

Onnx-Modelle lassen sich in Visual Studio Code nicht besonders gut darstellen. Es gibt jedoch eine sehr gute kostenlose Software, die viele Forschende verwenden, um das Modell zu visualisieren und sicherzustellen, dass es korrekt erstellt wurde. Lade [Netron](https://github.com/lutzroeder/Netron) herunter und öffne deine model.onnx-Datei. Du kannst dein einfaches Modell visualisiert sehen, mit seinen 380 Eingaben und dem aufgeführten Klassifikator:

![Netron-Ansicht](../../../../translated_images/de/netron.a05f39410211915e.webp)

Netron ist ein hilfreiches Tool zum Anzeigen deiner Modelle.

Jetzt kannst du dieses praktische Modell in einer Web-App verwenden. Erstelle eine App, die dir nützlich ist, wenn du in deinen Kühlschrank schaust und herausfinden möchtest, welche Kombination deiner übrig gebliebenen Zutaten du für eine bestimmte Cuisine verwenden kannst, wie von deinem Modell bestimmt.

## Erstelle eine Empfehlungs-Webanwendung

Du kannst dein Modell direkt in einer Web-App verwenden. Mit dieser Architektur kannst du es auch lokal und bei Bedarf sogar offline ausführen. Erstelle zunächst eine `index.html` Datei im selben Ordner, in dem du deine `model.onnx` Datei gespeichert hast.

1. Füge in dieser Datei _index.html_, das folgende Markup hinzu:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. Füge nun innerhalb der `body` Tags etwas Markup hinzu, um eine Liste von Kontrollkästchen für einige Zutaten anzuzeigen:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    Beachte, dass jedem Kontrollkästchen ein Wert zugewiesen ist. Dieser entspricht dem Index, an dem die Zutat im Datensatz zu finden ist. Apfel steht beispielsweise in dieser alphabetisch geordneten Liste an fünfter Stelle, daher ist sein Wert '4', da wir bei 0 zu zählen beginnen. Du kannst die [Zutaten-Tabelle](../../../../4-Classification/data/ingredient_indexes.csv) verwenden, um den Index einer bestimmten Zutat zu ermitteln.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Importiere zunächst die [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Die Onnx Runtime ermöglicht die Ausführung deiner Onnx-Modelle auf einer Vielzahl von Hardwareplattformen, einschließlich Optimierungen und einer API zur Verwendung.

1. Sobald die Runtime eingerichtet ist, kannst du sie aufrufen:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

In diesem Code passieren mehrere Dinge:

1. Du hast ein Array mit 380 möglichen Werten erstellt (1 oder 0) die festgelegt und zur Inferenz an das Modell gesendet werden, je nachdem, ob ein Kontrollkästchen für eine Zutat aktiviert ist.
2. Du hast ein Array mit Kontrollkästchen und eine Möglichkeit erstellt, festzustellen, ob sie aktiviert wurden, in einer `init` Funktion, die beim Start der Anwendung aufgerufen wird. Wenn ein Kontrollkästchen aktiviert ist, wird das `ingredients` Array entsprechend der ausgewählten Zutat angepasst.
3. Du hast eine `testCheckboxes` Funktion erstellt, die überprüft, ob ein Kontrollkästchen aktiviert ist.
4. Du verwendest die `startInference` Funktion, wenn die Schaltfläche gedrückt wird. Falls ein Kontrollkästchen aktiviert ist, startest du die Inferenz.
5. Der Inferenzablauf umfasst:
   1. Das asynchrone Laden des Modells einrichten
   2. Eine Tensor-Struktur erstellen, die an das Modell gesendet wird
   3. „Feeds“ erstellen, die den `float_input` Eingaben entsprechen, die du beim Trainieren deines Modells erstellt hast (Du kannst Netron verwenden, um diesen Namen zu überprüfen)
   4. Diese „Feeds“ an das Modell senden und auf eine Antwort warten

## Teste deine Anwendung

Öffne in Visual Studio Code eine Terminalsitzung in dem Ordner, in dem sich deine index.html-Datei befindet. Stelle sicher, dass du [http-server](https://www.npmjs.com/package/http-server) global installiert hast, und gib `http-server` in der Eingabeaufforderung ein. Es sollte sich ein localhost öffnen, über den du deine Web-App anzeigen kannst. Prüfe, welche Cuisine anhand verschiedener Zutaten empfohlen wird:

![Web-App für Zutaten](../../../../translated_images/de/web-app.4c76450cabe20036.webp)

Glückwunsch, du hast eine „Empfehlungs“-Web-App mit einigen Feldern erstellt. Nimm dir etwas Zeit, um dieses System weiter auszubauen!
## 🚀Herausforderung

Deine Web-App ist sehr einfach gehalten. Baue sie weiter aus, indem du Zutaten und ihre Indizes aus den [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) Daten verwendest. Welche Geschmackskombinationen eignen sich für ein bestimmtes Nationalgericht?

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Wiederholung und Selbststudium

In dieser Lektion haben wir nur kurz den Nutzen eines Empfehlungssystems für Lebensmittelzutaten angesprochen. Dieser Bereich der ML-Anwendungen ist sehr vielfältig. Lies mehr darüber, wie solche Systeme entwickelt werden:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Aufgabe 

[Erstelle einen neuen Empfehlungsdienst](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->